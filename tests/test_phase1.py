"""Verification tests for Phase 1 audio DSP, telemetry, and WebSocket transport."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from voice_agent_lab.audio import (
    VAD_FRAME_BYTES,
    compute_rms_dbfs,
    float32_to_pcm16,
    frame_duration_ms,
    generate_sine_pcm16,
    pcm16_to_float32,
)
from voice_agent_lab.metrics import TurnMetrics
from voice_agent_lab.server import app


def test_pcm16_roundtrip_and_rms() -> None:
    tone = generate_sine_pcm16(freq_hz=440.0, duration_ms=100, amplitude=0.5)
    assert round(frame_duration_ms(len(tone)), 2) == 100.0

    floats = pcm16_to_float32(tone)
    assert floats.dtype == np.float32
    assert -1.0 <= float(floats.min()) <= float(floats.max()) <= 1.0

    rms, dbfs = compute_rms_dbfs(tone)
    assert rms > 0.1
    assert -20.0 < dbfs < 0.0

    silence = float32_to_pcm16(np.zeros(512, dtype=np.float32))
    sil_rms, sil_dbfs = compute_rms_dbfs(silence)
    assert sil_rms == 0.0
    assert sil_dbfs == -96.0


def test_turn_metrics_calculations() -> None:
    m = TurnMetrics(turn_id=1, architecture="cascaded")
    m.speech_end_ns = 1_000_000_000
    m.stt_start_ns = 1_005_000_000
    m.stt_end_ns = 1_105_000_000  # 100 ms STT
    m.llm_start_ns = 1_105_000_000
    m.llm_first_token_ns = 1_185_000_000  # 80 ms TTFT
    m.llm_first_sentence_ns = 1_255_000_000  # 150 ms TTFS
    m.llm_end_ns = 1_605_000_000  # 500 ms total
    m.llm_output_tokens = 25  # 50 tok/s
    m.tts_start_ns = 1_255_000_000
    m.tts_first_audio_ns = 1_335_000_000  # 80 ms TTFB
    m.tts_end_ns = 1_655_000_000  # 400 ms compute
    m.tts_audio_duration_ms = 2000.0  # RTF = 0.2

    s = m.summary()
    assert s["stt_ms"] == 100.0
    assert s["llm_ttft_ms"] == 80.0
    assert s["llm_ttfs_ms"] == 150.0
    assert s["llm_tokens_per_sec"] == 50.0
    assert s["tts_ttfb_ms"] == 80.0
    assert s["tts_rtf"] == 0.2
    assert s["e2e_voice_latency_ms"] == 335.0


def test_http_and_websocket_echo_loopback() -> None:
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/").status_code == 200
    assert client.get("/static/audio-processor.js").status_code == 200

    with client.websocket_connect("/ws/audio") as ws:
        cfg = ws.receive_json()
        assert cfg["type"] == "session_config"
        assert cfg["sample_rate"] == 16000

        ws.send_json({"type": "ping", "t_client": 123.4})
        pong = ws.receive_json()
        assert pong == {"type": "pong", "t_client": 123.4}

        ws.send_json({"type": "set_mode", "mode": "echo"})
        assert ws.receive_json() == {"type": "mode_updated", "mode": "echo"}

        ws.send_json({"type": "utterance_start"})
        assert ws.receive_json()["state"] == "listening"

        frame = b"\x01\x00" * (VAD_FRAME_BYTES // 2)
        ws.send_bytes(frame)
        ws.send_bytes(frame)

        ws.send_json({"type": "utterance_end"})
        assert ws.receive_json()["state"] == "speaking"

        received_audio = bytearray()
        metrics_msg = None
        while True:
            msg = ws.receive()
            if "bytes" in msg and msg["bytes"] is not None:
                received_audio.extend(msg["bytes"])
            elif "text" in msg and msg["text"] is not None:
                import json

                data = json.loads(msg["text"])
                if data["type"] == "turn_metrics":
                    metrics_msg = data["metrics"]
                elif data["type"] == "turn_state" and data["state"] == "idle":
                    break

        assert len(received_audio) == len(frame) * 2
        assert metrics_msg is not None
        assert metrics_msg["turn_id"] == 1
        assert metrics_msg["e2e_voice_latency_ms"] >= 0
