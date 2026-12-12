"""Phase 2 tests: resampling, sentence chunking, sequential vs. streaming pipeline, and WS flow."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi.testclient import TestClient

from voice_agent_lab.audio import (
    SAMPLE_RATE,
    VAD_FRAME_BYTES,
    generate_sine_pcm16,
    pcm16_to_wav_bytes,
    resample_pcm16,
)
from voice_agent_lab.metrics import TurnMetrics
from voice_agent_lab.pipeline import extract_speakable_chunk, run_cascaded_turn
from voice_agent_lab.providers.tts import GroqOrpheusTTS, ToneTTS
from voice_agent_lab.server import app


class FakeSTT:
    name = "fake-stt"

    async def transcribe(self, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> str:
        await asyncio.sleep(0.01)
        return "Hello voice agent"


class SlowStreamingLLM:
    name = "fake-llm"

    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        tokens = ["Sure, ", "here is sentence one. ", "And ", "here is sentence two."]
        for tok in tokens:
            await asyncio.sleep(0.03)
            yield tok


class Fast24kTTS:
    name = "fake-24k-tts"
    sample_rate = 24_000

    async def stream_synthesize(self, text: str) -> AsyncIterator[bytes]:
        yield generate_sine_pcm16(freq_hz=440.0, duration_ms=100, sample_rate=self.sample_rate)


def test_resample_and_wav_encoding() -> None:
    pcm_24k = generate_sine_pcm16(freq_hz=440.0, duration_ms=100, sample_rate=24_000)
    pcm_16k = resample_pcm16(pcm_24k, 24_000, 16_000)
    # 100ms at 16kHz * 2 bytes = 3200 bytes
    assert abs(len(pcm_16k) - 3200) <= 4

    wav = pcm16_to_wav_bytes(pcm_16k, 16_000)
    assert wav[:4] == b"RIFF"
    assert wav[8:12] == b"WAVE"


def test_groq_orpheus_wav_unwrap_and_split() -> None:
    wav_24k = pcm16_to_wav_bytes(
        generate_sine_pcm16(freq_hz=440.0, duration_ms=100, sample_rate=24_000),
        sample_rate=24_000,
    )
    pcm_16k = GroqOrpheusTTS._unwrap_wav_to_16k_pcm(wav_24k)
    assert abs(len(pcm_16k) - 3200) <= 4

    long_text = " ".join(["hello"] * 50)
    chunks = GroqOrpheusTTS._split_for_orpheus(long_text, max_chars=190)
    assert len(chunks) >= 2
    assert all(len(c) <= 190 for c in chunks)


def test_sentence_chunk_extraction() -> None:
    chunk, rest = extract_speakable_chunk("First sentence. Second sentence")
    assert chunk == "First sentence."
    assert rest == "Second sentence"

    chunk2, rest2 = extract_speakable_chunk("Still typing without punctuation")
    assert chunk2 is None
    assert rest2 == "Still typing without punctuation"


def test_streaming_overlap_beats_sequential_ttfa() -> None:
    async def _run() -> tuple[TurnMetrics, TurnMetrics]:
        pcm_in = generate_sine_pcm16(duration_ms=100)

        seq_turn = TurnMetrics(turn_id=1)
        seq_turn.mark("speech_end_ns")
        await run_cascaded_turn(
            audio_pcm16=pcm_in,
            history=[],
            stt=FakeSTT(),
            llm=SlowStreamingLLM(),
            tts=Fast24kTTS(),
            turn=seq_turn,
            streaming_overlap=False,
            send_audio=lambda _b: asyncio.sleep(0),
            send_event=lambda _e: asyncio.sleep(0),
        )

        str_turn = TurnMetrics(turn_id=2)
        str_turn.mark("speech_end_ns")
        await run_cascaded_turn(
            audio_pcm16=pcm_in,
            history=[],
            stt=FakeSTT(),
            llm=SlowStreamingLLM(),
            tts=Fast24kTTS(),
            turn=str_turn,
            streaming_overlap=True,
            send_audio=lambda _b: asyncio.sleep(0),
            send_event=lambda _e: asyncio.sleep(0),
        )
        return seq_turn, str_turn

    seq, streamed = asyncio.run(_run())
    assert seq.tts_first_audio_ns is not None and seq.llm_end_ns is not None
    assert streamed.tts_first_audio_ns is not None and streamed.llm_end_ns is not None

    # In streaming overlap, first TTS audio arrives BEFORE LLM finishes generating sentence two.
    assert streamed.tts_first_audio_ns < streamed.llm_end_ns
    assert seq.tts_first_audio_ns >= seq.llm_end_ns
    assert streamed.summary()["e2e_voice_latency_ms"] < seq.summary()["e2e_voice_latency_ms"]


def test_capabilities_and_ws_cascaded_turn() -> None:
    class StubRegistry:
        def get_stt(self, backend: str, model: str, device: str = "auto") -> FakeSTT:
            return FakeSTT()

        def get_llm(self, backend: str, model: str) -> SlowStreamingLLM:
            return SlowStreamingLLM()

        def get_tts(self, backend: str, voice: str, speed: float = 1.0) -> ToneTTS:
            return ToneTTS()

        async def warmup(self, cfg: object) -> dict[str, str]:
            return {"stt": "fake-stt", "llm": "fake-llm", "tts": "tone-tts"}

    original_registry = app.state.registry
    app.state.registry = StubRegistry()
    try:
        client = TestClient(app)
        caps = client.get("/api/capabilities")
        assert caps.status_code == 200
        assert "cuda" in caps.json()

        with client.websocket_connect("/ws/audio") as ws:
            ws.receive_json()  # session_config
            ws.send_json({"type": "configure", "architecture": "cascaded-streaming"})
            assert ws.receive_json()["type"] == "config_updated"

            ws.send_json({"type": "warmup"})
            assert ws.receive_json()["type"] == "warmup_started"
            assert ws.receive_json()["type"] == "warmup_done"

            ws.send_json({"type": "utterance_start"})
            assert ws.receive_json()["state"] == "listening"
            ws.send_bytes(b"\x01\x00" * (VAD_FRAME_BYTES // 2))
            ws.send_json({"type": "utterance_end"})

            events: list[str] = []
            audio_bytes = 0
            metrics = None
            while True:
                msg = ws.receive()
                if "bytes" in msg and msg["bytes"] is not None:
                    audio_bytes += len(msg["bytes"])
                elif "text" in msg and msg["text"] is not None:
                    data = json.loads(msg["text"])
                    events.append(data["type"])
                    if data["type"] == "turn_metrics":
                        metrics = data["metrics"]
                    elif data["type"] == "turn_state" and data["state"] == "idle":
                        break

            assert "transcript" in events
            assert "llm_delta" in events
            assert audio_bytes > 0
            assert metrics is not None
            assert metrics["architecture"] == "cascaded-streaming"
            assert metrics["transcript"] == "Hello voice agent"
    finally:
        app.state.registry = original_registry
