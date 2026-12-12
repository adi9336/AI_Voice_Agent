"""High-resolution latency profiler for voice agent inference turns."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


def now_ns() -> int:
    """Monotonic clock in nanoseconds for accurate stage latency measurement."""
    return time.perf_counter_ns()


def _diff_ms(start_ns: int | None, end_ns: int | None) -> float | None:
    if start_ns is None or end_ns is None:
        return None
    return round((end_ns - start_ns) / 1_000_000.0, 2)


@dataclass
class TurnMetrics:
    """Captures timestamps and throughput stats across one conversational turn."""

    turn_id: int
    architecture: str = "loopback"
    models: dict[str, str] = field(default_factory=dict)

    speech_start_ns: int | None = None
    speech_end_ns: int | None = None

    stt_start_ns: int | None = None
    stt_first_token_ns: int | None = None
    stt_end_ns: int | None = None

    rag_start_ns: int | None = None
    rag_end_ns: int | None = None
    rag_mode: str | None = None
    rag_source: str | None = None
    rag_chunks_count: int = 0

    llm_start_ns: int | None = None
    llm_first_token_ns: int | None = None
    llm_first_sentence_ns: int | None = None
    llm_end_ns: int | None = None
    llm_output_tokens: int = 0

    tts_start_ns: int | None = None
    tts_first_audio_ns: int | None = None
    tts_end_ns: int | None = None
    tts_audio_duration_ms: float = 0.0

    input_audio_ms: float = 0.0
    transcript: str = ""
    response_text: str = ""

    def mark(self, stage: str) -> None:
        """Record the current monotonic timestamp on a named attribute."""
        setattr(self, stage, now_ns())

    def summary(self) -> dict[str, Any]:
        """Compute latency waterfall and inference efficiency metrics."""
        stt_ms = _diff_ms(self.stt_start_ns, self.stt_end_ns)
        rag_ms = _diff_ms(self.rag_start_ns, self.rag_end_ns)
        llm_ttft_ms = _diff_ms(self.llm_start_ns, self.llm_first_token_ns)
        llm_ttfs_ms = _diff_ms(self.llm_start_ns, self.llm_first_sentence_ns)
        llm_total_ms = _diff_ms(self.llm_start_ns, self.llm_end_ns)
        tts_ttfb_ms = _diff_ms(self.tts_start_ns, self.tts_first_audio_ns)
        tts_total_ms = _diff_ms(self.tts_start_ns, self.tts_end_ns)
        e2e_ms = _diff_ms(self.speech_end_ns, self.tts_first_audio_ns)

        llm_tps: float | None = None
        if llm_total_ms and llm_total_ms > 0 and self.llm_output_tokens > 0:
            llm_tps = round(self.llm_output_tokens / (llm_total_ms / 1000.0), 2)

        tts_rtf: float | None = None
        if tts_total_ms is not None and self.tts_audio_duration_ms > 0:
            tts_rtf = round(tts_total_ms / self.tts_audio_duration_ms, 3)

        return {
            "turn_id": self.turn_id,
            "architecture": self.architecture,
            "models": self.models,
            "input_audio_ms": round(self.input_audio_ms, 2),
            "stt_ms": stt_ms,
            "rag_ms": rag_ms,
            "rag_mode": self.rag_mode,
            "rag_source": self.rag_source,
            "rag_chunks_count": self.rag_chunks_count,
            "llm_ttft_ms": llm_ttft_ms,
            "llm_ttfs_ms": llm_ttfs_ms,
            "llm_total_ms": llm_total_ms,
            "llm_tokens_per_sec": llm_tps,
            "tts_ttfb_ms": tts_ttfb_ms,
            "tts_total_ms": tts_total_ms,
            "tts_audio_duration_ms": round(self.tts_audio_duration_ms, 2),
            "tts_rtf": tts_rtf,
            "e2e_voice_latency_ms": e2e_ms,
            "transcript": self.transcript,
            "response_text": self.response_text,
        }
