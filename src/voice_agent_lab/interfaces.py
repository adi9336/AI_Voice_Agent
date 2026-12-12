"""Provider protocols for swappable STT, LLM, and TTS inference backends."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Protocol


class STTProvider(Protocol):
    """Speech-to-Text inference backend."""

    name: str

    async def transcribe(self, pcm16: bytes, sample_rate: int = 16_000) -> str:
        """Transcribe a complete utterance of mono PCM16 audio."""
        ...


class LLMProvider(Protocol):
    """Streaming LLM inference backend."""

    name: str

    def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        """Yield text token deltas as they are generated."""
        ...


class TTSProvider(Protocol):
    """Streaming Text-to-Speech inference backend."""

    name: str
    sample_rate: int

    def stream_synthesize(self, text: str) -> AsyncIterator[bytes]:
        """Yield mono PCM16 audio byte chunks for the given text."""
        ...
