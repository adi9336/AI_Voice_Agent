"""Text-to-Speech (TTS) providers: local Kokoro ONNX, OpenAI-compatible, and Tone fallback."""

from __future__ import annotations

import asyncio
import io
import wave
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from voice_agent_lab.audio import (
    SAMPLE_RATE,
    float32_to_pcm16,
    generate_sine_pcm16,
    resample_pcm16,
)
from voice_agent_lab.config import MODELS_DIR

KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                f.write(chunk)
    tmp.replace(dest)


class KokoroONNXTTS:
    """Fast local neural TTS using Kokoro-82M ONNX with async batch streaming."""

    sample_rate: int = 24_000

    def __init__(
        self,
        voice: str = "af_heart",
        speed: float = 1.0,
        models_dir: Path | None = None,
    ) -> None:
        self.voice = voice
        self.speed = speed
        self.models_dir = models_dir or (MODELS_DIR / "kokoro")
        self._kokoro: Any = None
        self.name = f"kokoro-onnx/{voice}"

    def ensure_models(self) -> tuple[Path, Path]:
        model_path = self.models_dir / "kokoro-v1.0.onnx"
        voices_path = self.models_dir / "voices-v1.0.bin"
        if not model_path.exists():
            _download_file(KOKORO_MODEL_URL, model_path)
        if not voices_path.exists():
            _download_file(KOKORO_VOICES_URL, voices_path)
        return model_path, voices_path

    def warmup(self) -> None:
        if self._kokoro is not None:
            return
        from kokoro_onnx import Kokoro

        model_path, voices_path = self.ensure_models()
        self._kokoro = Kokoro(str(model_path), str(voices_path))

    async def stream_synthesize(self, text: str) -> AsyncIterator[bytes]:
        cleaned = text.strip()
        if not cleaned:
            return
        await asyncio.to_thread(self.warmup)
        async for audio_f32, _sr in self._kokoro.create_stream(
            cleaned,
            voice=self.voice,
            speed=self.speed,
            lang="en-us",
        ):
            pcm_bytes = float32_to_pcm16(audio_f32)
            if pcm_bytes:
                yield pcm_bytes


class OpenAICompatibleTTS:
    """Streaming PCM TTS via OpenAI-compatible /audio/speech endpoint."""

    sample_rate: int = 24_000

    def __init__(
        self,
        model: str = "gpt-4o-mini-tts",
        voice: str = "coral",
        api_key: str | None = None,
        base_url: str | None = None,
        label: str = "openai-tts",
    ) -> None:
        self.model = model
        self.voice = voice
        self.api_key = api_key
        self.base_url = base_url
        self.name = f"{label}/{model}:{voice}"
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    async def stream_synthesize(self, text: str) -> AsyncIterator[bytes]:
        cleaned = text.strip()
        if not cleaned:
            return
        client = self._get_client()
        async with client.audio.speech.with_streaming_response.create(
            model=self.model,
            voice=self.voice,
            input=cleaned,
            response_format="pcm",
        ) as resp:
            # Buffer odd byte count to stay aligned on 2-byte PCM16 samples.
            carry = b""
            async for chunk in resp.iter_bytes(chunk_size=4096):
                data = carry + chunk
                even_len = len(data) - (len(data) % 2)
                if even_len > 0:
                    yield data[:even_len]
                carry = data[even_len:]


class GroqOrpheusTTS:
    """Expressive cloud TTS via Groq's Canopy Labs Orpheus model (WAV -> 16 kHz PCM16)."""

    sample_rate: int = SAMPLE_RATE

    def __init__(
        self,
        model: str = "canopylabs/orpheus-v1-english",
        voice: str = "troy",
        api_key: str | None = None,
        base_url: str = "https://api.groq.com/openai/v1",
        max_chars: int = 190,
    ) -> None:
        self.model = model
        self.voice = voice
        self.api_key = api_key
        self.base_url = base_url
        self.max_chars = max_chars
        self.name = f"groq-tts/{model.split('/')[-1]}:{voice}"
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    @staticmethod
    def _split_for_orpheus(text: str, max_chars: int) -> list[str]:
        """Keep requests within Orpheus's ~200-char sweet spot without breaking words."""
        cleaned = " ".join(text.split())
        if len(cleaned) <= max_chars:
            return [cleaned] if cleaned else []
        parts: list[str] = []
        while cleaned:
            if len(cleaned) <= max_chars:
                parts.append(cleaned)
                break
            cut = cleaned.rfind(" ", 0, max_chars + 1)
            if cut <= 0:
                cut = max_chars
            parts.append(cleaned[:cut].strip())
            cleaned = cleaned[cut:].strip()
        return [p for p in parts if p]

    @staticmethod
    def _unwrap_wav_to_16k_pcm(wav_bytes: bytes) -> bytes:
        """Decode a RIFF WAV payload into mono 16 kHz PCM16 bytes."""
        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            src_rate = wf.getframerate()
            frames = wf.readframes(wf.getnframes())

        if sampwidth != 2 or not frames:
            return b""
        if channels > 1:
            pcm = np.frombuffer(frames, dtype="<i2").reshape(-1, channels)
            mono = pcm.mean(axis=1).astype("<i2")
            frames = mono.tobytes()
        return resample_pcm16(frames, src_rate, SAMPLE_RATE)

    async def stream_synthesize(self, text: str) -> AsyncIterator[bytes]:
        segments = self._split_for_orpheus(text, self.max_chars)
        if not segments:
            return
        client = self._get_client()
        for segment in segments:
            resp = await client.audio.speech.create(
                model=self.model,
                voice=self.voice,
                input=segment,
                response_format="wav",
            )
            wav_bytes = await resp.aread() if hasattr(resp, "aread") else resp.read()
            pcm16 = self._unwrap_wav_to_16k_pcm(wav_bytes)
            for offset in range(0, len(pcm16), 4096):
                yield pcm16[offset : offset + 4096]


class ElevenLabsTTS:
    """Ultra-low-latency streaming PCM TTS via ElevenLabs Flash v2.5."""

    sample_rate: int = SAMPLE_RATE

    _VOICE_ALIASES: dict[str, str] = {
        "george": "JBFqnCBsd6RMkjVDRZzb",
        "sarah": "EXAVITQu4vr4xnSDxMaL",
        "charlie": "IKne3meq5aSn9XLyUdCD",
        "laura": "FGY2WhTYpPnrIDTdsKH5",
        "alice": "Xb7hH8MSUJpSbSDYk0k2",
    }

    def __init__(
        self,
        voice: str = "george",
        model_id: str = "eleven_flash_v2_5",
        api_key: str | None = None,
    ) -> None:
        self.voice = voice
        self.voice_id = self._VOICE_ALIASES.get(voice.lower(), voice)
        self.model_id = model_id
        self.api_key = api_key
        self.name = f"elevenlabs/{model_id}:{voice}"
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url="https://api.elevenlabs.io",
                headers={"xi-api-key": self.api_key or ""},
                timeout=30.0,
            )
        return self._client

    def warmup(self) -> None:
        self._get_client()

    async def stream_synthesize(self, text: str) -> AsyncIterator[bytes]:
        cleaned = text.strip()
        if not cleaned:
            return
        client = self._get_client()
        async with client.stream(
            "POST",
            f"/v1/text-to-speech/{self.voice_id}/stream",
            params={"output_format": "pcm_16000"},
            json={"text": cleaned, "model_id": self.model_id},
        ) as resp:
            resp.raise_for_status()
            carry = b""
            async for chunk in resp.aiter_bytes(chunk_size=4096):
                data = carry + chunk
                even_len = len(data) - (len(data) % 2)
                if even_len > 0:
                    yield data[:even_len]
                carry = data[even_len:]


class ToneTTS:
    """Zero-model deterministic tone TTS for transport & pipeline unit tests."""

    sample_rate: int = SAMPLE_RATE
    name: str = "tone-tts/523hz"

    async def stream_synthesize(self, text: str) -> AsyncIterator[bytes]:
        if not text.strip():
            return
        duration = min(600, max(160, len(text) * 8))
        yield generate_sine_pcm16(freq_hz=523.25, duration_ms=duration)
