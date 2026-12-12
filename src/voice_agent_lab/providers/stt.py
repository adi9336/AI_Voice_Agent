"""Speech-to-Text (STT) providers: local Faster-Whisper and cloud OpenAI-compatible."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any

from voice_agent_lab.audio import SAMPLE_RATE, pcm16_to_float32, pcm16_to_wav_bytes


def _ensure_torch_cuda_dlls() -> bool:
    """Expose PyTorch's bundled CUDA/cuDNN DLLs to CTranslate2 on Windows."""
    try:
        import torch

        if not torch.cuda.is_available():
            return False
        torch_lib = Path(torch.__file__).resolve().parent / "lib"
        if torch_lib.exists() and hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(torch_lib))
            os.environ["PATH"] = f"{torch_lib};{os.environ.get('PATH', '')}"
        return True
    except Exception:
        return False


class FasterWhisperSTT:
    """Local CTranslate2 Whisper inference with greedy decoding for low latency."""

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "auto",
        compute_type: str | None = None,
    ) -> None:
        self.model_size = model_size
        self.requested_device = device
        self.compute_type = compute_type
        self._model: Any = None
        self.active_device = "unloaded"
        self.name = f"faster-whisper/{model_size}"

    def warmup(self) -> None:
        if self._model is not None:
            return
        from faster_whisper import WhisperModel

        has_cuda = _ensure_torch_cuda_dlls()
        device = (
            "cuda"
            if (self.requested_device == "auto" and has_cuda) or self.requested_device == "cuda"
            else "cpu"
        )
        ctype = self.compute_type or ("float16" if device == "cuda" else "int8")
        try:
            self._model = WhisperModel(self.model_size, device=device, compute_type=ctype)
            self.active_device = f"{device}:{ctype}"
        except Exception:
            # Graceful CPU fallback if CUDA cuBLAS/cuDNN is unavailable.
            self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
            self.active_device = "cpu:int8"
        self.name = f"faster-whisper/{self.model_size} ({self.active_device})"

    def _transcribe_sync(self, pcm16: bytes, sample_rate: int) -> str:
        self.warmup()
        audio = pcm16_to_float32(pcm16)
        if audio.size == 0:
            return ""
        if sample_rate != SAMPLE_RATE:
            from voice_agent_lab.audio import resample_float32

            audio = resample_float32(audio, sample_rate, SAMPLE_RATE)

        segments, _ = self._model.transcribe(
            audio,
            beam_size=1,
            best_of=1,
            language="en",
            condition_on_previous_text=False,
            vad_filter=False,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

    async def transcribe(self, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> str:
        return await asyncio.to_thread(self._transcribe_sync, pcm16, sample_rate)


class OpenAICompatibleSTT:
    """Cloud STT via OpenAI-compatible /audio/transcriptions (OpenAI, Groq, etc.)."""

    def __init__(
        self,
        model: str = "whisper-large-v3-turbo",
        api_key: str | None = None,
        base_url: str | None = None,
        label: str = "openai-stt",
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.name = f"{label}/{model}"
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    async def transcribe(self, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> str:
        if not pcm16:
            return ""
        wav_bytes = pcm16_to_wav_bytes(pcm16, sample_rate=sample_rate)
        client = self._get_client()
        resp = await client.audio.transcriptions.create(
            model=self.model,
            file=("utterance.wav", wav_bytes, "audio/wav"),
            response_format="text",
        )
        return resp.strip() if isinstance(resp, str) else str(getattr(resp, "text", "")).strip()


class DeepgramSTT:
    """Fast cloud STT via Deepgram /v1/listen with persistent keep-alive connection."""

    def __init__(
        self,
        model: str = "nova-2",
        api_key: str | None = None,
        language: str = "en-IN",
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.language = language
        self.name = f"deepgram/{model}"
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            import httpx

            self._client = httpx.AsyncClient(
                base_url="https://api.deepgram.com",
                headers={"Authorization": f"Token {self.api_key}"},
                timeout=30.0,
            )
        return self._client

    def warmup(self) -> None:
        self._get_client()

    async def transcribe(self, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> str:
        if not pcm16:
            return ""
        client = self._get_client()
        resp = await client.post(
            "/v1/listen",
            params={
                "model": self.model,
                "language": self.language,
                "smart_format": "true",
                "encoding": "linear16",
                "sample_rate": str(sample_rate),
                "channels": "1",
            },
            headers={"Content-Type": "application/octet-stream"},
            content=pcm16,
        )
        resp.raise_for_status()
        data = resp.json()
        alts = (
            data.get("results", {})
            .get("channels", [{}])[0]
            .get("alternatives", [{}])
        )
        return str(alts[0].get("transcript", "")).strip() if alts else ""
