"""Provider registry with instance caching and warmup for voice benchmarking."""

from __future__ import annotations

import asyncio
import os
from typing import Any

from voice_agent_lab.config import AgentConfig
from voice_agent_lab.interfaces import LLMProvider, STTProvider, TTSProvider
from voice_agent_lab.providers import (
    DeepgramSTT,
    ElevenLabsTTS,
    FasterWhisperSTT,
    GeminiLLM,
    GroqOrpheusTTS,
    KokoroONNXTTS,
    LocalTransformersLLM,
    OpenAICompatibleLLM,
    OpenAICompatibleSTT,
    OpenAICompatibleTTS,
    ToneTTS,
)


def _require_env(*var_names: str) -> str:
    """Return the first non-empty environment variable or raise a clear error."""
    for name in var_names:
        val = os.getenv(name)
        if val and val.strip():
            return val.strip()
    joined = " or ".join(var_names)
    raise ValueError(f"{joined} is not set in .env")


class ProviderRegistry:
    """Caches instantiated STT/LLM/TTS backends so models stay warm across turns."""

    def __init__(self) -> None:
        self._stt_cache: dict[tuple[str, str, str], STTProvider] = {}
        self._llm_cache: dict[tuple[str, str], LLMProvider] = {}
        self._tts_cache: dict[tuple[str, str, float], TTSProvider] = {}

    def get_stt(self, backend: str, model: str, device: str = "auto") -> STTProvider:
        key = (backend, model, device)
        if key not in self._stt_cache:
            if backend == "faster-whisper":
                self._stt_cache[key] = FasterWhisperSTT(model_size=model, device=device)
            elif backend == "groq":
                self._stt_cache[key] = OpenAICompatibleSTT(
                    model=model,
                    api_key=_require_env("GROQ_API_KEY"),
                    base_url="https://api.groq.com/openai/v1",
                    label="groq-stt",
                )
            elif backend == "deepgram":
                self._stt_cache[key] = DeepgramSTT(
                    model=model,
                    api_key=_require_env("DEEPGRAM_API_KEY"),
                )
            elif backend == "openai":
                self._stt_cache[key] = OpenAICompatibleSTT(
                    model=model,
                    api_key=_require_env("OPENAI_API_KEY"),
                    label="openai-stt",
                )
            else:
                raise ValueError(f"Unsupported STT backend: {backend}")
        return self._stt_cache[key]

    def get_llm(self, backend: str, model: str) -> LLMProvider:
        key = (backend, model)
        if key not in self._llm_cache:
            if backend == "local-transformers":
                self._llm_cache[key] = LocalTransformersLLM(model_id=model)
            elif backend == "ollama":
                self._llm_cache[key] = OpenAICompatibleLLM(
                    model=model,
                    api_key="ollama",
                    base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1"),
                    label="ollama",
                )
            elif backend == "groq":
                self._llm_cache[key] = OpenAICompatibleLLM(
                    model=model,
                    api_key=_require_env("GROQ_API_KEY"),
                    base_url="https://api.groq.com/openai/v1",
                    label="groq",
                )
            elif backend == "openai":
                self._llm_cache[key] = OpenAICompatibleLLM(
                    model=model,
                    api_key=_require_env("OPENAI_API_KEY"),
                    label="openai",
                )
            elif backend == "gemini":
                self._llm_cache[key] = GeminiLLM(
                    model=model,
                    api_key=_require_env("GEMINI_API_KEY", "GOOGLE_API_KEY"),
                )
            else:
                raise ValueError(f"Unsupported LLM backend: {backend}")
        return self._llm_cache[key]

    def get_tts(self, backend: str, voice: str, speed: float = 1.0) -> TTSProvider:
        key = (backend, voice, speed)
        if key not in self._tts_cache:
            if backend == "kokoro-onnx":
                self._tts_cache[key] = KokoroONNXTTS(voice=voice, speed=speed)
            elif backend == "groq":
                self._tts_cache[key] = GroqOrpheusTTS(
                    voice=voice,
                    api_key=_require_env("GROQ_API_KEY"),
                )
            elif backend == "deepgram":
                self._stt_cache[key] = DeepgramSTT(
                    model=model,
                    api_key=_require_env("DEEPGRAM_API_KEY"),
                )
            elif backend == "openai":
                self._tts_cache[key] = OpenAICompatibleTTS(
                    voice=voice,
                    api_key=_require_env("OPENAI_API_KEY"),
                )
            elif backend == "elevenlabs":
                self._tts_cache[key] = ElevenLabsTTS(
                    voice=voice,
                    api_key=_require_env("ELEVENLABS_API_KEY"),
                )
            elif backend == "tone":
                self._tts_cache[key] = ToneTTS()
            else:
                raise ValueError(f"Unsupported TTS backend: {backend}")
        return self._tts_cache[key]

    async def warmup(self, cfg: AgentConfig) -> dict[str, Any]:
        """Preload configured local models onto GPU/RAM before running timed turns."""
        stt = self.get_stt(cfg.stt_backend, cfg.stt_model, cfg.stt_device)
        llm = self.get_llm(cfg.llm_backend, cfg.llm_model)
        tts = self.get_tts(cfg.tts_backend, cfg.tts_voice, cfg.tts_speed)

        for provider in (stt, llm, tts):
            warmup_fn = getattr(provider, "warmup", None)
            if callable(warmup_fn):
                await asyncio.to_thread(warmup_fn)

        return {"stt": stt.name, "llm": llm.name, "tts": tts.name}
