"""Swappable STT, LLM, and TTS provider implementations."""

from voice_agent_lab.providers.llm import GeminiLLM, LocalTransformersLLM, OpenAICompatibleLLM
from voice_agent_lab.providers.stt import DeepgramSTT, FasterWhisperSTT, OpenAICompatibleSTT
from voice_agent_lab.providers.tts import (
    ElevenLabsTTS,
    GroqOrpheusTTS,
    KokoroONNXTTS,
    OpenAICompatibleTTS,
    ToneTTS,
)

__all__ = [
    "DeepgramSTT",
    "FasterWhisperSTT",
    "OpenAICompatibleSTT",
    "LocalTransformersLLM",
    "OpenAICompatibleLLM",
    "GeminiLLM",
    "ElevenLabsTTS",
    "GroqOrpheusTTS",
    "KokoroONNXTTS",
    "OpenAICompatibleTTS",
    "ToneTTS",
]
