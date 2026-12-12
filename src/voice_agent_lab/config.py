"""Environment and provider configuration for voice inference benchmarks."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


@dataclass
class AgentConfig:
    """Runtime configuration for STT, LLM, TTS, and pipeline mode."""

    architecture: str = "cascaded-streaming"  # echo | tone | cascaded-sequential | cascaded-streaming

    # STT settings
    stt_backend: str = "faster-whisper"  # faster-whisper | groq | openai
    stt_model: str = os.getenv("VOICE_STT_MODEL", "base.en")
    stt_device: str = os.getenv("VOICE_STT_DEVICE", "auto")

    # LLM settings
    llm_backend: str = "local-transformers"  # local-transformers | ollama | groq | openai | gemini
    llm_model: str = os.getenv("VOICE_LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
    system_prompt: str = (
        "You are a concise, natural-sounding voice assistant. "
        "Reply in 1 to 2 short spoken sentences without markdown, bullet points, or emojis."
    )

    # TTS settings
    tts_backend: str = "kokoro-onnx"  # kokoro-onnx | openai | tone
    tts_voice: str = os.getenv("VOICE_TTS_VOICE", "af_heart")
    tts_speed: float = 1.0
