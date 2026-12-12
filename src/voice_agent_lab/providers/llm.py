"""Streaming LLM providers: local GPU Transformers, OpenAI-compatible (Ollama/Groq/OpenAI), and Gemini."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from collections.abc import AsyncIterator
from typing import Any


class LocalTransformersLLM:
    """In-process HuggingFace Transformers streaming LLM on CUDA GPU or CPU."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-1.5B-Instruct",
        max_new_tokens: int = 128,
        temperature: float = 0.4,
    ) -> None:
        self.model_id = model_id
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self._tokenizer: Any = None
        self._model: Any = None
        self.device_label = "unloaded"
        self.name = f"transformers/{model_id.split('/')[-1]}"

    def warmup(self) -> None:
        if self._model is not None:
            return
        # Disable Hub Triton kernels on Windows unless explicitly enabled (avoids missing `triton` error).
        if sys.platform == "win32":
            os.environ.setdefault("USE_HUB_KERNELS", "NO")
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        has_cuda = torch.cuda.is_available()
        dtype = torch.bfloat16 if has_cuda and torch.cuda.is_bf16_supported() else (
            torch.float16 if has_cuda else torch.float32
        )
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map="cuda" if has_cuda else "cpu",
        )
        self._model.eval()
        self.device_label = "cuda" if has_cuda else "cpu"
        self.name = f"transformers/{self.model_id.split('/')[-1]} ({self.device_label})"

    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        await asyncio.to_thread(self.warmup)
        import torch
        from transformers import TextIteratorStreamer

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | Exception | None] = asyncio.Queue()

        inputs = self._tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self._model.device)

        streamer = TextIteratorStreamer(
            self._tokenizer,
            skip_prompt=True,
            skip_special_tokens=True,
        )

        gen_kwargs = {
            **inputs,
            "streamer": streamer,
            "max_new_tokens": self.max_new_tokens,
            "do_sample": self.temperature > 0,
            "temperature": max(self.temperature, 1e-5),
            "pad_token_id": self._tokenizer.eos_token_id,
        }

        def _worker() -> None:
            try:
                with torch.inference_mode():
                    self._model.generate(**gen_kwargs)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
                streamer.end()

        def _pump_streamer() -> None:
            try:
                for token_text in streamer:
                    if token_text:
                        loop.call_soon_threadsafe(queue.put_nowait, token_text)
            except Exception as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        gen_thread = threading.Thread(target=_worker, daemon=True)
        pump_thread = threading.Thread(target=_pump_streamer, daemon=True)
        gen_thread.start()
        pump_thread.start()

        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, Exception):
                raise item
            yield item


class OpenAICompatibleLLM:
    """Streaming LLM via OpenAI-compatible API (Ollama, Groq, OpenAI, vLLM)."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
        label: str = "openai",
        max_tokens: int = 600,
        temperature: float = 0.4,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.name = f"{label}/{model}"
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client

    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        client = self._get_client()
        stream = await client.chat.completions.create(
            model=self.model,
            messages=messages,  # type: ignore[arg-type]
            max_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=True,
        )
        async for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class GeminiLLM:
    """Streaming LLM via Google Gemini API (google-genai SDK)."""

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: str | None = None,
        max_output_tokens: int = 400,
        thinking_budget: int | None = 0,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.max_output_tokens = max_output_tokens
        self.thinking_budget = thinking_budget
        self.name = f"gemini/{model}"
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key) if self.api_key else genai.Client()
        return self._client

    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        from google.genai import types

        client = self._get_client()
        system_parts = [m["content"] for m in messages if m["role"] == "system"]
        convo = [
            types.Content(
                role="model" if m["role"] == "assistant" else "user",
                parts=[types.Part.from_text(text=m["content"])],
            )
            for m in messages
            if m["role"] != "system"
        ]
        cfg_kwargs: dict[str, Any] = {
            "system_instruction": "\n".join(system_parts) if system_parts else None,
            "max_output_tokens": self.max_output_tokens,
            "temperature": 0.4,
        }
        if self.thinking_budget is not None and "2.5" in self.model:
            cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                thinking_budget=self.thinking_budget
            )
        config = types.GenerateContentConfig(**cfg_kwargs)
        stream = await client.aio.models.generate_content_stream(
            model=self.model,
            contents=convo,
            config=config,
        )
        async for chunk in stream:
            if chunk.text:
                yield chunk.text
