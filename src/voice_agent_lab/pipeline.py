"""Cascaded Voice Agent pipelines: Sequential vs. Streaming Sentence-Chunked."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Any

from voice_agent_lab.audio import SAMPLE_RATE, frame_duration_ms, resample_pcm16
from voice_agent_lab.interfaces import LLMProvider, STTProvider, TTSProvider
from voice_agent_lab.metrics import TurnMetrics
from voice_agent_lab.rag import HybridMemoryRouter

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[,;:])\s+")

AudioCallback = Callable[[bytes], Awaitable[None]]
EventCallback = Callable[[dict[str, Any]], Awaitable[None]]


def extract_speakable_chunk(buffer: str, min_clause_chars: int = 36) -> tuple[str | None, str]:
    """Pop the first complete sentence (or long clause) from buffer for low-latency TTS."""
    match = _SENTENCE_SPLIT_RE.search(buffer)
    if match:
        chunk = buffer[: match.start()].strip()
        rest = buffer[match.end() :].lstrip()
        if chunk:
            return chunk, rest

    if len(buffer) >= min_clause_chars:
        clause_match = _CLAUSE_SPLIT_RE.search(buffer)
        if clause_match and clause_match.start() >= 20:
            chunk = buffer[: clause_match.start()].strip()
            rest = buffer[clause_match.end() :].lstrip()
            if chunk:
                return chunk, rest

    return None, buffer


async def _emit_tts_audio(
    tts: TTSProvider,
    text: str,
    turn: TurnMetrics,
    send_audio: AudioCallback,
) -> None:
    """Synthesize a text segment and stream 16 kHz PCM16 chunks to the client."""
    async for raw_chunk in tts.stream_synthesize(text):
        if not raw_chunk:
            continue
        wire_chunk = (
            resample_pcm16(raw_chunk, tts.sample_rate, SAMPLE_RATE)
            if tts.sample_rate != SAMPLE_RATE
            else raw_chunk
        )
        if turn.tts_first_audio_ns is None:
            turn.mark("tts_first_audio_ns")
        turn.tts_audio_duration_ms += frame_duration_ms(len(wire_chunk), SAMPLE_RATE)
        await send_audio(wire_chunk)


async def run_cascaded_turn(
    *,
    audio_pcm16: bytes,
    history: list[dict[str, str]],
    stt: STTProvider,
    llm: LLMProvider,
    tts: TTSProvider,
    turn: TurnMetrics,
    streaming_overlap: bool,
    send_audio: AudioCallback,
    send_event: EventCallback,
    memory_router: HybridMemoryRouter | None = None,
    full_kb_context: str | None = None,
) -> str:
    """Execute one STT -> LLM -> TTS turn and populate TurnMetrics."""
    turn.architecture = "cascaded-streaming" if streaming_overlap else "cascaded-sequential"
    turn.models = {"stt": stt.name, "llm": llm.name, "tts": tts.name}
    turn.input_audio_ms = frame_duration_ms(len(audio_pcm16), SAMPLE_RATE)

    # 1. Speech-to-Text
    turn.mark("stt_start_ns")
    transcript = await stt.transcribe(audio_pcm16, SAMPLE_RATE)
    turn.mark("stt_end_ns")
    turn.transcript = transcript
    await send_event({"type": "transcript", "turn_id": turn.turn_id, "text": transcript})

    if not transcript:
        turn.response_text = ""
        return ""

    messages = list(history)
    if memory_router is not None:
        turn.mark("rag_start_ns")
        rag_result = await memory_router.retrieve(turn.turn_id, transcript)
        turn.mark("rag_end_ns")
        turn.rag_source = rag_result.source
        turn.rag_chunks_count = len(rag_result.chunks)
        await send_event(
            {
                "type": "rag_context",
                "turn_id": turn.turn_id,
                "source": rag_result.source,
                "latency_ms": rag_result.latency_ms,
                "chunks": len(rag_result.chunks),
            }
        )
        context_text = memory_router.format_context(rag_result.chunks)
        if context_text:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Use only these verified knowledge base excerpts when answering. "
                        "If the answer is not present, state that you need to check.\n\n"
                        f"{context_text}"
                    ),
                }
            )
    elif full_kb_context:
        turn.rag_source = "full_kb"
        turn.rag_chunks_count = 1
        messages.append(
            {
                "role": "system",
                "content": (
                    "Use only this verified knowledge base when answering. "
                    "If the answer is not present, state that you need to check.\n\n"
                    f"{full_kb_context}"
                ),
            }
        )

    messages.append({"role": "user", "content": transcript})

    # 2 & 3. LLM + TTS (Sequential vs. Sentence-Chunked Streaming Overlap)
    turn.mark("llm_start_ns")
    full_response_parts: list[str] = []

    if not streaming_overlap:
        async for delta in llm.stream_chat(messages):
            if turn.llm_first_token_ns is None:
                turn.mark("llm_first_token_ns")
            turn.llm_output_tokens += 1
            full_response_parts.append(delta)
            await send_event({"type": "llm_delta", "turn_id": turn.turn_id, "delta": delta})

        turn.mark("llm_end_ns")
        full_response = "".join(full_response_parts).strip()
        turn.response_text = full_response

        if full_response:
            if memory_router is not None:
                memory_router.on_turn_finished(
                    [*history, {"role": "user", "content": transcript}, {"role": "assistant", "content": full_response}]
                )
            turn.mark("tts_start_ns")
            await _emit_tts_audio(tts, full_response, turn, send_audio)
            turn.mark("tts_end_ns")
        return full_response

    # Streaming Overlap: feed sentences from LLM to TTS concurrently via an async queue.
    tts_queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def _tts_worker() -> None:
        while True:
            sentence = await tts_queue.get()
            if sentence is None:
                break
            if turn.tts_start_ns is None:
                turn.mark("tts_start_ns")
            await _emit_tts_audio(tts, sentence, turn, send_audio)
        if turn.tts_start_ns is not None:
            turn.mark("tts_end_ns")

    tts_task = asyncio.create_task(_tts_worker())
    text_buffer = ""

    try:
        async for delta in llm.stream_chat(messages):
            if turn.llm_first_token_ns is None:
                turn.mark("llm_first_token_ns")
            turn.llm_output_tokens += 1
            full_response_parts.append(delta)
            text_buffer += delta
            await send_event({"type": "llm_delta", "turn_id": turn.turn_id, "delta": delta})

            while True:
                chunk, text_buffer = extract_speakable_chunk(text_buffer)
                if chunk is None:
                    break
                if turn.llm_first_sentence_ns is None:
                    turn.mark("llm_first_sentence_ns")
                await tts_queue.put(chunk)

        turn.mark("llm_end_ns")
        remainder = text_buffer.strip()
        if remainder:
            if turn.llm_first_sentence_ns is None:
                turn.mark("llm_first_sentence_ns")
            await tts_queue.put(remainder)
    finally:
        await tts_queue.put(None)
        await tts_task

    full_response = "".join(full_response_parts).strip()
    turn.response_text = full_response
    if full_response and memory_router is not None:
        memory_router.on_turn_finished(
            [*history, {"role": "user", "content": transcript}, {"role": "assistant", "content": full_response}]
        )
    return full_response
