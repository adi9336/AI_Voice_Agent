"""Live end-to-end voice RAG benchmark on data/rbi_emi_faq.pdf.

Uses real Gemini 256-dim embeddings, Groq Llama 3.3 70B LLM, Kokoro ONNX TTS,
VOICEAGENTRAG SemanticCache + SlowThinker, and Sarvam partial-STT pre-fetch.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv

from voice_agent_lab.audio import SAMPLE_RATE, generate_sine_pcm16
from voice_agent_lab.metrics import TurnMetrics
from voice_agent_lab.pipeline import run_cascaded_turn
from voice_agent_lab.providers import OpenAICompatibleLLM
from voice_agent_lab.rag import (
    GeminiEmbeddingProvider,
    HybridMemoryRouter,
    InMemoryVectorStore,
    LLMTopicPredictor,
    SemanticCache,
    load_pdf_chunks,
)
from voice_agent_lab.registry import ProviderRegistry

PDF_PATH = Path(__file__).resolve().parents[1] / "data" / "rbi_emi_faq.pdf"

VOICE_SYSTEM_PROMPT = (
    "You are an Indian banking voice assistant answering questions strictly from the RBI circular excerpts provided. "
    "Use 1 to 3 short flowing spoken sentences with no bullet points or markdown. "
    "Spell out numbers and percentages naturally for speech. "
    "If the provided excerpts do not contain the answer, clearly say you would need to check and that it is not covered in this RBI circular."
)


class _ScriptedSTT:
    def __init__(self, text: str) -> None:
        self.name = "scripted-stt"
        self._text = text

    async def transcribe(self, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> str:
        return self._text


async def main() -> None:
    load_dotenv()
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not gemini_key or not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GEMINI_API_KEY and GROQ_API_KEY are required in .env for the live benchmark.")

    chunks = load_pdf_chunks(PDF_PATH, max_chars=750, overlap=80)
    print(f"Loaded {len(chunks)} chunks from {PDF_PATH.name}")

    embedder = GeminiEmbeddingProvider(api_key=gemini_key, model="gemini-embedding-001", dim=256)
    # Add 110ms simulated remote vector DB RTT (matching VOICEAGENTRAG Qdrant baseline) on top of live Gemini embed
    store = InMemoryVectorStore(chunks, embedder, simulated_latency_ms=110.0)
    await store.index()
    print(f"Indexed {len(chunks)} chunks with {embedder.name}")

    registry = ProviderRegistry()
    llm = OpenAICompatibleLLM(
        model="openai/gpt-oss-20b",
        api_key=os.getenv("GROQ_API_KEY"),
        base_url="https://api.groq.com/openai/v1",
        label="groq",
        max_tokens=600,
    )
    tts = registry.get_tts("kokoro-onnx", "af_heart", 1.0)
    await asyncio.to_thread(tts.warmup)

    router = HybridMemoryRouter(
        vector_store=store,
        embedder=embedder,
        cache=SemanticCache(similarity_threshold=0.40),
        predictor=LLMTopicPredictor(llm),
        top_k=4,
        enable_partial_prefetch=True,
        enable_slow_thinker=True,
    )

    # Mix of partial-STT topic jumps, short <3-word follow-ups, and an out-of-KB boundary query
    turns = [
        (
            "What options does RBI give borrowers when floating EMI interest rates increase?",
            "What options does RBI give borrowers when floating EMI",
        ),
        ("Switching charges?", None),
        ("Quarterly statements?", None),
        (
            "Does this circular apply to existing borrowers too?",
            "Does this circular apply to existing borrowers",
        ),
        (
            "What is SBI's current home loan interest rate today?",
            "What is SBI current home loan",
        ),
    ]

    history: list[dict[str, str]] = [{"role": "system", "content": VOICE_SYSTEM_PROMPT}]
    pcm_dummy = generate_sine_pcm16(duration_ms=80)

    try:
        for idx, (final_q, partial_q) in enumerate(turns, start=1):
            router.start_turn(idx)
            if partial_q:
                router.on_partial_transcript(idx, partial_q)
                # Simulate user continuing to speak while partial RAG runs
                await asyncio.sleep(0.55)

            turn = TurnMetrics(turn_id=idx)
            turn.mark("speech_end_ns")

            audio_bytes = 0

            async def _count_audio(chunk: bytes) -> None:
                nonlocal audio_bytes
                audio_bytes += len(chunk)

            reply = await run_cascaded_turn(
                audio_pcm16=pcm_dummy,
                history=history,
                stt=_ScriptedSTT(final_q),
                llm=llm,
                tts=tts,
                turn=turn,
                streaming_overlap=True,
                send_audio=_count_audio,
                send_event=lambda _e: asyncio.sleep(0),
                memory_router=router,
            )
            history.append({"role": "user", "content": final_q})
            history.append({"role": "assistant", "content": reply})
            if len(history) > 9:
                history = [history[0], *history[-8:]]

            s = turn.summary()
            print(
                f"\n--- Turn {idx} ---\n"
                f"User:       {final_q}\n"
                f"RAG:        source={s['rag_source']} | rag_ms={s['rag_ms']} ms | chunks={s['rag_chunks_count']}\n"
                f"Latency:    LLM_TTFT={s['llm_ttft_ms']} ms | LLM_TTFS={s['llm_ttfs_ms']} ms | "
                f"TTS_TTFB={s['tts_ttfb_ms']} ms | E2E={s['e2e_voice_latency_ms']} ms\n"
                f"Audio Out:  {s['tts_audio_duration_ms']} ms ({audio_bytes} bytes PCM16)\n"
                f"Assistant:  {reply}"
            )
            # Simulate human listening/thinking gap (~1.5s) so SlowThinker finishes predictions
            await asyncio.sleep(1.0)
            await router.slow_thinker.drain()

        print(
            f"\nCache stats: hits={router.cache.hits}, misses={router.cache.misses}, "
            f"entries={len(router.cache)}, slow_thinker_runs={router.slow_thinker.predictions_run}, "
            f"vector_store_calls={store.search_calls}"
        )
    finally:
        await router.aclose()


if __name__ == "__main__":
    asyncio.run(main())
