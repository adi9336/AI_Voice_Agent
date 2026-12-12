"""Interactive manual tester for Hybrid RAG (VOICEAGENTRAG + Sarvam) with JSONL log recording."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from voice_agent_lab.audio import SAMPLE_RATE, generate_sine_pcm16
from voice_agent_lab.metrics import TurnMetrics
from voice_agent_lab.pipeline import run_cascaded_turn
from voice_agent_lab.providers import OpenAICompatibleLLM, ToneTTS
from voice_agent_lab.rag import (
    GeminiEmbeddingProvider,
    HashNGramEmbedder,
    HybridMemoryRouter,
    InMemoryVectorStore,
    LLMTopicPredictor,
    SemanticCache,
    load_pdf_chunks,
)
from voice_agent_lab.registry import ProviderRegistry

VOICE_SYSTEM_PROMPT = (
    "You are an Indian banking voice assistant answering strictly from the provided RBI circular excerpts. "
    "Reply in 1 to 3 short spoken sentences with no markdown or bullet lists. "
    "Spell out numbers and percentages naturally for speech. "
    "If the excerpts do not contain the answer, say you would need to check because it is not in this circular."
)


class _ManualTextSTT:
    def __init__(self, text: str) -> None:
        self.name = "manual-cli-stt"
        self._text = text

    async def transcribe(self, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> str:
        return self._text


async def run_interactive(args: argparse.Namespace) -> None:
    load_dotenv()
    pdf_path = Path(args.pdf)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    chunks = load_pdf_chunks(pdf_path, max_chars=750, overlap=80)
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    groq_key = os.getenv("GROQ_API_KEY")
    if not groq_key:
        raise RuntimeError("GROQ_API_KEY is required in .env")

    if not args.offline_embed and gemini_key:
        embedder: Any = GeminiEmbeddingProvider(api_key=gemini_key, dim=256)
        cache = SemanticCache(similarity_threshold=0.40)
    else:
        embedder = HashNGramEmbedder(dim=512)
        cache = SemanticCache(similarity_threshold=0.22)

    store = InMemoryVectorStore(chunks, embedder, simulated_latency_ms=args.db_latency_ms)
    await store.index()

    llm = OpenAICompatibleLLM(
        model=args.model,
        api_key=groq_key,
        base_url="https://api.groq.com/openai/v1",
        label="groq",
        max_tokens=600,
    )
    if args.tts:
        tts: Any = ProviderRegistry().get_tts("kokoro-onnx", "af_heart", 1.0)
        await asyncio.to_thread(tts.warmup)
    else:
        tts = ToneTTS()

    router = HybridMemoryRouter(
        vector_store=store,
        embedder=embedder,
        cache=cache,
        predictor=LLMTopicPredictor(llm),
        top_k=args.top_k,
        enable_partial_prefetch=True,
        enable_slow_thinker=True,
    )

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"\nLoaded {len(chunks)} chunks from {pdf_path} | Embedder: {embedder.name} | LLM: {llm.name}")
    print(f"Recording JSONL turn logs to: {log_path}")
    print("Commands: '/stats' for cache metrics, '/reset' to clear history, '/quit' to exit.")
    print("Tip: Type 'partial phrase | full question' to test Sarvam partial-STT pre-fetch.\n")

    history: list[dict[str, str]] = [{"role": "system", "content": VOICE_SYSTEM_PROMPT}]
    pcm_dummy = generate_sine_pcm16(duration_ms=80)
    turn_id = 0

    try:
        while True:
            try:
                raw = await asyncio.to_thread(input, "You > ")
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            line = raw.strip()
            if not line:
                continue
            if line in ("/quit", "/exit", "quit", "exit"):
                break
            if line == "/stats":
                print(
                    f"[Cache] hits={router.cache.hits} misses={router.cache.misses} "
                    f"entries={len(router.cache)} slow_thinker_runs={router.slow_thinker.predictions_run} "
                    f"vector_store_calls={store.search_calls}"
                )
                continue
            if line == "/reset":
                history = [{"role": "system", "content": VOICE_SYSTEM_PROMPT}]
                print("[History reset]")
                continue

            turn_id += 1
            partial_q: str | None = None
            final_q = line
            if "|" in line:
                left, right = line.split("|", 1)
                partial_q = left.strip()
                final_q = right.strip()

            router.start_turn(turn_id)
            if partial_q:
                fired = router.on_partial_transcript(turn_id, partial_q)
                print(f"[Partial STT] '{partial_q}' -> prefetch_fired={fired}")
                await asyncio.sleep(args.partial_overlap_ms / 1000.0)

            turn = TurnMetrics(turn_id=turn_id)
            turn.mark("speech_end_ns")

            events: list[dict[str, Any]] = []

            async def _capture_event(evt: dict[str, Any]) -> None:
                events.append(evt)

            reply = await run_cascaded_turn(
                audio_pcm16=pcm_dummy,
                history=history,
                stt=_ManualTextSTT(final_q),
                llm=llm,
                tts=tts,
                turn=turn,
                streaming_overlap=True,
                send_audio=lambda _b: asyncio.sleep(0),
                send_event=_capture_event,
                memory_router=router,
            )

            history.append({"role": "user", "content": final_q})
            history.append({"role": "assistant", "content": reply})
            if len(history) > 9:
                history = [history[0], *history[-8:]]

            summary = turn.summary()
            record = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "pdf": str(pdf_path),
                "partial_query": partial_q,
                **summary,
                "cache_hits": router.cache.hits,
                "cache_misses": router.cache.misses,
                "cache_entries": len(router.cache),
                "slow_thinker_runs": router.slow_thinker.predictions_run,
                "vector_store_calls": store.search_calls,
            }
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")

            print(f"Bot > {reply}")
            print(
                f"      [RAG] source={summary['rag_source']} rag_ms={summary['rag_ms']}ms "
                f"chunks={summary['rag_chunks_count']} | "
                f"[Latency] TTFT={summary['llm_ttft_ms']}ms TTFS={summary['llm_ttfs_ms']}ms "
                f"TTS_TTFB={summary['tts_ttfb_ms']}ms E2E={summary['e2e_voice_latency_ms']}ms\n"
            )
    finally:
        await router.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual interactive RAG + voice pipeline tester")
    parser.add_argument("--pdf", default="data/rbi_emi_faq.pdf", help="Path to PDF knowledge base")
    parser.add_argument("--log", default="logs/manual_rag_test.jsonl", help="JSONL output log path")
    parser.add_argument("--model", default="openai/gpt-oss-20b", help="Groq LLM model ID")
    parser.add_argument("--top-k", type=int, default=4, help="Retrieved chunks per turn")
    parser.add_argument("--db-latency-ms", type=float, default=110.0, help="Simulated vector DB RTT (ms)")
    parser.add_argument("--partial-overlap-ms", type=float, default=550.0, help="Speech overlap window after partial STT (ms)")
    parser.add_argument("--tts", action="store_true", help="Run Kokoro ONNX TTS instead of fast ToneTTS")
    parser.add_argument("--offline-embed", action="store_true", help="Use local HashNGramEmbedder instead of Gemini")
    args = parser.parse_args()
    asyncio.run(run_interactive(args))


if __name__ == "__main__":
    main()
