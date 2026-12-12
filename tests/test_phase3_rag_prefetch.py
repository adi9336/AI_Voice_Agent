"""Phase 3 tests: SemanticCache, SlowThinker, Sarvam Partial-STT Pre-Fetch, and Hybrid Pipeline."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator

from voice_agent_lab.audio import SAMPLE_RATE, generate_sine_pcm16
from voice_agent_lab.metrics import TurnMetrics
from voice_agent_lab.pipeline import run_cascaded_turn
from voice_agent_lab.rag import (
    DocumentChunk,
    HashNGramEmbedder,
    HybridMemoryRouter,
    InMemoryVectorStore,
    SemanticCache,
    chunk_markdown,
)

SAMPLE_KB = """
# Minor in AI Program
The Minor in AI costs Rupees sixty thousand and includes twelve weeks of live sessions with mentors.
Students build end-to-end machine learning projects and receive a completion certificate.

# Pricing EMI and Discounts
Monthly EMI installment plans are available for three or six months at zero extra interest.
Group discounts of fifteen percent apply for three or more learners enrolling together.
Early bird pricing saves ten percent when registered two weeks before cohort start.

# API Integration and Authentication
Authenticate requests using a Bearer token in the Authorization header.
The contacts endpoint supports pagination with limit and cursor query parameters.
Rate limits are set to one hundred requests per minute on standard plans.

# Security and Compliance
Our platform is SOC 2 Type II certified with AES-256 encryption at rest and TLS 1.3 in transit.
Enterprise workspaces support SSO via SAML and role-based access control.

# Refund Policy
Full refunds are available within seven days of cohort launch if fewer than two live sessions were attended.
""".strip()


class _EchoQuerySTT:
    def __init__(self, transcript: str) -> None:
        self.name = "stub-stt"
        self._transcript = transcript

    async def transcribe(self, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> str:
        await asyncio.sleep(0.005)
        return self._transcript


class _CapturingLLM:
    def __init__(self) -> None:
        self.name = "stub-llm"
        self.last_messages: list[dict[str, str]] = []

    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        self.last_messages = list(messages)
        yield "Here is the verified answer."


class _StubTTS:
    name = "stub-tts"
    sample_rate = 16_000

    async def stream_synthesize(self, text: str) -> AsyncIterator[bytes]:
        yield generate_sine_pcm16(duration_ms=40, sample_rate=16_000)


def test_chunk_markdown_and_keyword_search() -> None:
    chunks = chunk_markdown(SAMPLE_KB, max_chars=200, overlap=30)
    assert len(chunks) >= 5
    titles = {c.title for c in chunks}
    assert "Minor in AI Program" in titles
    assert "Pricing EMI and Discounts" in titles

    embedder = HashNGramEmbedder(dim=256)
    store = InMemoryVectorStore(chunks, embedder)
    hits = store.keyword_search("EMI installment discounts", top_k=2)
    assert hits
    assert hits[0].title == "Pricing EMI and Discounts"


def test_semantic_cache_doc_indexing_dedup_lru_and_ttl() -> None:
    async def _run() -> None:
        embedder = HashNGramEmbedder(dim=512)
        embs = await embedder.embed(
            [
                "Pricing EMI and Discounts: Monthly EMI installment plans and group discounts",
                "Security and Compliance: SOC 2 Type II certified with AES-256 encryption",
                "Pricing EMI and Discounts: Monthly EMI installment plans and group discounts",
            ]
        )

        cache = SemanticCache(max_size=2, ttl_s=0.15, similarity_threshold=0.30, dedup_threshold=0.95)
        c1 = DocumentChunk("c1", "Pricing", "Monthly EMI installment plans and group discounts", embs[0])
        c2 = DocumentChunk("c2", "Security", "SOC 2 Type II certified with AES-256 encryption", embs[1])
        c1_dup = DocumentChunk("c1_dup", "Pricing", "Monthly EMI installment plans and group discounts", embs[2])

        cache.put(c1)
        cache.put(c1_dup)  # Near-duplicate (>0.95) updates existing entry instead of growing size
        assert len(cache) == 1

        cache.put(c2)
        assert len(cache) == 2

        # Touch pricing entry so c2 becomes LRU
        q_price = (await embedder.embed(["EMI installment plans discounts"]))[0]
        got = cache.get(q_price, top_k=1)
        assert got and got[0].chunk_id in {"c1", "c1_dup"}
        assert cache.hits == 1

        # Add c3 -> evicts LRU (c2)
        emb3 = (await embedder.embed(["Refund policy within seven days"]))[0]
        cache.put(DocumentChunk("c3", "Refunds", "Full refunds within seven days", emb3))
        assert cache.evictions == 1
        assert len(cache) == 2

        # Wait for TTL expiry
        await asyncio.sleep(0.18)
        assert len(cache) == 0

    asyncio.run(_run())


def test_slow_thinker_handles_short_followup_after_cold_start() -> None:
    async def _run() -> None:
        chunks = chunk_markdown(SAMPLE_KB, max_chars=280, overlap=40)
        embedder = HashNGramEmbedder(dim=512)
        store = InMemoryVectorStore(chunks, embedder, simulated_latency_ms=80.0)
        await store.index()

        router = HybridMemoryRouter(
            vector_store=store,
            embedder=embedder,
            cache=SemanticCache(similarity_threshold=0.25),
            top_k=3,
            enable_partial_prefetch=False,  # Isolate VOICEAGENTRAG SlowThinker + FastTalker
            enable_slow_thinker=True,
        )
        try:
            # Turn 1: Cold start -> hits vector_store (~80ms)
            r1 = await router.retrieve(1, "What is the pricing for the Minor in AI program?")
            assert r1.source == "vector_store"
            assert not r1.cache_hit
            assert r1.latency_ms >= 70.0

            # Simulate inter-turn response + background prediction during user pause
            router.on_turn_finished(
                [
                    {"role": "user", "content": "What is the pricing for the Minor in AI program?"},
                    {"role": "assistant", "content": "The Minor in AI costs Rupees sixty thousand."},
                ]
            )
            await router.slow_thinker.drain()
            assert router.slow_thinker.predictions_run >= 1

            # Turn 2: Very short follow-up (<3 words) where partial-STT wouldn't fire
            r2 = await router.retrieve(2, "EMI discounts?")
            assert r2.source == "semantic_cache"
            assert r2.cache_hit
            assert r2.latency_ms < 15.0
            assert any("EMI" in c.text or "Pricing" in c.title for c in r2.chunks)
        finally:
            await router.aclose()

    asyncio.run(_run())


def test_sarvam_partial_stt_prefetch_eliminates_cold_start_latency() -> None:
    async def _run() -> None:
        chunks = chunk_markdown(SAMPLE_KB, max_chars=280, overlap=40)
        embedder = HashNGramEmbedder(dim=512)
        store = InMemoryVectorStore(chunks, embedder, simulated_latency_ms=90.0)
        await store.index()

        router = HybridMemoryRouter(
            vector_store=store,
            embedder=embedder,
            cache=SemanticCache(similarity_threshold=0.25),
            top_k=3,
            partial_min_words=3,
            enable_partial_prefetch=True,
            enable_slow_thinker=False,  # Isolate Sarvam partial-STT pre-fetch
        )
        try:
            router.start_turn(1)

            # < 3 words or pure stopwords should NOT fire early
            assert router.on_partial_transcript(1, "Tell") is False
            assert router.on_partial_transcript(1, "Tell me") is False
            assert router.on_partial_transcript(1, "What is the") is False

            # Content-bearing 3+ word partial triggers async retrieval while user keeps talking
            assert router.on_partial_transcript(1, "Tell me about SOC 2 security") is True

            # Simulate remaining user speech duration (110ms) overlapping the 90ms DB query
            await asyncio.sleep(0.11)

            r1 = await router.retrieve(1, "Tell me about SOC 2 security and compliance")
            assert r1.source == "prefetch"
            assert r1.prefetch_hit
            assert r1.latency_ms < 10.0  # Already finished before speech ended!
            assert any("SOC 2" in c.text for c in r1.chunks)
        finally:
            await router.aclose()

    asyncio.run(_run())


def test_pipeline_integration_with_hybrid_rag_and_metrics() -> None:
    async def _run() -> None:
        chunks = chunk_markdown(SAMPLE_KB, max_chars=280, overlap=40)
        embedder = HashNGramEmbedder(dim=512)
        store = InMemoryVectorStore(chunks, embedder, simulated_latency_ms=50.0)
        await store.index()

        router = HybridMemoryRouter(
            vector_store=store,
            embedder=embedder,
            cache=SemanticCache(similarity_threshold=0.25),
            top_k=2,
        )
        try:
            pcm = generate_sine_pcm16(duration_ms=80)
            llm = _CapturingLLM()
            events: list[dict[str, object]] = []

            # Simulate streaming partial STT hitting 3+ words before utterance_end
            router.start_turn(1)
            router.on_partial_transcript(1, "Explain Minor in AI pricing")
            await asyncio.sleep(0.07)

            turn = TurnMetrics(turn_id=1)
            turn.mark("speech_end_ns")
            reply = await run_cascaded_turn(
                audio_pcm16=pcm,
                history=[{"role": "system", "content": "Be concise."}],
                stt=_EchoQuerySTT("Explain Minor in AI pricing and duration"),
                llm=llm,
                tts=_StubTTS(),
                turn=turn,
                streaming_overlap=True,
                send_audio=lambda _b: asyncio.sleep(0),
                send_event=lambda e: events.append(e) or asyncio.sleep(0),
                memory_router=router,
            )
            await router.slow_thinker.drain()

            summary = turn.summary()
            assert reply == "Here is the verified answer."
            assert summary["rag_source"] == "prefetch"
            assert summary["rag_ms"] is not None and summary["rag_ms"] < 15.0
            assert summary["rag_chunks_count"] >= 1
            assert any(evt.get("type") == "rag_context" for evt in events)
            # Verified KB excerpt was injected into LLM messages
            assert any("sixty thousand" in m["content"] for m in llm.last_messages)
        finally:
            await router.aclose()

    asyncio.run(_run())


def test_hybrid_outperforms_baseline_across_mixed_conversation() -> None:
    """Compare Baseline RAG vs. Hybrid (VOICEAGENTRAG + Sarvam) over a 6-turn mixed call."""

    async def _run() -> tuple[list[float], list[float], list[str]]:
        chunks = chunk_markdown(SAMPLE_KB, max_chars=260, overlap=30)
        embedder = HashNGramEmbedder(dim=512)
        # Simulated remote vector DB round-trip (100ms per query)
        store = InMemoryVectorStore(chunks, embedder, simulated_latency_ms=100.0)
        await store.index()

        # Turns mix deep-dive follow-ups (short) + sudden topic jumps (long)
        scripted_turns = [
            ("What is Minor in AI pricing?", "What is Minor in AI pricing?", True),
            ("EMI?", None, False),  # Too short for partial STT -> relies on SlowThinker cache
            ("Group discounts?", None, False),  # Too short for partial STT -> relies on cache
            ("How does API authentication work?", "How does API authentication", True),  # Topic jump
            ("Rate limits?", None, False),  # Follow-up in API cluster -> relies on SlowThinker
            ("What is your SOC 2 security policy?", "What is your SOC 2 security", True),  # Jump
        ]

        # 1. Baseline: no cache, no partial prefetch
        baseline_latencies: list[float] = []
        baseline_router = HybridMemoryRouter(
            vector_store=store,
            embedder=embedder,
            cache=SemanticCache(max_size=0, similarity_threshold=1.1),
            top_k=3,
            enable_partial_prefetch=False,
            enable_slow_thinker=False,
        )
        for idx, (final_q, _, _) in enumerate(scripted_turns, start=1):
            res = await baseline_router.retrieve(idx, final_q)
            baseline_latencies.append(res.latency_ms)
        await baseline_router.aclose()

        # 2. Hybrid: VOICEAGENTRAG SlowThinker + Sarvam Partial-STT Prefetch
        hybrid_latencies: list[float] = []
        hybrid_sources: list[str] = []
        hybrid_router = HybridMemoryRouter(
            vector_store=store,
            embedder=embedder,
            cache=SemanticCache(similarity_threshold=0.25),
            top_k=3,
            enable_partial_prefetch=True,
            enable_slow_thinker=True,
        )
        history: list[dict[str, str]] = []
        try:
            for idx, (final_q, partial_q, is_long) in enumerate(scripted_turns, start=1):
                hybrid_router.start_turn(idx)
                if is_long and partial_q:
                    hybrid_router.on_partial_transcript(idx, partial_q)
                    await asyncio.sleep(0.11)  # Overlap with user finishing sentence
                res = await hybrid_router.retrieve(idx, final_q)
                hybrid_latencies.append(res.latency_ms)
                hybrid_sources.append(res.source)

                history.append({"role": "user", "content": final_q})
                history.append({"role": "assistant", "content": "Answer provided."})
                hybrid_router.on_turn_finished(history)
                await hybrid_router.slow_thinker.drain()
        finally:
            await hybrid_router.aclose()

        return baseline_latencies, hybrid_latencies, hybrid_sources

    t0 = time.perf_counter()
    baseline_ms, hybrid_ms, sources = asyncio.run(_run())
    _ = t0

    assert all(ms >= 90.0 for ms in baseline_ms)
    # Every turn after Turn 1 (plus long topic-jump turns via partial STT) avoids the 100ms wait
    assert sum(hybrid_ms) < sum(baseline_ms) * 0.4
    assert "prefetch" in sources
    assert "semantic_cache" in sources
