"""Phase 4 tests: Real RBI EMI FAQ PDF ingestion and hybrid RAG voice pipeline verification."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

from voice_agent_lab.audio import SAMPLE_RATE, generate_sine_pcm16
from voice_agent_lab.metrics import TurnMetrics
from voice_agent_lab.pipeline import run_cascaded_turn
from voice_agent_lab.rag import (
    HashNGramEmbedder,
    HybridMemoryRouter,
    InMemoryVectorStore,
    SemanticCache,
    load_pdf_chunks,
)

RBI_PDF_PATH = Path(__file__).resolve().parents[1] / "data" / "rbi_emi_faq.pdf"


class _FixedSTT:
    def __init__(self, text: str) -> None:
        self.name = "rbi-stub-stt"
        self._text = text

    async def transcribe(self, pcm16: bytes, sample_rate: int = SAMPLE_RATE) -> str:
        await asyncio.sleep(0.005)
        return self._text


class _GroundedVoiceLLM:
    def __init__(self) -> None:
        self.name = "rbi-stub-llm"
        self.prompts_seen: list[list[dict[str, str]]] = []

    async def stream_chat(self, messages: list[dict[str, str]]) -> AsyncIterator[str]:
        self.prompts_seen.append(list(messages))
        yield "Under the RBI circular, borrowers can extend tenure, increase EMI, switch to fixed rate, or prepay. "
        yield "Quarterly statements must also disclose remaining EMIs and annualized interest rate."


class _StubTTS:
    name = "rbi-stub-tts"
    sample_rate = 16_000

    async def stream_synthesize(self, text: str) -> AsyncIterator[bytes]:
        yield generate_sine_pcm16(duration_ms=50, sample_rate=16_000)


def test_load_rbi_emi_pdf_chunks_preserves_qa_sections() -> None:
    assert RBI_PDF_PATH.exists(), f"Missing PDF fixture: {RBI_PDF_PATH}"
    chunks = load_pdf_chunks(RBI_PDF_PATH, max_chars=750, overlap=80)
    assert len(chunks) >= 8

    titles = "\n".join(c.title for c in chunks)
    # Deleted Q.4 / Q.5 placeholders should be skipped, while real Q&As remain intact
    assert "Q.1" in titles
    assert "Q.2" in titles
    assert "Q.3" in titles
    assert "Q.7" in titles
    assert "Q.8" in titles
    assert "Q.9" in titles
    assert "Q.4" not in titles
    assert "Q.5" not in titles


def test_rbi_emi_pdf_hybrid_rag_and_cascaded_pipeline() -> None:
    async def _run() -> None:
        chunks = load_pdf_chunks(RBI_PDF_PATH, max_chars=750, overlap=80)
        embedder = HashNGramEmbedder(dim=512)
        store = InMemoryVectorStore(chunks, embedder, simulated_latency_ms=80.0)
        await store.index()

        router = HybridMemoryRouter(
            vector_store=store,
            embedder=embedder,
            cache=SemanticCache(similarity_threshold=0.22),
            top_k=3,
        )
        llm = _GroundedVoiceLLM()
        tts = _StubTTS()
        pcm = generate_sine_pcm16(duration_ms=80)
        history: list[dict[str, str]] = [
            {
                "role": "system",
                "content": "You are an Indian banking voice assistant. Reply in 1 to 2 short spoken sentences.",
            }
        ]

        try:
            # Turn 1: Long question with Sarvam 3+ word partial-STT pre-fetch
            router.start_turn(1)
            assert router.on_partial_transcript(1, "What options do borrowers have when EMI") is True
            await asyncio.sleep(0.10)

            t1 = TurnMetrics(turn_id=1)
            t1.mark("speech_end_ns")
            reply1 = await run_cascaded_turn(
                audio_pcm16=pcm,
                history=history,
                stt=_FixedSTT("What options do borrowers have when EMI increases on floating loans?"),
                llm=llm,
                tts=tts,
                turn=t1,
                streaming_overlap=True,
                send_audio=lambda _b: asyncio.sleep(0),
                send_event=lambda _e: asyncio.sleep(0),
                memory_router=router,
            )
            s1 = t1.summary()
            assert s1["rag_source"] == "prefetch"
            assert s1["rag_ms"] is not None and s1["rag_ms"] < 15.0
            assert "prepay" in reply1
            assert any("elongation" in m["content"].lower() or "prepay" in m["content"].lower() for m in llm.prompts_seen[-1])

            # Turn 2: Direct retrieval on UCB 20-year housing loan tenure
            t2 = TurnMetrics(turn_id=2)
            t2.mark("speech_end_ns")
            await run_cascaded_turn(
                audio_pcm16=pcm,
                history=history,
                stt=_FixedSTT("Can UCB extend housing loan tenure beyond 20 years during switchover?"),
                llm=llm,
                tts=tts,
                turn=t2,
                streaming_overlap=True,
                send_audio=lambda _b: asyncio.sleep(0),
                send_event=lambda _e: asyncio.sleep(0),
                memory_router=router,
            )
            assert any("UCBs" in m["content"] and "20 years" in m["content"] for m in llm.prompts_seen[-1])

            # Turn 3: Acronym query ("MCLR") must surface Q.6 via dual-path keyword fusion
            t3 = TurnMetrics(turn_id=3)
            t3.mark("speech_end_ns")
            await run_cascaded_turn(
                audio_pcm16=pcm,
                history=history,
                stt=_FixedSTT("Does this apply to MCLR loans?"),
                llm=llm,
                tts=tts,
                turn=t3,
                streaming_overlap=True,
                send_audio=lambda _b: asyncio.sleep(0),
                send_event=lambda _e: asyncio.sleep(0),
                memory_router=router,
            )
            assert any("MCLR" in m["content"] for m in llm.prompts_seen[-1])
        finally:
            await router.aclose()

    asyncio.run(_run())


def test_kb_upload_list_and_ws_dynamic_switch() -> None:
    from fastapi.testclient import TestClient

    from voice_agent_lab.server import DATA_DIR, app

    client = TestClient(app)
    res_list = client.get("/api/kb/list")
    assert res_list.status_code == 200
    assert any(p["name"] == "rbi_emi_faq.pdf" for p in res_list.json()["pdfs"])

    # Reject non-PDF upload cleanly
    bad = client.post("/api/kb/upload?filename=not_a_pdf.pdf", content=b"plain text")
    assert bad.status_code == 400

    # Upload real PDF bytes under a test filename and clean up afterwards
    pdf_bytes = RBI_PDF_PATH.read_bytes()
    uploaded_path = DATA_DIR / "uploads" / "test_upload_emi.pdf"
    try:
        ok = client.post("/api/kb/upload?filename=test_upload_emi.pdf", content=pdf_bytes)
        assert ok.status_code == 200
        body = ok.json()
        assert body["name"] == "test_upload_emi.pdf"
        assert body["chunks"] >= 8

        with client.websocket_connect("/ws/audio") as ws:
            cfg = ws.receive_json()
            assert cfg["type"] == "session_config"
            ws.send_json({"type": "configure", "kb_pdf": body["kb_pdf"], "rag_mode": "hybrid"})
            updated = ws.receive_json()
            assert updated["type"] == "config_updated"
            assert updated["config"]["kb_pdf"] == body["kb_pdf"]
            assert updated["config"]["rag_mode"] == "hybrid"

            ws.send_json({"type": "configure", "rag_mode": "full-kb"})
            updated2 = ws.receive_json()
            assert updated2["config"]["rag_mode"] == "full-kb"
    finally:
        uploaded_path.unlink(missing_ok=True)
