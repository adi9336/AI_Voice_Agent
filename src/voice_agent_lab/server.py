"""FastAPI + WebSocket server for voice agent streaming and latency benchmarking."""

from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

from voice_agent_lab.audio import (
    SAMPLE_RATE,
    VAD_FRAME_BYTES,
    compute_rms_dbfs,
    frame_duration_ms,
    generate_sine_pcm16,
)
from voice_agent_lab.config import AgentConfig
from voice_agent_lab.metrics import TurnMetrics, now_ns
from voice_agent_lab.pipeline import run_cascaded_turn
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

STATIC_DIR = Path(__file__).resolve().parent / "static"
DATA_DIR = Path(__file__).resolve().parents[2] / "data"
TURN_LOG_PATH = Path(os.getenv("VOICE_TURN_LOG", "logs/voice_turns.jsonl"))


def _record_turn_log(summary: dict[str, Any], log_path: Path = TURN_LOG_PATH) -> None:
    """Append one completed turn telemetry record as JSONL for offline analysis."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": datetime.now(timezone.utc).isoformat(), **summary}
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


_KB_SYSTEM_PROMPT = (
    "You are a concise, natural-sounding Indian voice assistant. "
    "Maintain multi-turn conversation context and answer using only the verified knowledge base excerpts provided. "
    "Reply in 1 to 3 short spoken sentences without markdown or bullet points, and spell out numbers naturally. "
    "If the excerpts do not contain the answer, say you would need to check."
)

VALID_RAG_MODES = ("hybrid", "hybrid-gemini", "baseline-gemini", "full-kb", "off")


async def _build_router_for_mode(
    kb_pdf: str,
    rag_mode: str,
    cfg: AgentConfig,
    registry: ProviderRegistry,
) -> HybridMemoryRouter | None:
    """Build a HybridMemoryRouter configured for the selected comparison mode."""
    if not kb_pdf or not Path(kb_pdf).exists() or rag_mode in ("off", "full-kb"):
        return None
    chunks = load_pdf_chunks(kb_pdf, max_chars=1000, overlap=80)
    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if rag_mode in ("hybrid-gemini", "baseline-gemini") and gemini_key:
        embedder: Any = GeminiEmbeddingProvider(api_key=gemini_key, dim=256)
        tau = 0.40
    else:
        embedder = HashNGramEmbedder(dim=512)
        tau = 0.22

    store = InMemoryVectorStore(chunks, embedder)
    await store.index()

    is_baseline = rag_mode == "baseline-gemini"
    cache = SemanticCache(max_size=0, similarity_threshold=1.1) if is_baseline else SemanticCache(similarity_threshold=tau)
    predictor: Any = None
    if not is_baseline:
        try:
            predictor = LLMTopicPredictor(registry.get_llm(cfg.llm_backend, cfg.llm_model))
        except Exception:
            predictor = None

    return HybridMemoryRouter(
        vector_store=store,
        embedder=embedder,
        cache=cache,
        predictor=predictor,
        top_k=4,
        enable_partial_prefetch=not is_baseline,
        enable_slow_thinker=not is_baseline,
        enable_keyword_fusion=not is_baseline,
    )

app = FastAPI(title="AI Voice Agent Lab", version="0.2.0")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.state.registry = ProviderRegistry()


@app.get("/")
async def index() -> FileResponse:
    """Serve the interactive Voice Agent Telemetry Console."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, str]:
    """Basic health check endpoint."""
    return {"status": "ok"}


@app.get("/api/capabilities")
async def capabilities() -> dict[str, Any]:
    """Report available GPU acceleration and configured cloud API keys."""
    cuda_available = False
    gpu_name = None
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        if cuda_available:
            gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        pass

    return {
        "cuda": cuda_available,
        "gpu_name": gpu_name,
        "keys": {
            "openai": bool(os.getenv("OPENAI_API_KEY")),
            "groq": bool(os.getenv("GROQ_API_KEY")),
            "gemini": bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
            "deepgram": bool(os.getenv("DEEPGRAM_API_KEY")),
            "elevenlabs": bool(os.getenv("ELEVENLABS_API_KEY")),
        },
    }


@app.get("/api/kb/list")
async def list_kb_pdfs() -> dict[str, Any]:
    """List available PDF knowledge bases under data/ and data/uploads/."""
    pdfs: list[dict[str, Any]] = []
    if DATA_DIR.exists():
        for pdf in sorted(DATA_DIR.rglob("*.pdf")):
            if pdf.is_file():
                pdfs.append(
                    {
                        "path": str(pdf),
                        "name": pdf.name,
                        "size_kb": round(pdf.stat().st_size / 1024.0, 1),
                    }
                )
    active_env = os.getenv("VOICE_KB_PDF", "").strip()
    resolved_default = str(Path(active_env).resolve()) if active_env and Path(active_env).exists() else None
    return {"pdfs": pdfs, "default_kb": resolved_default}


@app.post("/api/kb/upload")
async def upload_kb_pdf(request: Request, filename: str = "uploaded.pdf") -> dict[str, Any]:
    """Upload a PDF knowledge base to data/uploads/ and validate chunk extraction."""
    raw_name = Path(filename).name
    safe_name = re.sub(r"[^a-zA-Z0-9._-]", "_", raw_name) or "uploaded.pdf"
    if not safe_name.lower().endswith(".pdf"):
        safe_name += ".pdf"

    body = await request.body()
    if not body or body[:4] != b"%PDF":
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid PDF.")

    uploads_dir = DATA_DIR / "uploads"
    uploads_dir.mkdir(parents=True, exist_ok=True)
    dest = uploads_dir / safe_name
    dest.write_bytes(body)

    try:
        chunks = load_pdf_chunks(dest, max_chars=1000, overlap=80)
    except Exception as exc:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Failed to read PDF: {exc}") from exc

    if not chunks:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="No extractable text found in PDF.")

    return {"kb_pdf": str(dest), "name": safe_name, "chunks": len(chunks)}


async def _stream_pcm_chunks(
    websocket: WebSocket,
    pcm16: bytes,
    turn: TurnMetrics,
    chunk_bytes: int = VAD_FRAME_BYTES,
    pace_realtime: bool = False,
) -> None:
    """Stream PCM16 audio over WebSocket and record TTS/playback timing marks."""
    turn.mark("tts_start_ns")
    turn.tts_audio_duration_ms = frame_duration_ms(len(pcm16), SAMPLE_RATE)

    if not pcm16:
        turn.mark("tts_first_audio_ns")
        turn.mark("tts_end_ns")
        return

    chunk_duration_s = frame_duration_ms(chunk_bytes, SAMPLE_RATE) / 1000.0
    first_chunk = True
    for offset in range(0, len(pcm16), chunk_bytes):
        chunk = pcm16[offset : offset + chunk_bytes]
        if first_chunk:
            turn.mark("tts_first_audio_ns")
            first_chunk = False
        await websocket.send_bytes(chunk)
        if pace_realtime:
            await asyncio.sleep(chunk_duration_s * 0.5)

    turn.mark("tts_end_ns")


@app.websocket("/ws/audio")
async def audio_websocket(websocket: WebSocket) -> None:
    """Bidirectional PCM16 audio streaming + JSON control/telemetry channel."""
    await websocket.accept()

    registry: ProviderRegistry = getattr(websocket.app.state, "registry", None) or ProviderRegistry()
    cfg = AgentConfig()
    default_system_prompt = cfg.system_prompt
    raw_kb_pdf = os.getenv("VOICE_KB_PDF", "").strip()
    kb_pdf = str(Path(raw_kb_pdf).resolve()) if raw_kb_pdf and Path(raw_kb_pdf).exists() else ""
    rag_mode = os.getenv("VOICE_RAG_MODE", "hybrid").strip().lower()
    if rag_mode not in VALID_RAG_MODES:
        rag_mode = "hybrid"
    if not kb_pdf or not Path(kb_pdf).exists():
        rag_mode = "off"

    router_cache: dict[str, HybridMemoryRouter] = {}
    full_kb_text: str | None = None
    if kb_pdf and Path(kb_pdf).exists():
        full_chunks = load_pdf_chunks(kb_pdf, max_chars=1000, overlap=80)
        full_kb_text = "\n\n".join(f"[{c.title}]\n{c.text}" for c in full_chunks)

    async def _get_active_router() -> HybridMemoryRouter | None:
        if rag_mode in ("off", "full-kb") or not kb_pdf:
            return None
        if rag_mode not in router_cache:
            built = await _build_router_for_mode(kb_pdf, rag_mode, cfg, registry)
            if built is not None:
                router_cache[rag_mode] = built
        return router_cache.get(rag_mode)

    memory_router = await _get_active_router()
    cfg.system_prompt = _KB_SYSTEM_PROMPT if (kb_pdf and rag_mode != "off") else default_system_prompt
    history: list[dict[str, str]] = [{"role": "system", "content": cfg.system_prompt}]

    recording = False
    utterance_buffer = bytearray()
    turn_counter = 0
    current_turn: TurnMetrics | None = None
    last_frame_ns: int | None = None
    frame_count = 0
    last_partial_bytes = 0
    partial_stt_task: asyncio.Task[None] | None = None

    async def _run_partial_stt(turn_id: int, audio_snap: bytes) -> None:
        try:
            stt = registry.get_stt(cfg.stt_backend, cfg.stt_model, cfg.stt_device)
            partial_text = (await stt.transcribe(audio_snap, SAMPLE_RATE)).strip()
            if partial_text and recording and memory_router is not None and memory_router.enable_partial_prefetch:
                fired = memory_router.on_partial_transcript(turn_id, partial_text)
                await websocket.send_json(
                    {
                        "type": "partial_transcript",
                        "turn_id": turn_id,
                        "text": partial_text,
                        "prefetch_fired": fired,
                    }
                )
        except Exception:
            pass

    await websocket.send_json(
        {
            "type": "session_config",
            "sample_rate": SAMPLE_RATE,
            "frame_bytes": VAD_FRAME_BYTES,
            "mode": cfg.architecture,
            "kb_pdf": kb_pdf or None,
            "rag_mode": rag_mode,
            "config": {
                "architecture": cfg.architecture,
                "stt_backend": cfg.stt_backend,
                "stt_model": cfg.stt_model,
                "llm_backend": cfg.llm_backend,
                "llm_model": cfg.llm_model,
                "tts_backend": cfg.tts_backend,
                "tts_voice": cfg.tts_voice,
                "kb_pdf": kb_pdf or None,
                "rag_mode": rag_mode,
            },
        }
    )

    try:
        while True:
            message = await websocket.receive()

            if message["type"] == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                chunk = message["bytes"]
                arrival_ns = now_ns()
                dt_ms = (
                    round((arrival_ns - last_frame_ns) / 1_000_000.0, 2)
                    if last_frame_ns is not None
                    else None
                )
                last_frame_ns = arrival_ns
                frame_count += 1

                if recording:
                    utterance_buffer.extend(chunk)
                    # Only poll partial STT when using cloud embeddings (hybrid-gemini) or local STT
                    # so cloud STT APIs aren't rate-limited when local RAG already runs in <1 ms.
                    should_poll_partial = (
                        rag_mode == "hybrid-gemini" or cfg.stt_backend == "faster-whisper"
                    )
                    if (
                        memory_router is not None
                        and memory_router.enable_partial_prefetch
                        and should_poll_partial
                        and current_turn is not None
                        and cfg.architecture in ("cascaded-sequential", "cascaded-streaming")
                        and len(utterance_buffer) >= 28_800
                        and (len(utterance_buffer) - last_partial_bytes) >= 20_480
                        and (partial_stt_task is None or partial_stt_task.done())
                    ):
                        last_partial_bytes = len(utterance_buffer)
                        partial_stt_task = asyncio.create_task(
                            _run_partial_stt(current_turn.turn_id, bytes(utterance_buffer))
                        )

                if frame_count % 4 == 0:
                    _, dbfs = compute_rms_dbfs(chunk)
                    await websocket.send_json(
                        {
                            "type": "audio_telemetry",
                            "dbfs": round(dbfs, 1),
                            "chunk_ms": round(frame_duration_ms(len(chunk)), 1),
                            "inter_frame_ms": dt_ms,
                            "recording": recording,
                        }
                    )

            elif "text" in message and message["text"] is not None:
                payload = json.loads(message["text"])
                msg_type = payload.get("type")

                if msg_type == "ping":
                    await websocket.send_json(
                        {"type": "pong", "t_client": payload.get("t_client")}
                    )

                elif msg_type == "set_mode":
                    requested = payload.get("mode")
                    if requested in (
                        "echo",
                        "tone",
                        "cascaded-sequential",
                        "cascaded-streaming",
                    ):
                        cfg.architecture = requested
                        await websocket.send_json(
                            {"type": "mode_updated", "mode": cfg.architecture}
                        )

                elif msg_type == "configure":
                    for field_name in (
                        "architecture",
                        "stt_backend",
                        "stt_model",
                        "llm_backend",
                        "llm_model",
                        "tts_backend",
                        "tts_voice",
                    ):
                        if field_name in payload and payload[field_name]:
                            setattr(cfg, field_name, str(payload[field_name]))
                    if "kb_pdf" in payload:
                        requested_kb = str(payload["kb_pdf"] or "").strip()
                        if requested_kb != kb_pdf:
                            for old_r in router_cache.values():
                                await old_r.aclose()
                            router_cache.clear()
                            if requested_kb and Path(requested_kb).is_file() and requested_kb.lower().endswith(".pdf"):
                                kb_pdf = requested_kb
                                full_chunks = load_pdf_chunks(kb_pdf, max_chars=1000, overlap=80)
                                full_kb_text = "\n\n".join(f"[{c.title}]\n{c.text}" for c in full_chunks)
                                if rag_mode == "off" and payload.get("rag_mode") != "off":
                                    rag_mode = "hybrid"
                            else:
                                kb_pdf = ""
                                full_kb_text = None
                                rag_mode = "off"
                            memory_router = await _get_active_router()
                            cfg.system_prompt = (
                                _KB_SYSTEM_PROMPT if (kb_pdf and rag_mode != "off") else default_system_prompt
                            )
                            history = [{"role": "system", "content": cfg.system_prompt}]
                    if "rag_mode" in payload and payload["rag_mode"] in VALID_RAG_MODES:
                        requested_rag = str(payload["rag_mode"])
                        rag_mode = requested_rag if kb_pdf else "off"
                        memory_router = await _get_active_router()
                        cfg.system_prompt = (
                            _KB_SYSTEM_PROMPT if (kb_pdf and rag_mode != "off") else default_system_prompt
                        )
                        history[0] = {"role": "system", "content": cfg.system_prompt}
                    if memory_router is not None and memory_router.enable_slow_thinker:
                        try:
                            memory_router.slow_thinker.predictor = LLMTopicPredictor(
                                registry.get_llm(cfg.llm_backend, cfg.llm_model)
                            )
                        except Exception:
                            pass
                    await websocket.send_json(
                        {
                            "type": "config_updated",
                            "config": {
                                "architecture": cfg.architecture,
                                "stt_backend": cfg.stt_backend,
                                "stt_model": cfg.stt_model,
                                "llm_backend": cfg.llm_backend,
                                "llm_model": cfg.llm_model,
                                "tts_backend": cfg.tts_backend,
                                "tts_voice": cfg.tts_voice,
                                "kb_pdf": kb_pdf or None,
                                "rag_mode": rag_mode,
                            },
                        }
                    )

                elif msg_type == "warmup":
                    await websocket.send_json({"type": "warmup_started"})
                    t0 = now_ns()
                    try:
                        loaded = await registry.warmup(cfg)
                        elapsed_ms = round((now_ns() - t0) / 1_000_000.0, 1)
                        await websocket.send_json(
                            {
                                "type": "warmup_done",
                                "elapsed_ms": elapsed_ms,
                                "models": loaded,
                            }
                        )
                    except Exception as exc:
                        await websocket.send_json({"type": "error", "message": str(exc)})

                elif msg_type == "reset_history":
                    history = [{"role": "system", "content": cfg.system_prompt}]
                    await websocket.send_json({"type": "history_reset"})

                elif msg_type == "utterance_start":
                    turn_counter += 1
                    recording = True
                    utterance_buffer.clear()
                    last_partial_bytes = 0
                    if partial_stt_task is not None and not partial_stt_task.done():
                        partial_stt_task.cancel()
                    if memory_router is not None:
                        memory_router.start_turn(turn_counter)
                    current_turn = TurnMetrics(
                        turn_id=turn_counter,
                        architecture=cfg.architecture,
                        rag_mode=rag_mode,
                    )
                    current_turn.mark("speech_start_ns")
                    await websocket.send_json(
                        {"type": "turn_state", "state": "listening", "turn_id": turn_counter}
                    )

                elif msg_type == "utterance_end":
                    recording = False
                    if partial_stt_task is not None and not partial_stt_task.done():
                        partial_stt_task.cancel()
                    if current_turn is None:
                        continue
                    current_turn.mark("speech_end_ns")
                    current_turn.input_audio_ms = frame_duration_ms(len(utterance_buffer))

                    try:
                        if cfg.architecture in ("echo", "tone"):
                            current_turn.architecture = f"phase1-{cfg.architecture}"
                            current_turn.models = {"transport": "ws-pcm16"}
                            await websocket.send_json(
                                {
                                    "type": "turn_state",
                                    "state": "speaking",
                                    "turn_id": current_turn.turn_id,
                                }
                            )
                            if cfg.architecture == "echo":
                                out_pcm = bytes(utterance_buffer)
                                current_turn.response_text = (
                                    f"[Echoed {current_turn.input_audio_ms:.0f} ms PCM16]"
                                )
                            else:
                                out_pcm = generate_sine_pcm16(freq_hz=523.25, duration_ms=300)
                                current_turn.response_text = "[Generated 523 Hz test tone]"

                            await _stream_pcm_chunks(websocket, out_pcm, current_turn)
                        else:
                            await websocket.send_json(
                                {
                                    "type": "turn_state",
                                    "state": "thinking",
                                    "turn_id": current_turn.turn_id,
                                }
                            )
                            stt = registry.get_stt(cfg.stt_backend, cfg.stt_model, cfg.stt_device)
                            llm = registry.get_llm(cfg.llm_backend, cfg.llm_model)
                            tts = registry.get_tts(cfg.tts_backend, cfg.tts_voice, cfg.tts_speed)

                            speaking_sent = False

                            async def _send_audio(pcm_chunk: bytes) -> None:
                                nonlocal speaking_sent
                                if not speaking_sent:
                                    speaking_sent = True
                                    await websocket.send_json(
                                        {
                                            "type": "turn_state",
                                            "state": "speaking",
                                            "turn_id": current_turn.turn_id,
                                        }
                                    )
                                for offset in range(0, len(pcm_chunk), VAD_FRAME_BYTES):
                                    await websocket.send_bytes(
                                        pcm_chunk[offset : offset + VAD_FRAME_BYTES]
                                    )

                            async def _send_event(evt: dict[str, Any]) -> None:
                                await websocket.send_json(evt)

                            reply = await run_cascaded_turn(
                                audio_pcm16=bytes(utterance_buffer),
                                history=history,
                                stt=stt,
                                llm=llm,
                                tts=tts,
                                turn=current_turn,
                                streaming_overlap=(cfg.architecture == "cascaded-streaming"),
                                send_audio=_send_audio,
                                send_event=_send_event,
                                memory_router=memory_router,
                                full_kb_context=full_kb_text if rag_mode == "full-kb" else None,
                            )
                            if current_turn.transcript and reply:
                                history.append({"role": "user", "content": current_turn.transcript})
                                history.append({"role": "assistant", "content": reply})
                                if len(history) > 11:
                                    history = [history[0], *history[-10:]]

                        await websocket.send_json(
                            {"type": "audio_end", "turn_id": current_turn.turn_id}
                        )
                        summary = current_turn.summary()
                        _record_turn_log(summary)
                        await websocket.send_json(
                            {"type": "turn_metrics", "metrics": summary}
                        )
                    except Exception as exc:
                        await websocket.send_json(
                            {
                                "type": "error",
                                "turn_id": current_turn.turn_id,
                                "message": str(exc),
                            }
                        )
                    finally:
                        await websocket.send_json(
                            {
                                "type": "turn_state",
                                "state": "idle",
                                "turn_id": current_turn.turn_id,
                            }
                        )
                        current_turn = None

    except WebSocketDisconnect:
        pass
    finally:
        if partial_stt_task is not None and not partial_stt_task.done():
            partial_stt_task.cancel()
        for r in router_cache.values():
            await r.aclose()


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the uvicorn server for local voice agent experiments."""
    uvicorn.run("voice_agent_lab.server:app", host=host, port=port, reload=False)
