# AI Voice Agent Lab

An end-to-end **real-time voice agent workbench** for building, testing, and benchmarking low-latency **STT → Speculative Hybrid RAG → Streaming LLM → Sentence-Chunked TTS** pipelines across local GPU models and cloud APIs.

---

## Highlights

- **Hands-Free Browser Voice Console:** Bidirectional 16 kHz PCM16 WebSocket audio streaming with client-side AudioWorklet DSP, Auto-VAD (hands-free turn detection), Push-to-Talk fallback (`Space`), live transcripts, and per-stage latency telemetry (`stt_ms`, `rag_ms`, `llm_ttft_ms`, `llm_ttfs_ms`, `tts_ttfb_ms`, `tts_rtf`, `e2e_voice_latency_ms`).
- **Sentence-Level Streaming Overlap (`cascaded-streaming`):** Pipes completed sentences and long clauses from the LLM directly into TTS concurrently via an async queue so the user hears the first spoken words before the full reply finishes generating.
- **Hybrid Speculative RAG (`rag.py`):** Cuts document retrieval overhead from **~441 ms** down to **< 1 ms** by combining:
  - **VOICEAGENTRAG-style Dual-Agent Memory:** Background `SlowThinker` predicts up to 5 likely follow-up topics between turns and warms an in-memory, document-indexed `SemanticCache` (LRU + TTL + near-duplicate collapsing + priority retrieval on cache misses).
  - **Sarvam-style Partial-STT Pre-Fetching:** Triggers asynchronous retrieval mid-utterance once streaming speech reaches `3+` words with content terms.
  - **Dual-Path Keyword Fusion:** Merges `< 1 ms` exact keyword/acronym matches (e.g., `EMI`, `MCLR`, `UCB`) with vector results.
- **Live PDF Knowledge Base Switching:** Select bundled RBI FAQ PDFs from `data/` or upload custom PDFs directly from the web UI and compare `hybrid`, `hybrid-gemini`, `baseline-gemini`, `full-kb`, and `off` modes side-by-side.
- **Fully Swappable Local & Cloud Backends:** Mix and match local CUDA GPU models (`faster-whisper`, `Qwen2.5-1.5B-Instruct`, `kokoro-onnx`) with cloud providers (`Groq`, `Gemini`, `Deepgram`, `ElevenLabs`, `OpenAI`, `Ollama`).

---

## Architecture Overview

```mermaid
flowchart LR
    Mic["Browser Mic (AudioWorklet 16 kHz PCM16 + Auto-VAD)"] -->|"WebSocket Binary Frames"| STT["STT Provider<br/>(Faster-Whisper / Groq / Deepgram / OpenAI)"]
    STT -->|"Final Transcript"| RAG["Hybrid Memory Router<br/>(Prefetch -> SemanticCache -> VectorStore + Keyword Fusion)"]
    RAG -->|"Top-K Verified Excerpts"| LLM["Streaming LLM<br/>(Groq / Gemini / Local GPU / Ollama / OpenAI)"]
    LLM -->|"Sentence & Clause Chunks"| TTS["Streaming TTS<br/>(ElevenLabs / Kokoro-ONNX / Groq Orpheus / OpenAI)"]
    TTS -->|"16 kHz PCM16 Stream"| Speaker["Browser AudioWorklet Ring Buffer"]
    Mic -. "Partial Audio (3+ words)" .-> RAG
    LLM -. "Inter-Turn SlowThinker Predictions" .-> RAG
```

---

## Benchmark Summary (Real Voice Sessions)

Measured across **89 live voice turns** in 11 recorded sessions (see the full non-technical & parameter breakdown in [VOICE_AGENT_REPORT.md](VOICE_AGENT_REPORT.md)):

| Metric (Same Stack: Groq Whisper Turbo + GPT-OSS-20B + ElevenLabs Flash v2.5) | `baseline-gemini` (21 turns) | `hybrid` (12 turns) | Improvement |
| :--- | :---: | :---: | :--- |
| **Median RAG Retrieval (`rag_ms`)** | `441.1 ms` | **`0.7 ms`** | **~630× faster lookup** |
| **Median End-to-End Wait (`e2e_voice_latency_ms`)** | `1,511.5 ms` | **`1,032.9 ms`** (`963.2 ms` clean STT*) | **31.7% – 36.3% faster** |
| **Fastest Recorded Voice Turn** | `1,172.5 ms` | **`603.2 ms`** | Sub-second response |

*\*4 of the 12 `hybrid` turns experienced ~3.3 s cloud STT API spikes prior to adding the `should_poll_partial` guard in `server.py` (which now skips partial-STT polling for cloud STT when local `hybrid` RAG is active).*

---

## Supported Providers & Models

| Stage | Backend Key | Default Model / Voice | Runs Where | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **STT** | `faster-whisper` | `base.en` | Local (CUDA / CPU) | Greedy decoding (`beam_size=1`) for low latency |
| **STT** | `groq` | `whisper-large-v3-turbo` | Cloud | Fast Whisper API (~215 ms median normal) |
| **STT** | `deepgram` | `nova-2` | Cloud | Configured for `en-IN` with `smart_format` |
| **STT** | `openai` | `gpt-4o-mini-transcribe` | Cloud | OpenAI `/audio/transcriptions` |
| **LLM** | `local-transformers` | `Qwen/Qwen2.5-1.5B-Instruct` | Local (CUDA / CPU) | Streaming via `TextIteratorStreamer` |
| **LLM** | `groq` | `openai/gpt-oss-20b` | Cloud | High-speed streaming (`max_tokens=600`) |
| **LLM** | `gemini` | `gemini-2.5-flash` | Cloud | `thinking_budget=0` for minimal TTFT |
| **LLM** | `ollama` | `llama3.2:3b` | Local | OpenAI-compatible `localhost:11434/v1` |
| **LLM** | `openai` | `gpt-4o-mini` | Cloud | Streaming OpenAI chat completions |
| **TTS** | `kokoro-onnx` | `af_heart` | Local (ONNX) | Auto-downloads Kokoro-82M weights to `models/kokoro/` |
| **TTS** | `elevenlabs` | `george` (`eleven_flash_v2_5`) | Cloud | Native `pcm_16000` streaming (~213 ms median TTFB) |
| **TTS** | `groq` | `troy` (`orpheus-v1-english`) | Cloud | Expressive WAV segments resampled to 16 kHz |
| **TTS** | `openai` | `coral` (`gpt-4o-mini-tts`) | Cloud | 24 kHz PCM streaming resampled to 16 kHz |
| **TTS** | `tone` | `523hz` | Local (Synthetic) | Zero-model sine wave for transport tests |

---

## RAG Modes & Knowledge Bases

| RAG Mode | Embedding Backend | Cache + SlowThinker + Partial-STT + Keyword Fusion | Purpose |
| :--- | :--- | :---: | :--- |
| `hybrid` *(default)* | Local `HashNGramEmbedder` (`512d`) | Enabled | `< 1 ms` local retrieval with zero embedding API cost |
| `hybrid-gemini` | `gemini-embedding-001` (`256d`) | Enabled | Semantic cloud embeddings + speculative acceleration |
| `baseline-gemini` | `gemini-embedding-001` (`256d`) | Disabled | Traditional RAG baseline for latency comparison |
| `full-kb` | None | Disabled | Injects full PDF text directly into the prompt |
| `off` | None | Disabled | Plain conversational voice assistant |

Bundled sample knowledge bases in [`data/`](data/):
- [`data/rbi_emi_faq.pdf`](data/rbi_emi_faq.pdf) — RBI Floating Rate EMI Reset FAQ (3 pages)
- [`data/rbi_credit_card_faq.pdf`](data/rbi_credit_card_faq.pdf) — RBI Credit Card & Debit Card FAQ (7 pages)
- [`data/rbi_ombudsman_faq.pdf`](data/rbi_ombudsman_faq.pdf) — RBI Integrated Ombudsman Scheme FAQ (10 pages)

---

## Quickstart

### Prerequisites
- **Python `>= 3.12`** (managed via [`uv`](https://docs.astral.sh/uv/))
- Optional: **NVIDIA GPU with CUDA** (configured with PyTorch `cu128` index in [`pyproject.toml`](pyproject.toml))

### 1. Install Dependencies
```powershell
uv sync
```

### 2. Configure Environment & API Keys
```powershell
cp .env.example .env
```
Edit `.env` to add the API keys for any cloud providers you plan to use (`GROQ_API_KEY`, `GEMINI_API_KEY`, `ELEVENLABS_API_KEY`, `DEEPGRAM_API_KEY`, `OPENAI_API_KEY`). Local-only mode works with `faster-whisper` + `local-transformers` + `kokoro-onnx`.

### 3. Launch the Voice Console
```powershell
# Optional: preload a default PDF knowledge base on startup
$env:VOICE_KB_PDF="data/rbi_emi_faq.pdf"

uv run voice-agent-lab
```
Open **`http://127.0.0.1:8000`** in your browser:
1. Select your **Pipeline Architecture**, **STT / LLM / TTS** backends, **RAG Technique**, and **Knowledge Base PDF**.
2. Click **Connect & Start Mic** → **Warmup Models** (pre-loads weights onto GPU/RAM before timed turns).
3. Speak naturally with **Hands-Free VAD: ON** or hold **Space** for Push-to-Talk.

---

## CLI Benchmarks & Automated Tests

```powershell
# Interactive terminal RAG tester (logs JSONL to logs/manual_rag_test.jsonl)
# Supports 'partial query | full query' syntax to test partial-STT pre-fetching
uv run python scripts/manual_test_cli.py --pdf data/rbi_emi_faq.pdf

# Scripted multi-turn live benchmark (requires GEMINI_API_KEY and GROQ_API_KEY)
uv run python scripts/test_rbi_emi_live.py

# Run full unit & integration test suite (17 tests)
uv run pytest -v
```

---

## Project Structure

```text
AI_Voice_Agent/
├── data/                              # Bundled RBI FAQ PDFs (uploads go to data/uploads/)
├── scripts/
│   ├── manual_test_cli.py             # Interactive CLI RAG & latency tester
│   └── test_rbi_emi_live.py           # Live multi-turn RBI EMI benchmark script
├── src/voice_agent_lab/
│   ├── audio.py                       # 16 kHz PCM16 DSP, RMS/dBFS, sinc resampling, WAV encoding
│   ├── config.py                      # AgentConfig & .env defaults
│   ├── interfaces.py                  # STTProvider, LLMProvider, TTSProvider protocols
│   ├── metrics.py                     # Nanosecond TurnMetrics profiler & summary computation
│   ├── pipeline.py                    # Sequential vs. sentence-chunked streaming pipeline
│   ├── rag.py                         # HybridMemoryRouter, SemanticCache, SlowThinker, Embedders
│   ├── registry.py                    # ProviderRegistry caching & model warmup
│   ├── server.py                      # FastAPI + /ws/audio WebSocket server & JSONL logger
│   ├── providers/
│   │   ├── stt.py                     # FasterWhisper, Groq, Deepgram, OpenAI STT
│   │   ├── llm.py                     # LocalTransformers, Groq, Gemini, Ollama, OpenAI LLM
│   │   └── tts.py                     # KokoroONNX, ElevenLabs, Groq Orpheus, OpenAI, Tone TTS
│   └── static/
│       ├── index.html                 # Web telemetry console & Auto-VAD controller
│       └── audio-processor.js         # AudioWorklet capture & 10s ring-buffer player
├── tests/                             # Phase 1–4 pytest suite (DSP, pipeline, RAG, PDF/WS)
├── VOICE_AGENT_REPORT.md              # Full plain-language report & complete parameter reference
├── .env.example                       # Environment template
└── pyproject.toml                     # Dependencies & voice-agent-lab entry point
```

---

## References & Research Foundations

- **VOICEAGENTRAG** ([`Rag_Prefetching.pdf`](Rag_Prefetching.pdf)) — Dual-agent SlowThinker/FastTalker architecture with document-indexed semantic caching.
- **Building Conversational Voice Agents for Bharat** ([`voice_agents_bharat_lecture.pdf`](voice_agents_bharat_lecture.pdf)) — Cascaded streaming patterns, intra-turn partial-STT pre-fetching, and dual-path keyword fusion.
