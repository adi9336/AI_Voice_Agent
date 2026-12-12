# AI Voice Agent Lab

A low-latency **real-time voice agent workbench** combining **Hands-Free AudioWorklet VAD → STT → Speculative Hybrid RAG → Sentence-Chunked LLM → Streaming TTS** across local GPU and cloud providers.

## Why It’s Fast

- **Sentence-Level Streaming Overlap:** Sends each completed sentence/clause from the LLM directly to TTS concurrently, cutting silence before the first spoken word.
- **Hybrid Speculative RAG (`< 1 ms` Retrieval):** Eliminates the ~400–790 ms cloud vector search bottleneck using:
  - **Partial-STT Pre-Fetching:** Starts retrieval mid-utterance once speech hits `3+` words.
  - **Inter-Turn `SlowThinker` + `SemanticCache`:** Predicts follow-up topics in the background and serves cached excerpts locally.
  - **Dual-Path Keyword Fusion:** Merges instant exact matches (`EMI`, `MCLR`, `UCB`) with vector results.
- **Swappable Stack + Live PDFs:** Switch providers, upload PDFs, and compare RAG modes (`hybrid`, `hybrid-gemini`, `baseline-gemini`, `full-kb`, `off`) live in the browser console.

### Real Voice Benchmark Highlights (`89` Live Turns)

| Pipeline (`Groq Whisper Turbo + GPT-OSS-20B + ElevenLabs Flash v2.5`) | `baseline-gemini` (21 turns) | `hybrid` (12 turns) | Gain |
| :--- | :---: | :---: | :--- |
| **Median RAG Lookup (`rag_ms`)** | `441.1 ms` | **`0.7 ms`** | **~630× faster** |
| **Median End-to-End Wait (`e2e_voice_latency_ms`)** | `1,511.5 ms` | **`1,032.9 ms`** (`963.2 ms` clean STT) | **31.7% – 36.3% faster** |
| **Fastest Recorded Turn** | `1,172.5 ms` | **`603.2 ms`** | **Sub-second reply** |

> Full plain-language breakdown & complete parameter reference: **[VOICE_AGENT_REPORT.md](VOICE_AGENT_REPORT.md)**

---

## Supported Stack

- **STT:** `faster-whisper` (local CUDA/CPU), `groq`, `deepgram`, `openai`
- **LLM:** `local-transformers` (`Qwen/Qwen2.5-1.5B-Instruct`), `groq`, `gemini` (`gemini-2.5-flash`), `ollama`, `openai`
- **TTS:** `kokoro-onnx` (local), `elevenlabs` (`eleven_flash_v2_5`), `groq` (`orpheus-v1-english`), `openai`, `tone`
- **Bundled PDFs ([`data/`](data/)):** `rbi_emi_faq.pdf`, `rbi_credit_card_faq.pdf`, `rbi_ombudsman_faq.pdf`

---

## Setup & Run

**Prerequisites:** Python `>= 3.12`, [`uv`](https://docs.astral.sh/uv/), and optionally an NVIDIA CUDA GPU.

```powershell
# 1. Install dependencies
uv sync

# 2. Configure API keys (for any cloud providers you use)
cp .env.example .env

# 3. Start the web console (optional: preload a PDF)
$env:VOICE_KB_PDF="data/rbi_emi_faq.pdf"
uv run voice-agent-lab
```

Open **`http://127.0.0.1:8000`**, pick your providers & RAG mode, click **Connect & Start Mic** → **Warmup Models**, and speak naturally (**Hands-Free VAD**) or hold **Space**.

### CLI & Tests

```powershell
# Interactive terminal RAG tester (supports 'partial query | full query')
uv run python scripts/manual_test_cli.py --pdf data/rbi_emi_faq.pdf

# Run test suite (17 tests)
uv run pytest -v
```
