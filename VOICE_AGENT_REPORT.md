# AI Voice Agent Lab — Performance & Parameter Report

**Report Date:** December 12, 2026  
**Project Workspace:** [AI_Voice_Agent](file:///c:/Users/Adi/Projects/AI_Voice_Agent)  
**Test Data Reviewed:** 89 real voice turns across 11 live sessions ([voice_turns.jsonl](file:///c:/Users/Adi/Projects/AI_Voice_Agent/logs/voice_turns.jsonl)), 1 interactive CLI run ([manual_rag_test.jsonl](file:///c:/Users/Adi/Projects/AI_Voice_Agent/logs/manual_rag_test.jsonl)), and 17/17 passing automated tests ([tests/](file:///c:/Users/Adi/Projects/AI_Voice_Agent/tests))

---

## 1. Executive Summary (In Plain English)

**What this system does:**  
AI Voice Agent Lab is a hands-free voice assistant that listens through your microphone, searches official PDF documents (such as Reserve Bank of India banking FAQs) for verified facts, writes a short conversational answer, and speaks it back to you aloud in real time.

> [!TIP]
> **The Big Breakthrough:** Switching from **Standard Cloud RAG** (`baseline-gemini`) to **Hybrid Smart Memory** (`hybrid`) on the exact same voice pipeline cut document lookup time from **441.1 ms down to 0.7 ms** (about **630× faster**) and reduced typical total wait time from **1,511.5 ms (~1.5 s) down to 1,032.9 ms (~1.0 s)** — and **963.2 ms** when cloud speech-to-text API spikes did not occur (fastest turn: **603.2 ms**).

### At-a-Glance Scorecard

| What Was Measured | Result Observed | Plain-English Meaning |
| :--- | :--- | :--- |
| **Fastest Real Voice Response** | **603.2 ms** (0.6 seconds) | Almost instant reply after the user stopped speaking |
| **Typical Hybrid Wait Time (Median)** | **1,032.9 ms** (**963.2 ms** clean STT) | About 1 second from finishing speaking to hearing the reply |
| **Typical Standard RAG Wait Time** | **1,511.5 ms** (~1.5 seconds) | Noticeably slower because every turn waited on cloud search |
| **Document Lookup Speedup** | **441.1 ms → 0.7 ms** | Local smart memory + pre-fetching removed the search bottleneck |
| **Voice Generation Speed (RTF)** | **0.086 – 0.157** | Audio is created **6× to 11× faster** than normal speaking speed |
| **Automated Verification Suite** | **17 / 17 Passed** (`4.83 s`) | Audio math, streaming overlap, caching, PDF loading, and WebSocket all pass |
| **Multilingual & Safety Check** | **Verified in Live Logs** | Answered a Hindi query in Hindi and refused out-of-scope bank/repo-rate questions |

---

## 2. How the Voice Agent Works (Without the Jargon)

Think of the voice agent like a fast relay race with **four runners**. As soon as you stop talking, the baton passes from step to step — and in **Streaming Mode**, the voice generator starts speaking the *first sentence* while the AI brain is still finishing the *second sentence*!

```mermaid
flowchart LR
    A["1. Microphone & Auto-VAD<br/>(Detects speech start & pause)"] --> B["2. Ears (STT)<br/>(Turns voice into text)"]
    B --> C["3. Smart Memory (RAG)<br/>(Finds facts in PDFs)"]
    C --> D["4. Brain (LLM)<br/>(Writes 1-3 spoken sentences)"]
    D --> E["5. Voice (TTS)<br/>(Streams spoken audio back)"]
    A -. "While user is still speaking (3+ words)" .-> C
    D -. "Background prediction after reply" .-> C
```

### Why It Feels Fast (Two Speed Tricks Built In)

1. **Sentence-by-Sentence Overlap (`cascaded-streaming`):** Instead of waiting for the AI to write its entire answer before generating audio, the pipeline sends the first complete sentence to the voice generator immediately. That cuts the silent wait time before the user hears the first word.
2. **Smart Speculative Memory (`HybridMemoryRouter`):** Traditional document search waits until the user finishes talking, turns the question into math vectors in the cloud, and queries a database (~440–790 ms). Hybrid mode avoids that wait in three ways:
   - **Pre-Fetch While Listening:** Once partial speech reaches 3+ meaningful words, it starts searching before the user finishes their sentence.
   - **Background Follow-Up Prediction (`SlowThinker`):** After answering a question, a background helper predicts up to 5 likely follow-up topics and warms them into fast local memory (`SemanticCache`) while the user is listening.
   - **Exact Keyword Boost:** Acronyms and specific terms (like `EMI`, `MCLR`, `UCB`, `CMS`) get an instant `< 1 ms` keyword match merged with semantic results.

---

## 3. What the Real Tests Showed (89 Live Voice Turns)

Across 11 live test sessions on December 12, 2026 (09:13 to 10:31 IST), **89 real voice turns** were logged:
- **79 turns** completed end-to-end with spoken audio replies.
- **4 turns** (using `deepgram/nova-2`) received empty transcripts (silence or unrecognized short audio).
- **6 turns** (in early `groq/openai/gpt-oss-20b` sessions) produced a transcript but an empty text reply (`llm_ttft_ms` was null, likely because reasoning tokens exhausted the earlier token limit before emitting visible text).

### 3.1 Head-to-Head RAG Comparison (Same Voice Stack)

Both modes below were tested with the exact same Ears, Brain, and Voice (`groq-stt/whisper-large-v3-turbo` + `groq/openai/gpt-oss-20b` + `elevenlabs/eleven_flash_v2_5:george`):

| Metric | Standard Cloud RAG (`baseline-gemini`, 21 turns) | Hybrid Smart Memory (`hybrid`, 12 turns) | What Changed? |
| :--- | :--- | :--- | :--- |
| **Where Facts Came From** | 21/21 Vector Store (`100%`) | 4 Pre-fetch (`33%`), 3 Cache (`25%`), 5 Vector Store (`42%`) | Over half of turns reused pre-fetched or cached memory |
| **Document Lookup Time (Median)** | **441.1 ms** (Avg: 563.6 ms) | **0.7 ms** (Avg: 0.7 ms) | **~630× faster** lookup |
| **Document Lookup Range** | 403.3 – 790.8 ms | 0.5 – 0.8 ms | Completely eliminated ~0.5 s lookup wait |
| **Total Wait Time — All Turns (Median)** | **1,511.5 ms** (Avg: 1,648.1 ms) | **1,032.9 ms** (Avg: 2,031.1 ms*) | **31.7% faster median response** |
| **Total Wait Time — Without STT Spikes** | **1,511.5 ms** (21/21 normal STT) | **963.2 ms** (Avg: 980.2 ms, 8 turns) | **36.3% faster** (under 1 second!) |
| **Fastest / Slowest Wait Time** | 1,172.5 ms / 2,450.0 ms | **603.2 ms** / 4,341.3 ms* | Fastest turn hit **0.6 seconds** |

*\*Note on the 4 slowest `hybrid` turns:* In 4 of the 12 `hybrid` turns, Groq's cloud speech-to-text API spiked cleanly to **3,270 – 3,310 ms** (compared to its normal **187 – 220 ms**), pushing the `hybrid` average up even though RAG (`0.7 ms`), LLM, and TTS stayed fast. In the updated [server.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/server.py#L332-L334), background partial-STT polling is now disabled when using cloud STT with local `hybrid` RAG so cloud STT APIs are not rate-limited.

### 3.2 Provider Performance Breakdown (Real Measured Speeds)

#### Ears — Speech-to-Text (STT)

| Provider & Model | Turns Tested | Normal Speed (Median) | Full Range (Min – Max) | Plain-English Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **`groq/whisper-large-v3-turbo`** | 79 turns | **216.4 ms** (**214.2 ms** without spikes) | 183.3 – 3,310.4 ms | **Winner:** Very fast (~0.21 s), handled English and Hindi speech well, occasional ~3.3 s API spike (7 turns) |
| **`deepgram/nova-2`** | 10 turns | **1,405.6 ms** (Avg: 1,500.4 ms) | 407.0 – 3,852.8 ms | Much slower in this batch-REST setup and returned 4 empty transcripts on short/quiet turns |

#### Brain — Language Model (LLM)

| Provider & Model | Turns Tested | Time to First Word (Median) | Time to First Sentence (Median) | Reported Chunk Rate (Median / Max) | Plain-English Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`groq/openai/gpt-oss-20b`** | 69 completed | **556.2 ms** | **571.0 ms** | 36.1 / 162.8 chunks/s | **Best All-Round:** Fast first sentence, great instruction following on Indian banking FAQs |
| **`gemini/gemini-2.5-flash`** | 7 completed | **730.1 ms** | **844.0 ms** | 3.5 / 4.4 chunks/s* | Good accuracy; slightly higher startup time (`thinking_budget=0` enabled) |
| **`Qwen2.5-1.5B-Instruct` (Local GPU)** | 2 warm (CUDA) + 1 cold | **405.2 ms** warm (**9,926.2 ms** cold) | **1,237.9 ms** warm | 24.8 / 25.1 chunks/s | **Fastest first token when warm** and free/private, but first unloaded turn takes ~10 s to load weights onto GPU |

*\*Why Gemini's `tok/s` looks low (3.5):* Telemetry counts streamed response chunks rather than subword tokens ([pipeline.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/pipeline.py#L184)). Gemini sends larger multi-word phrases per chunk, so total LLM time was actually fast (`~844 ms` median) even though chunk count per second appears small.

#### Voice — Text-to-Speech (TTS)

| Provider & Voice | Turns Tested | Time to First Audio (Median) | Real-Time Factor (Median RTF) | Plain-English Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **`elevenlabs/eleven_flash_v2_5` (`george`)** | 49 turns | **212.6 ms** (Min: 170.9 ms) | **0.086** (~11.6× real-time) | **Winner:** Most consistent, crisp streaming audio in ~0.21 s |
| **`kokoro-onnx` (`af_heart`, Local)** | 22 turns | **253.8 ms** (Min: 163.2 ms) | **0.157** (~6.4× real-time) | **Best Free/Local Option:** Very fast when warm, occasional 1.2–1.7 s delay on long first sentences |
| **`groq/orpheus-v1-english` (`troy`)** | 8 turns | **647.9 ms** (Max: 1,923.1 ms) | **0.204** (~4.9× real-time) | Expressive voice, but slowest startup because it downloads full WAV clips per segment |

### 3.3 Timeline of All 11 Live Voice Sessions (Dec 12, 2026)

| Session | Time (IST) | Stack (STT / LLM / TTS) | RAG Setting | Turns (Done / Total) | Median RAG | Median Wait (E2E) | Key Observation |
| :---: | :---: | :--- | :--- | :---: | :---: | :---: | :--- |
| **1** | 09:13–09:16 | Groq / GPT-OSS-20B / Kokoro | Legacy (Gemini cache) | 7 / 12 | 748.0 ms | 1,668.2 ms | Cache hit 11/12 turns, but Gemini embedding call still took ~750 ms; 5 empty LLM replies |
| **2** | 09:33–09:36 | Groq / GPT-OSS-20B / Orpheus | Legacy (Prefetch) | 8 / 8 | 0.2 ms | 1,621.7 ms | Pre-fetch dropped RAG to 0.2 ms; Orpheus TTS added ~648 ms TTFB |
| **3** | 09:38–09:43 | Groq / GPT-OSS-20B / Kokoro | Legacy (Local/Prefetch) | 14 / 14 | 0.3 ms | 1,163.3 ms | Best local-TTS session (`653.5 ms` min E2E); 2 turns hit 3.26 s Groq STT spike |
| **4** | 09:46 | Groq / GPT-OSS-20B / Kokoro | Legacy | 1 / 1 | 0.9 ms | 706.2 ms | Quick 1-turn check (`0.7 s` E2E) |
| **5** | 10:05–10:07 | Deepgram (+1 Groq) / Gemini 2.5 / ElevenLabs | Legacy | 7 / 11 | 0.2 ms | 2,574.1 ms | Deepgram STT averaged 1.5 s with 4 blank transcripts; 1 Groq turn took `939.6 ms` |
| **6** | 10:08 | Groq / GPT-OSS-20B / ElevenLabs | Legacy | 0 / 1 | 0.2 ms | — | 1 turn with empty LLM output |
| **7** | 10:08–10:09 | Groq / Local Qwen 1.5B / ElevenLabs | Legacy | 3 / 3 | 0.3 ms | 2,148.2 ms | Turn 1 loaded model (10.7 s E2E); Turn 2 warm on CUDA hit `1,188.8 ms` |
| **8** | 10:09–10:11 | Groq / GPT-OSS-20B / ElevenLabs | Legacy (Prefetch) | 6 / 6 | 0.2 ms | 1,101.4 ms | 6/6 `prefetch` hits; consistent 816–1,253 ms E2E on RBI EMI questions |
| **9** | 10:17–10:18 | Groq / GPT-OSS-20B / ElevenLabs | `baseline-gemini` | 10 / 10 | 584.8 ms | 1,475.2 ms | Baseline test on RBI EMI FAQ; 100% vector-store lookups |
| **10** | 10:25–10:27 | Groq / GPT-OSS-20B / ElevenLabs | `baseline-gemini` | 11 / 11 | 428.1 ms | 1,631.3 ms | Baseline test on RBI Ombudsman FAQ (10-page PDF); 100% vector-store lookups |
| **11** | 10:28–10:31 | Groq / GPT-OSS-20B / ElevenLabs | `hybrid` | 12 / 12 | **0.7 ms** | **1,032.9 ms** | Same Ombudsman FAQ in Hybrid mode; **603.2 ms** min; handled Hindi + out-of-KB refusal |

> [!NOTE]
> **Manual CLI Benchmark ([manual_rag_test.jsonl](file:///c:/Users/Adi/Projects/AI_Voice_Agent/logs/manual_rag_test.jsonl)):** 1 recorded turn on `data/rbi_emi_faq.pdf` with `manual-cli-stt`, `groq/openai/gpt-oss-20b`, and `kokoro-onnx/af_heart` achieved `rag_ms = 555.38 ms` (`vector_store`, 4 chunks), `llm_ttft_ms = 986.79 ms`, `tts_ttfb_ms = 467.33 ms`, and `e2e_voice_latency_ms = 2,019.26 ms` (8 cache entries populated).

---

## 4. Complete Parameter Reference (All System Settings)

Every configuration value, threshold, model option, and telemetry field in the codebase is listed below in plain language.

### 4.1 System, Hardware & Environment Parameters

| Parameter / Setting | Current / Observed Value | Options / Notes | What It Does (Plain English) |
| :--- | :--- | :--- | :--- |
| **Operating System** | `Windows 11` (`10.0.26300`) | Windows / Linux / macOS | Host computer running the voice server |
| **CPU & Python** | `24` logical cores, Python `3.12.16` | Requires Python `>= 3.12` | Runs audio processing, web server, and local models |
| **GPU Hardware** | `NVIDIA RTX 2000 Ada Generation` (`16.0 GB` VRAM) | CUDA `True` (`cu128` PyTorch wheel) | Accelerates local Whisper STT and local Qwen LLM |
| **Server Host & Port** | `127.0.0.1:8000` | `run_server(host, port)` | Local web address for the browser voice console |
| **Turn Log File (`VOICE_TURN_LOG`)** | `logs/voice_turns.jsonl` | Any JSONL file path | Saves one line of timing + transcript data per completed turn |
| **Windows Triton Flag (`USE_HUB_KERNELS`)** | `NO` (in `.env` & `llm.py`) | `NO` / unset | Prevents missing-`triton` errors on Windows when loading HuggingFace models |
| **API Keys Status (`.env`)** | Groq, Gemini, ElevenLabs, Deepgram: **Set**; OpenAI: **Empty** | Loaded via `python-dotenv` | Controls which cloud AI services can be used |
| **Runtime `.env` Defaults** | `VOICE_STT_MODEL=base.en`, `VOICE_STT_DEVICE=auto`, `VOICE_LLM_MODEL=Qwen/Qwen2.5-1.5B-Instruct`, `VOICE_TTS_VOICE=af_heart` | `VOICE_KB_PDF`, `VOICE_RAG_MODE` (unset in `.env`; defaults to no KB until selected in UI, or `hybrid` in `.env.example`) | Default startup settings before changing dropdowns in the web UI |

### 4.2 Microphone, Audio & Hands-Free Detection (Auto-VAD) Parameters

Defined in [audio.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/audio.py), [audio-processor.js](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/static/audio-processor.js), and [index.html](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/static/index.html).

| Parameter / Setting | Current / Default Value | Options / Details | What It Does (Plain English) |
| :--- | :--- | :--- | :--- |
| **Audio Sample Rate (`SAMPLE_RATE`)** | `16,000 Hz` (16 kHz) | Fixed wire format | Standard voice quality used across mic, STT, and playback |
| **Audio Format & Channels** | Mono (`1` channel), `PCM16` (`2` bytes/sample, little-endian `<i2`) | Fixed wire format | Raw uncompressed voice audio sent over WebSocket |
| **Audio Frame Size (`VAD_FRAME_SAMPLES`)** | `512` samples (`1,024` bytes = `32 ms`) | Matches Silero VAD window | Splits mic audio into tiny 32 ms slices for instant voice detection |
| **Browser Mic Cleanup** | `echoCancellation: true`, `noiseSuppression: true`, `autoGainControl: true`, `channelCount: 1` | Browser WebRTC flags | Stops speaker echo and background fan noise from triggering false turns |
| **Playback Ring Buffer (`capacity`)** | `10 seconds` (`160,000` samples at `16 kHz`) | Overwrites oldest if full | Smoothly buffers incoming AI speech so playback does not stutter |
| **Downsampling Filter** | `31`-tap Hann-windowed sinc low-pass (`cutoff = 0.45 * dst / src`) | Used when `dst_rate < src_rate` | Prevents high-pitch audio distortion when converting 24 kHz TTS to 16 kHz |
| **Silence Floor (`compute_rms_dbfs`)** | `-96.0 dBFS` (when `RMS < 1e-5`) | `-96.0` to `0.0` dBFS | Measures how loud the microphone input is |
| **Test Tone (`generate_sine_pcm16`)** | `523.25 Hz` (server `tone` mode) / `440.0 Hz` (helper default), `300 ms` (`250 ms` helper default), `0.2` amplitude, `10 ms` fade | Pure sine wave | Used to test speaker playback without running AI models |
| **Hands-Free Auto-VAD: Start Threshold** | `RMS >= 0.022` for `4` consecutive frames (`~128 ms`) | Toggleable (`Hands-Free VAD: ON`) | Automatically starts listening as soon as it hears real speech |
| **Hands-Free Auto-VAD: End Silence** | `RMS < 0.015` for `22` consecutive frames (`~704 ms`) | Requires turn `>= 500 ms` | Waits ~0.7 s of quiet before deciding you finished speaking |
| **Post-Reply VAD Cooldown** | `750 ms` after agent returns to `idle` | Fixed in UI | Brief pause so the mic does not re-trigger on trailing speaker audio |
| **WebSocket Ping & Meter Rate** | Ping every `1,500 ms`; Mic meter every `4` frames (`~128 ms`) | Real-time UI telemetry | Keeps WebSocket round-trip latency and dBFS meter live on screen |

### 4.3 Conversation Pipeline & Prompt Parameters

Defined in [config.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/config.py), [pipeline.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/pipeline.py), and [server.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/server.py).

| Parameter / Setting | Current / Default Value | Options / Details | What It Does (Plain English) |
| :--- | :--- | :--- | :--- |
| **Pipeline Mode (`architecture`)** | `cascaded-streaming` | `cascaded-streaming`, `cascaded-sequential`, `echo`, `tone` | Controls whether LLM and TTS overlap sentence-by-sentence or run one after another |
| **Sentence Splitter (`_SENTENCE_SPLIT_RE`)** | Splits on `. ! ?` + whitespace, or newline | Regex boundary | Sends each completed sentence to TTS immediately |
| **Long-Clause Fallback (`min_clause_chars`)** | `36` chars (`>= 20` chars before `, ; :`) | In `extract_speakable_chunk()` | If a sentence is very long without a period, splits at a comma/colon so speech starts sooner |
| **Chat Memory Window** | Server: last `10` messages (5 turns); CLI: last `8` messages (4 turns) | System prompt always kept as index `0` | Keeps multi-turn context without bloating LLM prompts |
| **Default Prompt (No PDF)** | *"concise, natural-sounding voice assistant... 1 to 2 short spoken sentences without markdown, bullet points, or emojis."* | `AgentConfig.system_prompt` | Keeps replies brief and natural when no document is loaded |
| **Knowledge Base Prompt (`_KB_SYSTEM_PROMPT`)** | *"Indian voice assistant... answer using only the verified knowledge base excerpts... 1 to 3 short spoken sentences... spell out numbers naturally. If the excerpts do not contain the answer, say you would need to check."* | Active whenever PDF + RAG is on | Prevents made-up answers and formats numbers cleanly for speech |
| **Audio Pacing (`pace_realtime`)** | `False` | Optional debug pacing in `_stream_pcm_chunks` | Streams generated audio bytes immediately without artificial sleep delays |

### 4.4 Speech-to-Text (STT / "Ears") Parameters

Defined in [stt.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/providers/stt.py), [registry.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/registry.py), and [server.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/server.py).

| Provider (`stt_backend`) | Default Model | Key Parameters & Settings | What It Does (Plain English) |
| :--- | :--- | :--- | :--- |
| **`faster-whisper`** (Local) | `base.en` | `device="auto"` (CUDA `float16` if GPU available, else CPU `int8`), `beam_size=1`, `best_of=1`, `language="en"`, `condition_on_previous_text=False`, `vad_filter=False` | Runs locally with greedy decoding (`beam_size=1`) for lowest latency without cloud API calls |
| **`groq`** (Cloud) | `whisper-large-v3-turbo` (UI default) | Endpoint `https://api.groq.com/openai/v1`, sends WAV (`utterance.wav`), `response_format="text"` | Ultra-fast cloud Whisper; handles English, Hindi, and accented speech |
| **`deepgram`** (Cloud) | `nova-2` | Endpoint `https://api.deepgram.com/v1/listen`, `language="en-IN"`, `smart_format="true"`, `encoding="linear16"`, `sample_rate=16000`, `channels=1`, `timeout=30.0 s` | Cloud speech API tuned for Indian English (`en-IN`) with persistent HTTP client |
| **`openai`** (Cloud) | `gpt-4o-mini-transcribe` (UI default; class fallback `whisper-large-v3-turbo`) | Uses `AsyncOpenAI` `/audio/transcriptions` with WAV payload | OpenAI cloud transcription option (requires `OPENAI_API_KEY`) |
| **Partial-STT Polling (Server)** | Active only if `rag_mode == "hybrid-gemini"` OR `stt_backend == "faster-whisper"` | Starts at `>= 28,800 bytes` (`0.9 s` audio), re-polls every `+20,480 bytes` (`0.64 s`) | Checks partial words mid-sentence for RAG pre-fetching while protecting cloud STT from rate limits |

### 4.5 Language Model (LLM / "Brain") Parameters

Defined in [llm.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/providers/llm.py), [registry.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/registry.py), and [index.html](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/static/index.html).

| Provider (`llm_backend`) | Default Model | Key Parameters & Settings | What It Does (Plain English) |
| :--- | :--- | :--- | :--- |
| **`local-transformers`** (Local GPU/CPU) | `Qwen/Qwen2.5-1.5B-Instruct` | `max_new_tokens=128`, `temperature=0.4`, `do_sample=True` (when `temp > 0`), auto precision (`bfloat16` on supported CUDA, else `float16` / `float32`), `TextIteratorStreamer` | Runs privately on local NVIDIA GPU; low temperature keeps answers factual |
| **`groq`** (Cloud) | `openai/gpt-oss-20b` (UI/CLI default) | Endpoint `https://api.groq.com/openai/v1`, `max_tokens=600`, `temperature=0.4`, `stream=True` | Fast cloud inference; `600` max tokens gives reasoning models room to output full spoken answers |
| **`gemini`** (Cloud) | `gemini-2.5-flash` | `max_output_tokens=400`, `temperature=0.4`, `thinking_budget=0` (when `"2.5"` in model name) | Disables long internal reasoning (`thinking_budget=0`) so voice answers start quickly |
| **`ollama`** (Local Server) | `llama3.2:3b` (UI default) | `OLLAMA_BASE_URL` (default `http://localhost:11434/v1`), `max_tokens=600`, `temperature=0.4` | Connects to any locally running Ollama model |
| **`openai`** (Cloud) | `gpt-4o-mini` (UI default) | `max_tokens=600`, `temperature=0.4`, `stream=True` | OpenAI streaming chat option (requires `OPENAI_API_KEY`) |

### 4.6 Text-to-Speech (TTS / "Voice") Parameters

Defined in [tts.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/providers/tts.py) and [registry.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/registry.py).

| Provider (`tts_backend`) | Default Model & Voice | Key Parameters & Settings | What It Does (Plain English) |
| :--- | :--- | :--- | :--- |
| **`kokoro-onnx`** (Local) | Kokoro-82M (`kokoro-v1.0.onnx` `310.45 MB` + `voices-v1.0.bin` `26.91 MB`), voice `af_heart` | `speed=1.0`, `lang="en-us"`, native `24,000 Hz` resampled to `16,000 Hz`, cached in `models/kokoro/` | High-quality free local neural voice; auto-downloads weights on first warmup |
| **`elevenlabs`** (Cloud) | `eleven_flash_v2_5`, voice `george` | Voice aliases: `george`, `sarah`, `charlie`, `laura`, `alice` (or raw ID); `output_format="pcm_16000"`, `16,000 Hz`, `4,096`-byte HTTP chunks, `timeout=30.0 s` | Ultra-low-latency streaming cloud voice directly at 16 kHz PCM (no resampling needed) |
| **`groq`** (Cloud) | `canopylabs/orpheus-v1-english`, voice `troy` | `max_chars=190` word-safe splitter, `response_format="wav"`, unwraps & resamples to `16,000 Hz`, `4,096`-byte chunks | Expressive English voice; splits long replies into <=190-char segments |
| **`openai`** (Cloud) | `gpt-4o-mini-tts`, voice `coral` | `response_format="pcm"`, native `24,000 Hz` resampled to `16,000 Hz`, `4,096`-byte chunks | OpenAI streaming PCM voice (requires `OPENAI_API_KEY`) |
| **`tone`** (Test Fallback) | `tone-tts/523hz` | `523.25 Hz` sine wave, duration `160–600 ms` (`len(text) * 8 ms`), `16,000 Hz` | Instant zero-model audio beep for automated testing |

### 4.7 Knowledge Base & Smart Memory (RAG) Parameters

Defined in [rag.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/rag.py), [server.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/server.py), and [data/](file:///c:/Users/Adi/Projects/AI_Voice_Agent/data).

#### RAG Comparison Modes (`VALID_RAG_MODES`)
- **`hybrid` (Default):** Local 512d hash embeddings + `SemanticCache` + `SlowThinker` follow-up predictor + Partial-STT Pre-fetch + `<1 ms` Keyword Fusion.
- **`hybrid-gemini`:** Same hybrid acceleration, using cloud `gemini-embedding-001` (256d) embeddings (`tau = 0.40`).
- **`baseline-gemini`:** Traditional RAG using cloud Gemini 256d embeddings on every turn with cache (`max_size=0`, `tau=1.1`), SlowThinker, Partial-STT Pre-fetch, and Keyword Fusion all turned **OFF**.
- **`full-kb`:** Skips retrieval and injects the entire PDF text directly into the system prompt (`rag_source = "full_kb"`).
- **`off`:** Disables PDF knowledge base completely; plain voice assistant.

#### Knowledge Base PDFs Available in `data/`

| PDF Document | Pages | File Size | Chunks (`1000` chars, Server) | Chunks (`750` chars, CLI/Tests) |
| :--- | :---: | :---: | :---: | :---: |
| [rbi_emi_faq.pdf](file:///c:/Users/Adi/Projects/AI_Voice_Agent/data/rbi_emi_faq.pdf) | 3 | 144.9 KB | 10 chunks | 12 chunks |
| [rbi_credit_card_faq.pdf](file:///c:/Users/Adi/Projects/AI_Voice_Agent/data/rbi_credit_card_faq.pdf) | 7 | 192.8 KB | 16 chunks | 21 chunks |
| [rbi_ombudsman_faq.pdf](file:///c:/Users/Adi/Projects/AI_Voice_Agent/data/rbi_ombudsman_faq.pdf) | 10 | 164.2 KB | 42 chunks | 49 chunks |

#### Internal RAG Tuning Parameters

| Parameter / Setting | Value in Server / Engine | Class Default / Script Value | What It Does (Plain English) |
| :--- | :--- | :--- | :--- |
| **Chunk Size & Overlap** | `max_chars = 1000`, `overlap = 80` | `load_pdf_chunks`: `750` / `80`; `chunk_markdown`: `512` / `50` | Splits PDFs by `Q.` / `#` headers into readable pieces with 80-char overlap; automatically skips redacted `[***]` placeholders |
| **Prompt Context Cap (`format_context`)** | `max_chars = 4000` | `4000` chars | Prevents retrieved PDF excerpts from overflowing the AI's short voice prompt |
| **Chunks Retrieved (`top_k`)** | `4` chunks per turn | `HybridMemoryRouter`: `5` (`4` in server, CLI, and live script) | Maximum number of relevant PDF excerpts handed to the AI per question |
| **Local Embedder (`HashNGramEmbedder`)** | `dim = 512`, `simulated_latency_ms = 0.0` | Feature weights: word `2.5`, bigram `1.5`, char 4-gram `0.35` (Blake2b, L2-normalized) | Turns text into 512-number vectors locally in `<1 ms` with zero API cost |
| **Cloud Embedder (`GeminiEmbeddingProvider`)** | `gemini-embedding-001`, `dim = 256` | L2-normalized | High-accuracy semantic meaning vectors from Google Gemini API |
| **Semantic Cache Capacity (`max_size`)** | `2,000` entries (`0` in `baseline-gemini`) | `2000` | Maximum document chunks kept in fast in-memory LRU cache |
| **Cache Expiration (`ttl_s`)** | `300.0 s` (`5` minutes) | `300.0 s` | Automatically clears old cached items after 5 minutes |
| **Cache Match Threshold (`similarity_threshold` / `tau`)** | `0.22` (local 512d) / `0.40` (Gemini 256d) | `1.1` (disabled) in `baseline-gemini` | Minimum cosine similarity score required to reuse a cached excerpt |
| **Near-Duplicate Cutoff (`dedup_threshold`)** | `0.95` cosine similarity | `0.95` | Refreshes existing cache entries instead of storing near-identical copies |
| **SlowThinker Follow-Up Predictions** | `max_predictions = 5`, `prefetch_top_k = 10`, `min_interval_s = 0.5`, last `6` messages | `PriorityRetrieval`: fetches `base_top_k * 2` (`8` chunks) on cache miss | Predicts up to 5 likely follow-up topics in the background during pauses; falls back to `HeuristicTopicPredictor` (4 maps: `pricing`, `api`, `security`, `course`) if no LLM |
| **Partial-STT Trigger & Overlap** | `partial_min_words = 3`, `>= 1` non-stopword (38 stopwords), `+2` words to supersede | `_is_partial_usable`: `>= 50%` content-word overlap (or `>= 60%` all-word overlap) | Prevents firing on filler prefixes like *"What is the"* and discards stale prefetches if the speaker changes topic |
| **Keyword Fusion (`keyword_search`)** | Merges `max(2, top_k // 2)` (`2`) keyword hits | Title match weight `2.5`, body match weight `1.0` | Guarantees exact acronyms (`MCLR`, `UCB`, `EMI`) always appear in top results |
| **CLI Benchmark Flags (`manual_test_cli.py`)** | `--pdf data/rbi_emi_faq.pdf`, `--model openai/gpt-oss-20b`, `--top-k 4` | `--db-latency-ms 110.0`, `--partial-overlap-ms 550.0`, `--tts` (Kokoro vs Tone), `--offline-embed` | Allows reproducible terminal testing with simulated remote DB delay |

### 4.8 Telemetry & Performance Metrics Tracked per Turn

Defined in [metrics.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/metrics.py) (measured using nanosecond monotonic clocks `time.perf_counter_ns()`):

| Logged Field | Unit / Format | Formula / Source | Plain-English Meaning |
| :--- | :--- | :--- | :--- |
| `timestamp` | ISO-8601 UTC | Added at log write | Exact date and time the turn finished |
| `turn_id` | Integer | Incremental per session | Question number in the conversation |
| `architecture` | Text | `cascaded-streaming` / `cascaded-sequential` / `phase1-*` | Which pipeline layout ran |
| `models` | JSON object | `{stt, llm, tts}` | Exact AI models used for Ears, Brain, and Voice |
| `input_audio_ms` | Milliseconds | Audio buffer length | How long the user spoke |
| `stt_ms` | Milliseconds | `stt_end - stt_start` | Time taken to transcribe voice into text |
| `rag_ms` | Milliseconds | `rag_end - rag_start` | Time taken to fetch matching PDF facts |
| `rag_mode` | Text | `hybrid` / `hybrid-gemini` / `baseline-gemini` / `full-kb` / `off` | Which RAG strategy was selected |
| `rag_source` | Text | `prefetch` / `semantic_cache` / `vector_store` / `full_kb` / `empty` | Whether facts were already pre-fetched, cached, or freshly searched |
| `rag_chunks_count` | Integer (`0–4`) | `len(rag_result.chunks)` | How many PDF excerpts were given to the AI |
| `llm_ttft_ms` | Milliseconds | `llm_first_token - llm_start` | Wait time for the AI's very first piece of text |
| `llm_ttfs_ms` | Milliseconds | `llm_first_sentence - llm_start` | Wait time until the first complete sentence goes to TTS |
| `llm_total_ms` | Milliseconds | `llm_end - llm_start` | Total time for the AI to finish writing the whole answer |
| `llm_tokens_per_sec` | Chunks / sec | `llm_output_tokens / (llm_total_ms / 1000)` | Speed of text chunk streaming from the LLM |
| `tts_ttfb_ms` | Milliseconds | `tts_first_audio - tts_start` | Wait time for the voice generator to produce its first sound |
| `tts_total_ms` | Milliseconds | `tts_end - tts_start` | Total compute time spent generating speech |
| `tts_audio_duration_ms` | Milliseconds | Sum of generated audio chunks | Length of the spoken reply you actually hear |
| `tts_rtf` | Ratio | `tts_total_ms / tts_audio_duration_ms` | Real-Time Factor (`< 1.0` = faster than real-time playback) |
| `e2e_voice_latency_ms` | Milliseconds | `tts_first_audio - speech_end` | **The #1 user metric:** total silence from when you stop talking until the AI starts speaking |
| `transcript` / `response_text` | Text | STT output & LLM reply | Exact question heard and exact answer spoken |

---

## 5. Observed Issues & Practical Recommendations

1. **Best Recommended Daily Setup (`< 1 s` Typical Latency):**  
   Use **`cascaded-streaming`** + **RAG Mode `hybrid`** + **`groq` (`whisper-large-v3-turbo`)** + **`groq` (`openai/gpt-oss-20b`)** + **`elevenlabs` (`eleven_flash_v2_5`)** — or swap ElevenLabs for **`kokoro-onnx` (`af_heart`)** when you want zero TTS API cost.
2. **Always Click `Warmup Models` First for Local GPU Models:**  
   Testing `Qwen/Qwen2.5-1.5B-Instruct` without pre-warming caused a **9,926 ms** (~10 s) first-turn delay while loading weights; once warmed on the RTX 2000 Ada GPU, first-token latency dropped to **339 – 472 ms**.
3. **Keep Partial-STT Polling Off for Cloud STT + Local RAG:**  
   When `hybrid` uses local `HashNGramEmbedder` (`0.7 ms`), polling Groq Whisper mid-utterance is unnecessary and coincided with 4 turns hitting **3.27–3.31 s** API spikes. The latest guard in [server.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/server.py#L332-L334) addresses this by restricting partial polling to `hybrid-gemini` or local `faster-whisper`.
4. **Minor Code Bug Spotted in `registry.py` (`get_tts`):**  
   In [registry.py](file:///c:/Users/Adi/Projects/AI_Voice_Agent/src/voice_agent_lab/registry.py#L115-L119), `get_tts()` contains a stray `elif backend == "deepgram":` branch referencing `_stt_cache` and an undefined `model` variable (likely a copy-paste from `get_stt()`). It does not affect current UI options because `deepgram` is not listed as a TTS backend, but cleaning it up is recommended.
