"""Hybrid Speculative RAG: VOICEAGENTRAG Dual-Agent Cache + Sarvam Partial-STT Pre-Fetch."""

from __future__ import annotations

import asyncio
import hashlib
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np


def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
    """L2-normalize a 1D or 2D float32 array with zero-norm protection."""
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / max(norm, 1e-12)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


@dataclass(slots=True)
class DocumentChunk:
    """A single knowledge-base chunk with optional precomputed embedding."""

    chunk_id: str
    title: str
    text: str
    embedding: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class RetrievalResult:
    """Outcome of a retrieval step for telemetry and prompt injection."""

    chunks: list[DocumentChunk]
    source: str  # "prefetch" | "semantic_cache" | "vector_store" | "keyword" | "empty"
    latency_ms: float
    cache_hit: bool
    prefetch_hit: bool


def chunk_markdown(
    markdown_text: str,
    *,
    max_chars: int = 512,
    overlap: int = 50,
) -> list[DocumentChunk]:
    """Split markdown or FAQ text by headers/Q&A markers, then by overlapping char windows."""
    sections: list[tuple[str, str]] = []
    current_title = "General"
    current_lines: list[str] = []

    for line in markdown_text.splitlines():
        stripped = line.strip()
        header_match = re.match(r"^#{1,4}\s+(.+)$", stripped)
        faq_match = re.match(r"^Q\.?\s*(\d+)\b\s*(.*)$", stripped)
        num_faq_match = re.match(
            r"^(\d{1,3})\.\s+((?:What|Who|Where|When|Why|How|Is|Are|Can|Could|Do|Does|Did|Which|Will|In\s+what)\b.+)$",
            stripped,
        )
        if header_match:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, body))
            current_title = header_match.group(1).strip()
            current_lines = []
        elif faq_match:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, body))
            q_rest = faq_match.group(2).strip()
            current_title = f"Q.{faq_match.group(1)} {q_rest}".strip()[:120]
            current_lines = [stripped]
        elif num_faq_match:
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, body))
            current_title = f"Q.{num_faq_match.group(1)} {num_faq_match.group(2).strip()}"[:120]
            current_lines = [stripped]
        else:
            current_lines.append(line)

    tail = "\n".join(current_lines).strip()
    if tail:
        sections.append((current_title, tail))

    chunks: list[DocumentChunk] = []
    step = max(1, max_chars - overlap)
    idx = 0
    for title, body in sections:
        # Skip deleted/placeholder FAQ items such as "Q.4 2[**********]."
        if re.fullmatch(r"(?:Q\.?\s*\d+\s*)?\d*\[?\*+\]?\.?", body.strip()):
            continue
        if len(body) <= max_chars:
            chunks.append(DocumentChunk(chunk_id=f"chunk_{idx}", title=title, text=body))
            idx += 1
            continue
        for start in range(0, len(body), step):
            piece = body[start : start + max_chars].strip()
            if piece:
                chunks.append(DocumentChunk(chunk_id=f"chunk_{idx}", title=title, text=piece))
                idx += 1
            if start + max_chars >= len(body):
                break
    return chunks


def load_pdf_chunks(
    pdf_path: str | Path,
    *,
    max_chars: int = 750,
    overlap: int = 80,
) -> list[DocumentChunk]:
    """Extract text from a PDF file and split it into retrieval-ready DocumentChunks."""
    from pypdf import PdfReader

    reader = PdfReader(str(pdf_path))
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    # Remove isolated page-number lines so they don't pollute section bodies
    cleaned_lines: list[str] = []
    for line in "\n".join(pages).splitlines():
        if re.fullmatch(r"\d{1,3}", line.strip()):
            continue
        cleaned_lines.append(line)
    return chunk_markdown("\n".join(cleaned_lines), max_chars=max_chars, overlap=overlap)


class EmbeddingProvider(Protocol):
    """Async text embedding backend returning L2-normalized float32 vectors."""

    name: str
    dim: int

    async def embed(self, texts: list[str]) -> np.ndarray:
        """Embed a batch of strings into shape (len(texts), dim)."""
        ...


class HashNGramEmbedder:
    """Deterministic zero-dependency local embedder (word + char n-gram feature hashing)."""

    def __init__(self, dim: int = 512, simulated_latency_ms: float = 0.0) -> None:
        self.dim = dim
        self.simulated_latency_ms = simulated_latency_ms
        self.name = f"hash-ngram-{dim}d"

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        raw_words = [w for w in cleaned.split() if len(w) > 1]
        words = [w for w in raw_words if w not in _STOPWORDS] or raw_words

        # Word unigrams (higher weight) + bigrams + char 4-grams (handles morphology/typos)
        features: list[tuple[str, float]] = [(f"w:{w}", 2.5) for w in words]
        features.extend((f"bg:{words[i]}_{words[i + 1]}", 1.5) for i in range(len(words) - 1))
        for w in words:
            if len(w) >= 4:
                for i in range(len(w) - 3):
                    features.append((f"c4:{w[i:i+4]}", 0.35))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            raw = int.from_bytes(digest, "little")
            bucket = raw % self.dim
            sign = 1.0 if ((raw >> 63) & 1) == 0 else -1.0
            vec[bucket] += sign * weight
        return _l2_normalize(vec)

    async def embed(self, texts: list[str]) -> np.ndarray:
        if self.simulated_latency_ms > 0:
            await asyncio.sleep(self.simulated_latency_ms / 1000.0)
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([self._encode_one(t) for t in texts], axis=0)


class GeminiEmbeddingProvider:
    """Cloud Gemini text embeddings (256-dim default, matching Bharat Voice Agent deck)."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "gemini-embedding-001",
        dim: int = 256,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.dim = dim
        self.name = f"gemini/{model}-{dim}d"
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _embed_sync(self, texts: list[str]) -> np.ndarray:
        client = self._get_client()
        resp = client.models.embed_content(
            model=self.model,
            contents=texts,
            config={"output_dimensionality": self.dim},
        )
        arr = np.asarray([e.values for e in resp.embeddings], dtype=np.float32)
        return _l2_normalize(arr)

    async def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return await asyncio.to_thread(self._embed_sync, texts)


class VectorStore(Protocol):
    """Remote or local vector database backend."""

    async def search(
        self,
        query_vec: np.ndarray,
        query_text: str,
        top_k: int = 5,
    ) -> list[DocumentChunk]:
        """Return the top-k matching document chunks."""
        ...


class InMemoryVectorStore:
    """In-memory vector store with optional simulated network round-trip latency."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        embedder: EmbeddingProvider,
        *,
        simulated_latency_ms: float = 0.0,
    ) -> None:
        self._chunks = chunks
        self._embedder = embedder
        self.simulated_latency_ms = simulated_latency_ms
        self._matrix: np.ndarray | None = None
        self.search_calls = 0

    async def index(self) -> None:
        """Compute embeddings for all unembedded chunks."""
        if not self._chunks:
            self._matrix = np.zeros((0, self._embedder.dim), dtype=np.float32)
            return
        texts = [f"{c.title}\n{c.text}" for c in self._chunks]
        embs = await self._embedder.embed(texts)
        for chunk, emb in zip(self._chunks, embs):
            chunk.embedding = emb
        self._matrix = _l2_normalize(embs)

    async def search(
        self,
        query_vec: np.ndarray,
        query_text: str,
        top_k: int = 5,
    ) -> list[DocumentChunk]:
        self.search_calls += 1
        if self.simulated_latency_ms > 0:
            await asyncio.sleep(self.simulated_latency_ms / 1000.0)
        if self._matrix is None:
            await self.index()
        if self._matrix is None or self._matrix.shape[0] == 0:
            return []

        q = _l2_normalize(query_vec)
        scores = self._matrix @ q
        k = min(top_k, len(self._chunks))
        top_idx = np.argpartition(scores, -k)[-k:]
        top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]
        return [self._chunks[int(i)] for i in top_idx]

    def keyword_search(self, query_text: str, top_k: int = 5) -> list[DocumentChunk]:
        """Sub-10ms zero-API keyword + bigram scorer (Bharat deck fast path)."""
        raw_tokens = re.findall(r"[a-z0-9]+", query_text.lower())
        tokens = {t for t in raw_tokens if len(t) > 1 and t not in _STOPWORDS} or set(raw_tokens)
        if not tokens or not self._chunks:
            return []
        scored: list[tuple[float, DocumentChunk]] = []
        for chunk in self._chunks:
            title_tokens = set(re.findall(r"[a-z0-9]+", chunk.title.lower()))
            body_tokens = set(re.findall(r"[a-z0-9]+", chunk.text.lower()))
            # Weight rare/acronym matches and title hits higher
            title_hits = tokens & title_tokens
            body_hits = tokens & body_tokens
            score = 2.5 * len(title_hits) + 1.0 * len(body_hits)
            if score > 0:
                scored.append((score, chunk))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [chunk for _, chunk in scored[:top_k]]


@dataclass(slots=True)
class _CacheEntry:
    chunk: DocumentChunk
    embedding: np.ndarray
    expires_at: float
    score: float


class SemanticCache:
    """In-memory cosine-similarity cache indexed by *document* embeddings (VOICEAGENTRAG 2.2)."""

    def __init__(
        self,
        *,
        max_size: int = 2000,
        ttl_s: float = 300.0,
        similarity_threshold: float = 0.40,
        dedup_threshold: float = 0.95,
    ) -> None:
        self.max_size = max_size
        self.ttl_s = ttl_s
        self.similarity_threshold = similarity_threshold
        self.dedup_threshold = dedup_threshold
        self._entries: OrderedDict[str, _CacheEntry] = OrderedDict()
        self._dirty = True
        self._keys: list[str] = []
        self._matrix: np.ndarray | None = None

        self.hits = 0
        self.misses = 0
        self.puts = 0
        self.evictions = 0

    def __len__(self) -> int:
        self._purge_expired()
        return len(self._entries)

    def _purge_expired(self) -> None:
        now = time.monotonic()
        expired = [k for k, v in self._entries.items() if v.expires_at <= now]
        if expired:
            for k in expired:
                del self._entries[k]
            self._dirty = True

    def _rebuild_index(self) -> None:
        if not self._dirty:
            return
        if not self._entries:
            self._keys = []
            self._matrix = None
        else:
            self._keys = list(self._entries.keys())
            self._matrix = np.stack([e.embedding for e in self._entries.values()], axis=0)
        self._dirty = False

    def put(self, chunk: DocumentChunk, embedding: np.ndarray | None = None, score: float = 1.0) -> None:
        """Insert or refresh a document chunk indexed by its own normalized embedding."""
        if self.max_size <= 0:
            return
        emb = embedding if embedding is not None else chunk.embedding
        if emb is None:
            raise ValueError(f"Chunk {chunk.chunk_id} has no embedding for SemanticCache.put()")
        norm_emb = _l2_normalize(emb)
        now = time.monotonic()
        expires_at = now + self.ttl_s

        self._purge_expired()

        # Exact chunk_id refresh
        if chunk.chunk_id in self._entries:
            self._entries[chunk.chunk_id] = _CacheEntry(chunk, norm_emb, expires_at, score)
            self._entries.move_to_end(chunk.chunk_id)
            self._dirty = True
            return

        # Near-duplicate detection (> 0.95 cosine similarity)
        self._rebuild_index()
        if self._matrix is not None and self._matrix.shape[0] > 0:
            sims = self._matrix @ norm_emb
            best_idx = int(np.argmax(sims))
            if float(sims[best_idx]) > self.dedup_threshold:
                dup_key = self._keys[best_idx]
                self._entries[dup_key] = _CacheEntry(chunk, norm_emb, expires_at, score)
                self._entries.move_to_end(dup_key)
                self._dirty = True
                return

        while len(self._entries) >= self.max_size:
            self._entries.popitem(last=False)
            self.evictions += 1

        self._entries[chunk.chunk_id] = _CacheEntry(chunk, norm_emb, expires_at, score)
        self.puts += 1
        self._dirty = True

    def get(
        self,
        query_embedding: np.ndarray,
        *,
        top_k: int = 5,
        threshold: float | None = None,
    ) -> list[DocumentChunk]:
        """Sub-millisecond cosine search over cached document chunks."""
        self._purge_expired()
        self._rebuild_index()
        if self._matrix is None or self._matrix.shape[0] == 0:
            self.misses += 1
            return []

        tau = self.similarity_threshold if threshold is None else threshold
        q = _l2_normalize(query_embedding)
        sims = self._matrix @ q
        passing = np.where(sims >= tau)[0]
        if passing.size == 0:
            self.misses += 1
            return []

        sorted_idx = passing[np.argsort(sims[passing])[::-1]][:top_k]
        results: list[DocumentChunk] = []
        for idx in sorted_idx:
            key = self._keys[int(idx)]
            self._entries.move_to_end(key)
            results.append(self._entries[key].chunk)

        self.hits += 1
        return results


class TopicPredictor(Protocol):
    """Predicts likely follow-up document-style descriptions from recent dialogue."""

    async def predict(self, history: list[dict[str, str]], max_topics: int = 5) -> list[str]:
        """Return document-style descriptions of likely next user topics."""
        ...


class HeuristicTopicPredictor:
    """Fast zero-LLM fallback predictor using topic-cluster adjacency."""

    _FOLLOWUP_MAP: dict[str, list[str]] = {
        "pricing": [
            "EMI installment plans, group discounts, and early bird pricing options",
            "Enterprise billing, annual plan discounts, and refund policy details",
        ],
        "api": [
            "API authentication headers, rate limits, and contacts or deals endpoints",
            "Webhook payloads, SDK quickstart, and API error troubleshooting",
        ],
        "security": [
            "SOC 2 compliance, encryption at rest and in transit, and data residency",
            "Role-based access control, SSO integration, and audit logging",
        ],
        "course": [
            "Course syllabus, live session schedule, prerequisites, and certification",
            "Course pricing, batch start dates, and hardware requirements",
        ],
    }

    async def predict(self, history: list[dict[str, str]], max_topics: int = 5) -> list[str]:
        recent_text = " ".join(m.get("content", "") for m in history[-6:]).lower()
        predictions: list[str] = []
        for keyword, topics in self._FOLLOWUP_MAP.items():
            if keyword in recent_text:
                predictions.extend(topics)
        if not predictions and history:
            last_user = next(
                (m["content"] for m in reversed(history) if m.get("role") == "user"),
                "",
            )
            if last_user:
                predictions.append(f"Detailed documentation and follow-up answers about {last_user}")
        return predictions[:max_topics]


class LLMTopicPredictor:
    """Uses any streaming LLMProvider to predict document-style follow-up topics."""

    def __init__(self, llm: Any) -> None:
        self._llm = llm

    async def predict(self, history: list[dict[str, str]], max_topics: int = 5) -> list[str]:
        window = history[-6:]
        convo = "\n".join(f"{m['role']}: {m['content']}" for m in window if m.get("content"))
        prompt = (
            f"Based on this voice conversation, predict up to {max_topics} likely follow-up topics "
            "the user may ask next. Write each as a short document-style description (NOT a question), "
            "one per line, no numbering.\n\n"
            f"{convo}"
        )
        parts: list[str] = []
        async for delta in self._llm.stream_chat([{"role": "user", "content": prompt}]):
            parts.append(delta)
        lines = [ln.strip("-*•0123456789. ").strip() for ln in "".join(parts).splitlines()]
        return [ln for ln in lines if ln][:max_topics]


class SlowThinker:
    """Background agent predicting follow-ups and handling PriorityRetrieval (VOICEAGENTRAG 2.3)."""

    def __init__(
        self,
        *,
        vector_store: VectorStore,
        embedder: EmbeddingProvider,
        cache: SemanticCache,
        predictor: TopicPredictor | None = None,
        max_predictions: int = 5,
        prefetch_top_k: int = 10,
        min_interval_s: float = 0.5,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.cache = cache
        self.predictor = predictor or HeuristicTopicPredictor()
        self.max_predictions = max_predictions
        self.prefetch_top_k = prefetch_top_k
        self.min_interval_s = min_interval_s

        self._last_prediction_at = 0.0
        self._tasks: set[asyncio.Task[None]] = set()
        self.predictions_run = 0
        self.priority_retrievals = 0

    def _track(self, coro: Any) -> asyncio.Task[None]:
        task: asyncio.Task[None] = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def schedule_followup_prefetch(self, history: list[dict[str, str]]) -> asyncio.Task[None] | None:
        """Predict follow-up topics in the background during inter-turn idle time."""
        now = time.monotonic()
        if now - self._last_prediction_at < self.min_interval_s:
            return None
        self._last_prediction_at = now
        snapshot = list(history[-6:])
        return self._track(self._run_followup_prefetch(snapshot))

    async def _run_followup_prefetch(self, history: list[dict[str, str]]) -> None:
        topics = await self.predictor.predict(history, max_topics=self.max_predictions)
        if not topics:
            return
        self.predictions_run += 1
        topic_vecs = await self.embedder.embed(topics)

        async def _fetch_one(topic: str, vec: np.ndarray) -> None:
            chunks = await self.vector_store.search(vec, topic, top_k=self.prefetch_top_k)
            for chunk in chunks:
                emb = chunk.embedding
                if emb is None:
                    emb = (await self.embedder.embed([f"{chunk.title}\n{chunk.text}"]))[0]
                self.cache.put(chunk, emb)

        await asyncio.gather(*(_fetch_one(t, v) for t, v in zip(topics, topic_vecs)))

    def schedule_priority_retrieval(self, query_text: str, base_top_k: int = 5) -> asyncio.Task[None]:
        """Triggered on FastTalker cache miss to quickly warm chunks around the missed topic."""
        return self._track(self._run_priority_retrieval(query_text, base_top_k * 2))

    async def _run_priority_retrieval(self, query_text: str, top_k: int) -> None:
        self.priority_retrievals += 1
        vec = (await self.embedder.embed([query_text]))[0]
        chunks = await self.vector_store.search(vec, query_text, top_k=top_k)
        for chunk in chunks:
            emb = chunk.embedding
            if emb is None:
                emb = (await self.embedder.embed([f"{chunk.title}\n{chunk.text}"]))[0]
            self.cache.put(chunk, emb)

    async def drain(self) -> None:
        """Wait for all active background tasks (useful in tests and graceful shutdown)."""
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def aclose(self) -> None:
        """Cancel and clean up any pending background tasks."""
        for task in list(self._tasks):
            task.cancel()
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)


_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
        "for", "from", "how", "i", "in", "is", "it", "me", "my", "of", "on",
        "or", "please", "tell", "that", "the", "this", "to", "what", "when",
        "where", "which", "who", "will", "with", "you", "your",
    }
)


@dataclass(slots=True)
class _PartialPrefetchState:
    last_query: str = ""
    word_count: int = 0
    task: asyncio.Task[tuple[list[DocumentChunk], str]] | None = None


class HybridMemoryRouter:
    """Combines VOICEAGENTRAG (FastTalker + SlowThinker) with Sarvam Partial-STT Pre-Fetch."""

    def __init__(
        self,
        *,
        vector_store: VectorStore,
        embedder: EmbeddingProvider,
        cache: SemanticCache | None = None,
        predictor: TopicPredictor | None = None,
        top_k: int = 5,
        partial_min_words: int = 3,
        enable_partial_prefetch: bool = True,
        enable_slow_thinker: bool = True,
        enable_keyword_fusion: bool = True,
    ) -> None:
        self.vector_store = vector_store
        self.embedder = embedder
        self.cache = cache if cache is not None else SemanticCache()
        self.slow_thinker = SlowThinker(
            vector_store=vector_store,
            embedder=embedder,
            cache=self.cache,
            predictor=predictor,
        )
        self.top_k = top_k
        self.partial_min_words = partial_min_words
        self.enable_partial_prefetch = enable_partial_prefetch
        self.enable_slow_thinker = enable_slow_thinker
        self.enable_keyword_fusion = enable_keyword_fusion
        self._inflight: dict[int, _PartialPrefetchState] = {}

    def start_turn(self, turn_id: int) -> None:
        """Reset intra-turn partial-STT pre-fetch state for a new user utterance."""
        prev = self._inflight.pop(turn_id, None)
        if prev and prev.task and not prev.task.done():
            prev.task.cancel()
        self._inflight[turn_id] = _PartialPrefetchState()

    def on_partial_transcript(self, turn_id: int, partial_text: str) -> bool:
        """Sarvam Pattern 2: start async retrieval as soon as partial STT hits 3+ words."""
        if not self.enable_partial_prefetch:
            return False
        cleaned = partial_text.strip()
        words = cleaned.split()
        if len(words) < self.partial_min_words:
            return False

        # Require at least one non-stopword so filler prefixes like "what is the" wait for topic words.
        content_words = [w for w in re.findall(r"[a-z0-9]+", cleaned.lower()) if w not in _STOPWORDS]
        if not content_words:
            return False

        state = self._inflight.setdefault(turn_id, _PartialPrefetchState())
        if cleaned == state.last_query:
            return False
        if state.task is not None and not state.task.done():
            # Only supersede an active task if significantly more words arrived (+2 words).
            if len(words) < state.word_count + 2:
                return False
            state.task.cancel()

        state.last_query = cleaned
        state.word_count = len(words)
        state.task = asyncio.create_task(self._prefetch_for_partial(cleaned))
        return True

    async def _prefetch_for_partial(self, query_text: str) -> tuple[list[DocumentChunk], str]:
        q_vec = (await self.embedder.embed([query_text]))[0]
        cached = self.cache.get(q_vec, top_k=self.top_k)
        if cached:
            return cached, "semantic_cache"

        chunks = await self.vector_store.search(q_vec, query_text, top_k=self.top_k)
        for chunk in chunks:
            emb = chunk.embedding
            if emb is None:
                emb = (await self.embedder.embed([f"{chunk.title}\n{chunk.text}"]))[0]
            self.cache.put(chunk, emb)
        return chunks, "vector_store"

    @staticmethod
    def _is_partial_usable(partial_query: str, final_query: str) -> bool:
        p_all = set(re.findall(r"[a-z0-9]+", partial_query.lower()))
        f_all = set(re.findall(r"[a-z0-9]+", final_query.lower()))
        if not p_all or not f_all:
            return False
        p_content = {w for w in p_all if w not in _STOPWORDS}
        f_content = {w for w in f_all if w not in _STOPWORDS}
        if p_content and f_content:
            return (len(p_content & f_content) / len(f_content)) >= 0.5
        return (len(p_all & f_all) / len(f_all)) >= 0.6

    def _merge_keyword_hits(self, query_text: str, chunks: list[DocumentChunk]) -> list[DocumentChunk]:
        """Dual-path fusion (Bharat deck Layer 3): prepend exact <1ms keyword hits for acronyms/terms."""
        if not self.enable_keyword_fusion:
            return chunks
        kw_fn = getattr(self.vector_store, "keyword_search", None)
        if not callable(kw_fn):
            return chunks
        kw_hits: list[DocumentChunk] = kw_fn(query_text, top_k=max(2, self.top_k // 2))
        if not kw_hits:
            return chunks
        seen: set[str] = set()
        merged: list[DocumentChunk] = []
        for c in [*kw_hits, *chunks]:
            if c.chunk_id not in seen:
                seen.add(c.chunk_id)
                merged.append(c)
            if len(merged) >= self.top_k:
                break
        return merged

    async def retrieve(self, turn_id: int, final_query: str) -> RetrievalResult:
        """FastTalker retrieval: consume usable partial prefetch, else cache, else vector store."""
        t0 = time.perf_counter_ns()
        cleaned = final_query.strip()
        if not cleaned:
            return RetrievalResult([], "empty", 0.0, False, False)

        # 1. Check in-flight Sarvam partial-STT pre-fetch
        state = self._inflight.pop(turn_id, None)
        if state and state.task is not None:
            if self._is_partial_usable(state.last_query, cleaned):
                chunks, _inner_source = await state.task
                chunks = self._merge_keyword_hits(cleaned, chunks)
                elapsed_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)
                return RetrievalResult(
                    chunks=chunks,
                    source="prefetch",
                    latency_ms=elapsed_ms,
                    cache_hit=False,
                    prefetch_hit=True,
                )
            if not state.task.done():
                state.task.cancel()

        # 2. VOICEAGENTRAG FastTalker: embed query -> sub-ms SemanticCache lookup
        q_vec = (await self.embedder.embed([cleaned]))[0]
        cached = self.cache.get(q_vec, top_k=self.top_k)
        if cached:
            merged = self._merge_keyword_hits(cleaned, cached)
            elapsed_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)
            return RetrievalResult(
                chunks=merged,
                source="semantic_cache",
                latency_ms=elapsed_ms,
                cache_hit=True,
                prefetch_hit=False,
            )

        # 3. Cache miss -> fallback to remote/local vector store & cache-on-miss
        chunks = await self.vector_store.search(q_vec, cleaned, top_k=self.top_k)
        for chunk in chunks:
            emb = chunk.embedding
            if emb is None:
                emb = (await self.embedder.embed([f"{chunk.title}\n{chunk.text}"]))[0]
            self.cache.put(chunk, emb)

        if self.enable_slow_thinker:
            self.slow_thinker.schedule_priority_retrieval(cleaned, base_top_k=self.top_k)

        chunks = self._merge_keyword_hits(cleaned, chunks)
        elapsed_ms = round((time.perf_counter_ns() - t0) / 1_000_000.0, 3)
        return RetrievalResult(
            chunks=chunks,
            source="vector_store",
            latency_ms=elapsed_ms,
            cache_hit=False,
            prefetch_hit=False,
        )

    def on_turn_finished(self, history: list[dict[str, str]]) -> asyncio.Task[None] | None:
        """Trigger background SlowThinker predictions while user listens/thinks."""
        if not self.enable_slow_thinker:
            return None
        return self.slow_thinker.schedule_followup_prefetch(history)

    @staticmethod
    def format_context(chunks: list[DocumentChunk], max_chars: int = 4000) -> str:
        """Format retrieved chunks compactly for voice-modality system injection."""
        if not chunks:
            return ""
        parts: list[str] = []
        total = 0
        for chunk in chunks:
            block = f"[{chunk.title}] {chunk.text}"
            if total + len(block) > max_chars and parts:
                break
            parts.append(block)
            total += len(block)
        return "\n\n".join(parts)

    async def aclose(self) -> None:
        for state in self._inflight.values():
            if state.task and not state.task.done():
                state.task.cancel()
        self._inflight.clear()
        await self.slow_thinker.aclose()
