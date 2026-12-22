"""3-Way Hybrid Retriever (Dense + BM25 + Multi-hop Graph) with RRF & Multi-Attribute Scoring.

Retrieval Modalities
--------------------
1. **Dense Semantic Retriever (`dense`)**:
   - Primary: Google Gemini `text-embedding-004` via `google-genai` SDK when
     `GEMINI_API_KEY` is configured, with automatic per-chunk embedding caching and
     cosine similarity ranking.
   - Local Fallback: Fast TF-IDF + Truncated SVD (Latent Semantic Analysis) when
     `GEMINI_API_KEY` is unset (or if upstream embedding calls fail).
2. **Sparse Lexical Retriever (`bm25`)**:
   - Powered by `rank_bm25.BM25Okapi` with a code- and error-code-aware dual tokenizer
     that preserves exact technical literals (`ERR_AUTH_401`, `0x80070005`, `/api/ingest`)
     alongside decomposed identifier sub-tokens (`err`, `auth`, `401`).
3. **Multi-Hop Knowledge Graph Retriever (`graph`)**:
   - Backed by `GraphStore` (Neo4j + mirrored `networkx.MultiDiGraph` persisted to disk),
     expanding query-matched seed entities across 1-hop and 2-hop `(Subject)-[RELATION]->(Object)`
     triples and emitting verifiable `CypherQueryTrace` records.

Fusion & Pluggable Sponsor Scoring
----------------------------------
All three ranked lists are fused via Reciprocal Rank Fusion (`score = sum(1 / (k + rank))`,
`k = 60`). When `ENABLE_MULTI_ATTRIBUTE_SCORING=true`, fused candidates are projected into
`SuperlinkedMultiAttributeIndex` to combine semantic relevance, exponential recency decay,
and document authority weights.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any

from rank_bm25 import BM25Okapi

from app.adapters.superlinked_idx import SuperlinkedMultiAttributeIndex
from app.config import EngineSettings, get_settings
from app.graph_store import GraphExpansionStats, GraphStore
from app.observability.sentry_tracing import OmniGraphAgentTracer, estimate_tokens
from app.schemas import (
    ChunkAttribution,
    ChunkRecord,
    CypherQueryTrace,
    GraphPathEvidence,
    RetrievedChunk,
    RetrieverModalityScore,
)

logger = logging.getLogger("omnigraph.retriever")

try:
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize as l2_normalize

    _HAS_SKLEARN = True
except Exception:  # pragma: no cover
    np = None  # type: ignore[assignment]
    _HAS_SKLEARN = False

try:
    from google import genai
    from google.genai import types as genai_types

    _HAS_GENAI = True
except Exception:  # pragma: no cover
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]
    _HAS_GENAI = False


_RAW_TOKEN_RE = re.compile(r"/?[A-Za-z0-9_]+(?:[-.:/][A-Za-z0-9_]+)*")
_CAMEL_BOUNDARY_RE = re.compile(r"([a-z0-9])([A-Z])|([A-Z]+)([A-Z][a-z])")
_BM25_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "what", "when", "where", "which", "who", "why", "how", "does",
    "do", "did", "can", "could", "should", "would",
}


def tokenize_for_bm25(text: str) -> list[str]:
    """Emit both exact technical symbols (`err_auth_401`) and split sub-tokens (`err`, `auth`, `401`)."""
    tokens: list[str] = []
    for match in _RAW_TOKEN_RE.finditer(text):
        raw = match.group(0).strip(".:")
        if not raw:
            continue
        low = raw.lower()
        if low in _BM25_STOPWORDS and len(low) <= 4:
            continue
        tokens.append(low)

        if any(sep in raw for sep in ("_", "-", "/", ".", ":")) or (
            raw != low and raw != raw.upper()
        ):
            camel_split = _CAMEL_BOUNDARY_RE.sub(r"\1\3 \2\4", raw)
            parts = [
                p.lower()
                for p in re.split(r"[_\-/.:\s]+", camel_split)
                if len(p) >= 2 and p.lower() not in _BM25_STOPWORDS
            ]
            if len(parts) > 1:
                tokens.extend(parts)
    return tokens


class DenseSemanticIndex:
    """Maintains dense embeddings using Gemini `text-embedding-004` or local TF-IDF/SVD."""

    def __init__(self, settings: EngineSettings) -> None:
        self.settings = settings
        self._chunk_ids: list[str] = []
        self._texts: list[str] = []

        self._gemini_vectors: dict[str, list[float]] = {}
        self._gemini_failed_permanently: bool = False

        self._tfidf: Any = None
        self._svd: Any = None
        self._local_matrix: Any = None
        self._local_dirty: bool = True

        self._py_vocab: dict[str, float] = {}
        self._py_doc_vecs: list[dict[str, float]] = []

    @property
    def active_backend(self) -> str:
        if self._use_gemini():
            return f"gemini:{self.settings.gemini_embedding_model}"
        if _HAS_SKLEARN:
            return f"local:tfidf-svd(dim={self.settings.svd_components})"
        return "local:pure-python-tfidf"

    def _use_gemini(self) -> bool:
        return (
            self.settings.has_gemini_key
            and _HAS_GENAI
            and not self._gemini_failed_permanently
        )

    def rebuild(self, chunks: list[ChunkRecord]) -> None:
        self._chunk_ids = [c.chunk_id for c in chunks]
        self._texts = [c.contextualized_text for c in chunks]
        self._local_dirty = True

        if not chunks:
            self._local_matrix = None
            return

        if self._use_gemini():
            missing = [c for c in chunks if c.chunk_id not in self._gemini_vectors]
            if missing:
                try:
                    self._embed_gemini_batches(missing)
                    return
                except Exception as exc:
                    logger.warning(
                        "Gemini embedding (%s) unavailable (%s); falling back to local TF-IDF/SVD.",
                        self.settings.gemini_embedding_model,
                        exc,
                    )
                    self._gemini_failed_permanently = True

        self._build_local_index()

    def _embed_gemini_batches(self, chunks: list[ChunkRecord]) -> None:
        assert genai is not None
        client = genai.Client(api_key=self.settings.gemini_api_key)
        batch_size = 64
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            contents = [c.contextualized_text for c in batch]
            kwargs: dict[str, Any] = {
                "model": self.settings.gemini_embedding_model,
                "contents": contents,
            }
            if genai_types is not None and hasattr(genai_types, "EmbedContentConfig"):
                kwargs["config"] = genai_types.EmbedContentConfig(
                    task_type="RETRIEVAL_DOCUMENT"
                )
            resp = client.models.embed_content(**kwargs)
            embeddings = getattr(resp, "embeddings", None) or []
            if len(embeddings) != len(batch):
                raise RuntimeError(
                    f"Expected {len(batch)} embeddings from Gemini, received {len(embeddings)}"
                )
            for chunk, emb in zip(batch, embeddings):
                vals = list(emb.values)
                norm = math.sqrt(sum(v * v for v in vals)) or 1.0
                self._gemini_vectors[chunk.chunk_id] = [v / norm for v in vals]

    def _embed_gemini_query(self, query: str) -> list[float]:
        assert genai is not None
        client = genai.Client(api_key=self.settings.gemini_api_key)
        kwargs: dict[str, Any] = {
            "model": self.settings.gemini_embedding_model,
            "contents": [query],
        }
        if genai_types is not None and hasattr(genai_types, "EmbedContentConfig"):
            kwargs["config"] = genai_types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
        resp = client.models.embed_content(**kwargs)
        vals = list(resp.embeddings[0].values)
        norm = math.sqrt(sum(v * v for v in vals)) or 1.0
        return [v / norm for v in vals]

    def _build_local_index(self) -> None:
        if not self._texts:
            self._local_matrix = None
            self._local_dirty = False
            return

        if _HAS_SKLEARN and np is not None:
            self._tfidf = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                max_features=25000,
                token_pattern=r"(?u)\b[A-Za-z0-9_./:-]{2,}\b",
                lowercase=True,
            )
            tfidf_mat = self._tfidf.fit_transform(self._texts)
            n_samples, n_features = tfidf_mat.shape
            max_rank = min(n_samples - 1, n_features - 1)
            target_dim = min(self.settings.svd_components, max_rank)

            if target_dim >= 2:
                self._svd = TruncatedSVD(n_components=target_dim, random_state=42)
                reduced = self._svd.fit_transform(tfidf_mat)
                self._local_matrix = l2_normalize(reduced, norm="l2", copy=False)
            else:
                self._svd = None
                self._local_matrix = l2_normalize(tfidf_mat, norm="l2", copy=False).toarray()
            self._local_dirty = False
            return

        n_docs = len(self._texts)
        df_counts: dict[str, int] = {}
        doc_tokens: list[list[str]] = []
        for txt in self._texts:
            toks = tokenize_for_bm25(txt)
            doc_tokens.append(toks)
            for ut in set(toks):
                df_counts[ut] = df_counts.get(ut, 0) + 1
        self._py_vocab = {
            t: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for t, df in df_counts.items()
        }
        self._py_doc_vecs = [self._make_py_tfidf_vec(toks) for toks in doc_tokens]
        self._local_dirty = False

    def _make_py_tfidf_vec(self, tokens: list[str]) -> dict[str, float]:
        tf: dict[str, int] = {}
        for t in tokens:
            if t in self._py_vocab:
                tf[t] = tf.get(t, 0) + 1
        raw = {t: (1.0 + math.log(cnt)) * self._py_vocab[t] for t, cnt in tf.items()}
        norm = math.sqrt(sum(v * v for v in raw.values())) or 1.0
        return {t: v / norm for t, v in raw.items()}

    def search(
        self,
        query: str,
        top_n: int,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        if not self._chunk_ids:
            return []

        if self._use_gemini() and len(self._gemini_vectors) == len(self._chunk_ids):
            try:
                q_vec = self._embed_gemini_query(query)
                scored: list[tuple[str, float]] = []
                for cid in self._chunk_ids:
                    if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                        continue
                    d_vec = self._gemini_vectors[cid]
                    sim = sum(a * b for a, b in zip(q_vec, d_vec))
                    if sim > 0.0:
                        scored.append((cid, float(sim)))
                scored.sort(key=lambda kv: (kv[1], kv[0]), reverse=True)
                return scored[:top_n]
            except Exception as exc:
                logger.warning(
                    "Gemini query embedding failed (%s); switching to local TF-IDF/SVD.",
                    exc,
                )
                self._gemini_failed_permanently = True

        if self._local_dirty:
            self._build_local_index()

        if _HAS_SKLEARN and np is not None and self._tfidf is not None and self._local_matrix is not None:
            q_tfidf = self._tfidf.transform([query])
            if self._svd is not None:
                q_proj = self._svd.transform(q_tfidf)
                q_vec_np = l2_normalize(q_proj, norm="l2", copy=False)[0]
            else:
                q_vec_np = l2_normalize(q_tfidf, norm="l2", copy=False).toarray()[0]

            if float(np.linalg.norm(q_vec_np)) == 0.0:
                return []

            sims = self._local_matrix @ q_vec_np
            scored = []
            for idx, cid in enumerate(self._chunk_ids):
                if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                    continue
                s = float(sims[idx])
                if s > 1e-6:
                    scored.append((cid, s))
            scored.sort(key=lambda kv: (kv[1], kv[0]), reverse=True)
            return scored[:top_n]

        q_py = self._make_py_tfidf_vec(tokenize_for_bm25(query))
        if not q_py:
            return []
        scored = []
        for cid, d_py in zip(self._chunk_ids, self._py_doc_vecs):
            if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                continue
            sim = sum(qv * d_py.get(tok, 0.0) for tok, qv in q_py.items())
            if sim > 1e-6:
                scored.append((cid, sim))
        scored.sort(key=lambda kv: (kv[1], kv[0]), reverse=True)
        return scored[:top_n]


class SparseBM25Index:
    """Exact identifier, error-code, and rare-term lexical index backed by `rank-bm25`."""

    def __init__(self) -> None:
        self._chunk_ids: list[str] = []
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: BM25Okapi | None = None

    def rebuild(self, chunks: list[ChunkRecord]) -> None:
        self._chunk_ids = [c.chunk_id for c in chunks]
        self._tokenized_corpus = [
            tokenize_for_bm25(c.contextualized_text) or ["__empty__"] for c in chunks
        ]
        if not self._tokenized_corpus:
            self._bm25 = None
            return

        bm25 = BM25Okapi(self._tokenized_corpus)
        n_docs = bm25.corpus_size
        df_map: dict[str, int] = {}
        for doc_toks in self._tokenized_corpus:
            for ut in set(doc_toks):
                df_map[ut] = df_map.get(ut, 0) + 1
        for term, cur_idf in list(bm25.idf.items()):
            if cur_idf <= 0.0:
                df = df_map.get(term, n_docs)
                bm25.idf[term] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
        self._bm25 = bm25

    def search(
        self,
        query: str,
        top_n: int,
        allowed_chunk_ids: set[str] | None = None,
        use_cached_corpus: bool = True,
        raw_texts: list[str] | None = None,
    ) -> list[tuple[str, float]]:
        if not self._chunk_ids:
            return []
        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []

        bm25_engine = self._bm25
        if not use_cached_corpus and raw_texts:
            # Unoptimized legacy path: rebuilds tokenized BM25 corpus per query instead of reusing cached index
            fresh_tokens = [tokenize_for_bm25(t) or ["__empty__"] for t in raw_texts]
            bm25_engine = BM25Okapi(fresh_tokens)

        if bm25_engine is None:
            return []

        raw_scores = bm25_engine.get_scores(q_tokens)
        scored: list[tuple[str, float]] = []
        for cid, sc in zip(self._chunk_ids, raw_scores):
            if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                continue
            val = float(sc)
            if val > 1e-8:
                scored.append((cid, val))

        scored.sort(key=lambda kv: (kv[1], kv[0]), reverse=True)
        return scored[:top_n]


@dataclass(slots=True)
class HybridSearchOutcome:
    """Structured output of a 3-way RRF + optional Multi-Attribute retrieval run."""

    results: list[RetrievedChunk]
    matched_entities: list[str]
    cypher_traces: list[CypherQueryTrace] = field(default_factory=list)
    embedding_backend: str = ""
    graph_backend: str = ""
    multi_attribute_enabled: bool = False
    dense_ms: float = 0.0
    bm25_ms: float = 0.0
    graph_ms: float = 0.0
    rrf_fusion_ms: float = 0.0
    multi_attribute_ms: float = 0.0
    graph_stats: GraphExpansionStats = field(default_factory=GraphExpansionStats)


class HybridRetriever:
    """Coordinates Dense, BM25, and Multi-hop GraphStore retrieval fused via RRF (`k=60`)."""

    def __init__(
        self,
        settings: EngineSettings | None = None,
        graph_store: GraphStore | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.chunks_by_id: dict[str, ChunkRecord] = {}
        self.doc_to_chunks: dict[str, list[str]] = {}

        self.dense_index = DenseSemanticIndex(self.settings)
        self.bm25_index = SparseBM25Index()
        self.graph_store = graph_store or GraphStore(self.settings)
        # Keep backward-compatible alias `graph_index` pointing to `graph_store`
        self.graph_index = self.graph_store
        self.multi_attr_index = SuperlinkedMultiAttributeIndex(self.settings)

    @property
    def total_documents(self) -> int:
        return len(self.doc_to_chunks)

    @property
    def total_chunks(self) -> int:
        return len(self.chunks_by_id)

    def add_document_chunks(
        self, doc_id: str, chunks: list[ChunkRecord]
    ) -> tuple[list[str], int, int]:
        """Upsert a document's chunks into Dense, BM25, GraphStore, and Multi-Attribute indices.

        Returns `(unique_entities_extracted, triples_extracted_count, new_graph_edges_added)`.
        """
        if doc_id in self.doc_to_chunks:
            for old_cid in self.doc_to_chunks[doc_id]:
                self.chunks_by_id.pop(old_cid, None)

        self.doc_to_chunks[doc_id] = [c.chunk_id for c in chunks]
        doc_entities: dict[str, None] = {}
        triples_count = 0
        edges_added = 0

        for idx, chunk in enumerate(chunks):
            self.chunks_by_id[chunk.chunk_id] = chunk
            is_last = idx == len(chunks) - 1
            summary = self.graph_store.ingest_chunk(chunk, persist=is_last)
            for name in summary.entities:
                doc_entities.setdefault(name, None)
            triples_count += len(summary.triples)
            edges_added += summary.edges_added

        ordered_chunks = list(self.chunks_by_id.values())
        self.dense_index.rebuild(ordered_chunks)
        self.bm25_index.rebuild(ordered_chunks)
        self.multi_attr_index.index_chunks(chunks)

        return list(doc_entities.keys()), triples_count, edges_added

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        rrf_k: int | None = None,
        max_hops: int | None = None,
        doc_ids: list[str] | None = None,
        enable_multi_attribute_scoring: bool | None = None,
        multi_attribute_weights: dict[str, float] | None = None,
        mode: str = "omnigraph",
        tracer: OmniGraphAgentTracer | None = None,
        optimize: bool = True,
    ) -> HybridSearchOutcome:
        """Synchronous 3-way retrieval entrypoint with optional Sentry AI Agent span instrumentation."""
        return self._execute_retrieval(
            query=query,
            top_k=top_k,
            rrf_k=rrf_k,
            max_hops=max_hops,
            doc_ids=doc_ids,
            enable_multi_attribute_scoring=enable_multi_attribute_scoring,
            multi_attribute_weights=multi_attribute_weights,
            mode=mode,
            tracer=tracer,
            optimize=optimize,
        )

    async def retrieve_async(
        self,
        query: str,
        top_k: int | None = None,
        rrf_k: int | None = None,
        max_hops: int | None = None,
        doc_ids: list[str] | None = None,
        enable_multi_attribute_scoring: bool | None = None,
        multi_attribute_weights: dict[str, float] | None = None,
        mode: str = "omnigraph",
        tracer: OmniGraphAgentTracer | None = None,
        optimize: bool = True,
    ) -> HybridSearchOutcome:
        """Async 3-way retrieval using `asyncio.gather` parallel fan-out when `optimize=True`."""
        if not optimize or mode == "naive_vector":
            return self._execute_retrieval(
                query=query,
                top_k=top_k,
                rrf_k=rrf_k,
                max_hops=max_hops,
                doc_ids=doc_ids,
                enable_multi_attribute_scoring=enable_multi_attribute_scoring,
                multi_attribute_weights=multi_attribute_weights,
                mode=mode,
                tracer=tracer,
                optimize=optimize,
            )

        k_results = top_k if top_k is not None else self.settings.default_top_k
        fusion_k = rrf_k if rrf_k is not None else self.settings.rrf_k
        hops = max_hops if max_hops is not None else self.settings.max_graph_hops
        use_multi_attr = (
            enable_multi_attribute_scoring
            if enable_multi_attribute_scoring is not None
            else self.settings.enable_multi_attribute_scoring
        )
        candidate_limit = max(k_results * self.settings.candidate_pool_multiplier, 24)

        allowed_cids: set[str] | None = None
        if doc_ids:
            allowed_cids = set()
            for did in doc_ids:
                allowed_cids.update(self.doc_to_chunks.get(did, []))

        if not self.chunks_by_id or (allowed_cids is not None and not allowed_cids):
            return HybridSearchOutcome(
                results=[],
                matched_entities=[],
                cypher_traces=[],
                embedding_backend=self.dense_index.active_backend,
                graph_backend=self.graph_store.active_backend,
                multi_attribute_enabled=use_multi_attr,
            )

        # Record embedding model token span before parallel fan-out
        emb_model = (
            self.settings.gemini_embedding_model
            if "gemini:" in self.dense_index.active_backend
            else "local-tfidf-svd-128d"
        )
        if tracer is not None:
            with tracer.model_span("gen_ai.embeddings", emb_model) as emb_span:
                q_toks = estimate_tokens(query)
                emb_span.record_token_usage(input_tokens=q_toks, output_tokens=0)
                emb_span.set_attribute(
                    "fallback_mode", "gemini:" not in self.dense_index.active_backend
                )

        from datetime import datetime, timezone

        def run_dense() -> tuple[list[tuple[str, float]], float, float, float, str]:
            iso = datetime.now(timezone.utc).isoformat()
            s0 = time.perf_counter()
            hits = self.dense_index.search(
                query=query, top_n=candidate_limit, allowed_chunk_ids=allowed_cids
            )
            s1 = time.perf_counter()
            return hits, round((s1 - s0) * 1000.0, 3), s0, s1, iso

        def run_bm25() -> tuple[list[tuple[str, float]], float, float, float, str]:
            iso = datetime.now(timezone.utc).isoformat()
            s0 = time.perf_counter()
            hits = self.bm25_index.search(
                query=query,
                top_n=candidate_limit,
                allowed_chunk_ids=allowed_cids,
                use_cached_corpus=True,
            )
            s1 = time.perf_counter()
            return hits, round((s1 - s0) * 1000.0, 3), s0, s1, iso

        def run_graph() -> tuple[
            list[str],
            list[tuple[str, float, int, list[GraphPathEvidence]]],
            list[CypherQueryTrace],
            GraphExpansionStats,
            float,
            float,
            float,
            str,
        ]:
            iso = datetime.now(timezone.utc).isoformat()
            s0 = time.perf_counter()
            ents, hits, traces, gstats = (
                self.graph_store.retrieve_neighborhood_chunks_with_stats(
                    query=query,
                    max_hops=hops,
                    top_n=candidate_limit,
                    allowed_chunk_ids=allowed_cids,
                    prune_high_degree_hubs=True,
                )
            )
            s1 = time.perf_counter()
            return ents, hits, traces, gstats, round((s1 - s0) * 1000.0, 3), s0, s1, iso

        # Parallel fan-out across all 3 retrieval channels via asyncio.gather
        (dense_hits, dense_ms, d_s0, d_s1, d_iso), (
            bm25_hits,
            bm25_ms,
            b_s0,
            b_s1,
            b_iso,
        ), (
            matched_entities,
            graph_hits,
            cypher_traces,
            gstats,
            graph_ms,
            g_s0,
            g_s1,
            g_iso,
        ) = await asyncio.gather(
            asyncio.to_thread(run_dense),
            asyncio.to_thread(run_bm25),
            asyncio.to_thread(run_graph),
        )

        if tracer is not None:
            tracer.record_parallel_tool_span(
                tool_name="dense_vector_retriever",
                start_perf=d_s0,
                end_perf=d_s1,
                started_iso=d_iso,
                attributes={
                    "embedding_model": emb_model,
                    "top_k_cosine_scores": [round(s, 4) for _, s in dense_hits[:3]],
                    "fallback_mode": "gemini:" not in self.dense_index.active_backend,
                    "candidates_matched": len(dense_hits),
                    "parallel_async": True,
                },
            )
            err_toks = [
                t
                for t in tokenize_for_bm25(query)
                if t.startswith("err_") or t.startswith("0x") or any(c.isdigit() for c in t)
            ]
            tracer.record_parallel_tool_span(
                tool_name="bm25_lexical_retriever",
                start_perf=b_s0,
                end_perf=b_s1,
                started_iso=b_iso,
                attributes={
                    "error_code_token_hits": err_toks[:8],
                    "top_k_bm25_scores": [round(s, 4) for _, s in bm25_hits[:3]],
                    "corpus_cache_hit": True,
                    "candidates_matched": len(bm25_hits),
                    "parallel_async": True,
                },
            )
            tracer.record_parallel_tool_span(
                tool_name="knowledge_graph_2hop_expander",
                start_perf=g_s0,
                end_perf=g_s1,
                started_iso=g_iso,
                attributes={
                    "seed_entities": matched_entities,
                    "hop1_triples_traversed": gstats.hop1_triples_traversed,
                    "hop2_triples_traversed": gstats.hop2_triples_traversed,
                    "total_triples_traversed": gstats.hop1_triples_traversed
                    + gstats.hop2_triples_traversed,
                    "high_degree_hubs_pruned": gstats.high_degree_hubs_pruned,
                    "cypher_or_multidigraph_path_count": gstats.paths_discovered,
                    "graph_backend": self.graph_store.active_backend,
                    "parallel_async": True,
                },
            )

        return self._fuse_and_rescore(
            dense_hits=dense_hits,
            bm25_hits=bm25_hits,
            graph_hits=graph_hits,
            matched_entities=matched_entities,
            cypher_traces=cypher_traces,
            gstats=gstats,
            dense_ms=dense_ms,
            bm25_ms=bm25_ms,
            graph_ms=graph_ms,
            fusion_k=fusion_k,
            k_results=k_results,
            candidate_limit=candidate_limit,
            use_multi_attr=use_multi_attr,
            multi_attribute_weights=multi_attribute_weights,
            tracer=tracer,
        )

    def _execute_retrieval(
        self,
        query: str,
        top_k: int | None = None,
        rrf_k: int | None = None,
        max_hops: int | None = None,
        doc_ids: list[str] | None = None,
        enable_multi_attribute_scoring: bool | None = None,
        multi_attribute_weights: dict[str, float] | None = None,
        mode: str = "omnigraph",
        tracer: OmniGraphAgentTracer | None = None,
        optimize: bool = True,
    ) -> HybridSearchOutcome:
        """Execute 3-way retrieval (or dense-only 'naive_vector' baseline), RRF, and optional Multi-Attribute scoring."""
        k_results = top_k if top_k is not None else self.settings.default_top_k
        fusion_k = rrf_k if rrf_k is not None else self.settings.rrf_k
        hops = max_hops if max_hops is not None else self.settings.max_graph_hops
        use_multi_attr = (
            enable_multi_attribute_scoring
            if enable_multi_attribute_scoring is not None
            else self.settings.enable_multi_attribute_scoring
        )
        is_naive = mode == "naive_vector"
        candidate_limit = (
            k_results
            if is_naive
            else max(k_results * self.settings.candidate_pool_multiplier, 24)
        )

        allowed_cids: set[str] | None = None
        if doc_ids:
            allowed_cids = set()
            for did in doc_ids:
                allowed_cids.update(self.doc_to_chunks.get(did, []))

        if not self.chunks_by_id or (allowed_cids is not None and not allowed_cids):
            return HybridSearchOutcome(
                results=[],
                matched_entities=[],
                cypher_traces=[],
                embedding_backend=self.dense_index.active_backend,
                graph_backend="disabled" if is_naive else self.graph_store.active_backend,
                multi_attribute_enabled=use_multi_attr and not is_naive,
            )

        emb_model = (
            self.settings.gemini_embedding_model
            if "gemini:" in self.dense_index.active_backend
            else "local-tfidf-svd-128d"
        )
        if tracer is not None:
            with tracer.model_span("gen_ai.embeddings", emb_model) as emb_span:
                emb_span.record_token_usage(
                    input_tokens=estimate_tokens(query), output_tokens=0
                )
                emb_span.set_attribute(
                    "fallback_mode", "gemini:" not in self.dense_index.active_backend
                )

        # 1. Dense Semantic Retrieval
        t0 = time.perf_counter()
        if tracer is not None:
            with tracer.tool_span("dense_vector_retriever") as d_span:
                dense_hits = self.dense_index.search(
                    query=query, top_n=candidate_limit, allowed_chunk_ids=allowed_cids
                )
                d_span.set_attributes(
                    {
                        "embedding_model": emb_model,
                        "top_k_cosine_scores": [round(s, 4) for _, s in dense_hits[:3]],
                        "fallback_mode": "gemini:" not in self.dense_index.active_backend,
                        "candidates_matched": len(dense_hits),
                    }
                )
        else:
            dense_hits = self.dense_index.search(
                query=query, top_n=candidate_limit, allowed_chunk_ids=allowed_cids
            )
        t1 = time.perf_counter()

        if is_naive:
            fused_naive = self.reciprocal_rank_fusion(
                dense_hits=dense_hits,
                bm25_hits=[],
                graph_hits=[],
                rrf_k=fusion_k,
                top_k=k_results,
            )
            t_end = time.perf_counter()
            return HybridSearchOutcome(
                results=fused_naive,
                matched_entities=[],
                cypher_traces=[],
                embedding_backend=self.dense_index.active_backend,
                graph_backend="disabled (naive_vector)",
                multi_attribute_enabled=False,
                dense_ms=round((t1 - t0) * 1000.0, 3),
                bm25_ms=0.0,
                graph_ms=0.0,
                rrf_fusion_ms=round((t_end - t1) * 1000.0, 3),
                multi_attribute_ms=0.0,
            )

        # 2. Sparse Lexical BM25 Retrieval
        raw_corpus_for_unopt = (
            None
            if optimize
            else [c.contextualized_text for c in self.chunks_by_id.values()]
        )
        if tracer is not None:
            with tracer.tool_span("bm25_lexical_retriever") as b_span:
                bm25_hits = self.bm25_index.search(
                    query=query,
                    top_n=candidate_limit,
                    allowed_chunk_ids=allowed_cids,
                    use_cached_corpus=optimize,
                    raw_texts=raw_corpus_for_unopt,
                )
                err_toks = [
                    t
                    for t in tokenize_for_bm25(query)
                    if t.startswith("err_") or t.startswith("0x") or any(c.isdigit() for c in t)
                ]
                b_span.set_attributes(
                    {
                        "error_code_token_hits": err_toks[:8],
                        "top_k_bm25_scores": [round(s, 4) for _, s in bm25_hits[:3]],
                        "corpus_cache_hit": optimize,
                        "candidates_matched": len(bm25_hits),
                    }
                )
        else:
            bm25_hits = self.bm25_index.search(
                query=query,
                top_n=candidate_limit,
                allowed_chunk_ids=allowed_cids,
                use_cached_corpus=optimize,
                raw_texts=raw_corpus_for_unopt,
            )
        t2 = time.perf_counter()

        # 3. Multi-hop Knowledge Graph Neighborhood Expansion
        if tracer is not None:
            with tracer.tool_span("knowledge_graph_2hop_expander") as g_span:
                matched_entities, graph_hits, cypher_traces, gstats = (
                    self.graph_store.retrieve_neighborhood_chunks_with_stats(
                        query=query,
                        max_hops=hops,
                        top_n=candidate_limit,
                        allowed_chunk_ids=allowed_cids,
                        prune_high_degree_hubs=optimize,
                    )
                )
                g_span.set_attributes(
                    {
                        "seed_entities": matched_entities,
                        "hop1_triples_traversed": gstats.hop1_triples_traversed,
                        "hop2_triples_traversed": gstats.hop2_triples_traversed,
                        "total_triples_traversed": gstats.hop1_triples_traversed
                        + gstats.hop2_triples_traversed,
                        "high_degree_hubs_pruned": gstats.high_degree_hubs_pruned,
                        "cypher_or_multidigraph_path_count": gstats.paths_discovered,
                        "graph_backend": self.graph_store.active_backend,
                        "parallel_async": False,
                    }
                )
        else:
            matched_entities, graph_hits, cypher_traces, gstats = (
                self.graph_store.retrieve_neighborhood_chunks_with_stats(
                    query=query,
                    max_hops=hops,
                    top_n=candidate_limit,
                    allowed_chunk_ids=allowed_cids,
                    prune_high_degree_hubs=optimize,
                )
            )
        t3 = time.perf_counter()

        return self._fuse_and_rescore(
            dense_hits=dense_hits,
            bm25_hits=bm25_hits,
            graph_hits=graph_hits,
            matched_entities=matched_entities,
            cypher_traces=cypher_traces,
            gstats=gstats,
            dense_ms=round((t1 - t0) * 1000.0, 3),
            bm25_ms=round((t2 - t1) * 1000.0, 3),
            graph_ms=round((t3 - t2) * 1000.0, 3),
            fusion_k=fusion_k,
            k_results=k_results,
            candidate_limit=candidate_limit,
            use_multi_attr=use_multi_attr,
            multi_attribute_weights=multi_attribute_weights,
            tracer=tracer,
        )

    def _fuse_and_rescore(
        self,
        dense_hits: list[tuple[str, float]],
        bm25_hits: list[tuple[str, float]],
        graph_hits: list[tuple[str, float, int, list[GraphPathEvidence]]],
        matched_entities: list[str],
        cypher_traces: list[CypherQueryTrace],
        gstats: GraphExpansionStats,
        dense_ms: float,
        bm25_ms: float,
        graph_ms: float,
        fusion_k: int,
        k_results: int,
        candidate_limit: int,
        use_multi_attr: bool,
        multi_attribute_weights: dict[str, float] | None,
        tracer: OmniGraphAgentTracer | None,
    ) -> HybridSearchOutcome:
        t3 = time.perf_counter()
        pool_size = candidate_limit if use_multi_attr else k_results

        if tracer is not None:
            with tracer.tool_span("reciprocal_rank_fusion_superlinked") as rrf_span:
                fused = self.reciprocal_rank_fusion(
                    dense_hits=dense_hits,
                    bm25_hits=bm25_hits,
                    graph_hits=graph_hits,
                    rrf_k=fusion_k,
                    top_k=pool_size,
                )
                t4 = time.perf_counter()
                if use_multi_attr and fused:
                    fused = self.multi_attr_index.rescore_retrieved_chunks(
                        results=fused,
                        chunks_by_id=self.chunks_by_id,
                        custom_weights=multi_attribute_weights,
                        top_k=k_results,
                    )
                t5 = time.perf_counter()
                consensus_3way = sum(
                    1 for c in fused if len(c.attribution.retrievers) == 3
                )
                top_ma = fused[0].attribution.multi_attribute if fused else None
                rrf_span.set_attributes(
                    {
                        "rrf_k": fusion_k,
                        "dense_candidates": len(dense_hits),
                        "bm25_candidates": len(bm25_hits),
                        "graph_candidates": len(graph_hits),
                        "consensus_3way_hits": consensus_3way,
                        "multi_attribute_enabled": use_multi_attr,
                        "top_recency_score": top_ma.recency_score if top_ma else None,
                        "top_authority_score": top_ma.authority_score if top_ma else None,
                    }
                )
        else:
            fused = self.reciprocal_rank_fusion(
                dense_hits=dense_hits,
                bm25_hits=bm25_hits,
                graph_hits=graph_hits,
                rrf_k=fusion_k,
                top_k=pool_size,
            )
            t4 = time.perf_counter()
            if use_multi_attr and fused:
                fused = self.multi_attr_index.rescore_retrieved_chunks(
                    results=fused,
                    chunks_by_id=self.chunks_by_id,
                    custom_weights=multi_attribute_weights,
                    top_k=k_results,
                )
            t5 = time.perf_counter()

        return HybridSearchOutcome(
            results=fused,
            matched_entities=matched_entities,
            cypher_traces=cypher_traces,
            embedding_backend=self.dense_index.active_backend,
            graph_backend=self.graph_store.active_backend,
            multi_attribute_enabled=use_multi_attr,
            dense_ms=dense_ms,
            bm25_ms=bm25_ms,
            graph_ms=graph_ms,
            rrf_fusion_ms=round((t4 - t3) * 1000.0, 3),
            multi_attribute_ms=round((t5 - t4) * 1000.0, 3) if use_multi_attr else 0.0,
            graph_stats=gstats,
        )

    def reciprocal_rank_fusion(
        self,
        dense_hits: list[tuple[str, float]],
        bm25_hits: list[tuple[str, float]],
        graph_hits: list[tuple[str, float, int, list[GraphPathEvidence]]],
        rrf_k: int = 60,
        top_k: int = 8,
    ) -> list[RetrievedChunk]:
        """Fuse three 1-indexed ranked lists via `score = sum(1 / (k + rank))` with `k=60`."""
        rrf_totals: dict[str, float] = {}
        attributions: dict[str, ChunkAttribution] = {}

        def ensure_attr(cid: str) -> ChunkAttribution:
            if cid not in attributions:
                attributions[cid] = ChunkAttribution()
                rrf_totals[cid] = 0.0
            return attributions[cid]

        for rank_idx, (cid, raw_score) in enumerate(dense_hits, start=1):
            if cid not in self.chunks_by_id:
                continue
            contrib = 1.0 / (rrf_k + rank_idx)
            attr = ensure_attr(cid)
            attr.retrievers.append("dense")
            attr.dense = RetrieverModalityScore(
                surfaced=True,
                rank=rank_idx,
                raw_score=round(raw_score, 6),
                rrf_contribution=round(contrib, 8),
            )
            rrf_totals[cid] += contrib

        for rank_idx, (cid, raw_score) in enumerate(bm25_hits, start=1):
            if cid not in self.chunks_by_id:
                continue
            contrib = 1.0 / (rrf_k + rank_idx)
            attr = ensure_attr(cid)
            attr.retrievers.append("bm25")
            attr.bm25 = RetrieverModalityScore(
                surfaced=True,
                rank=rank_idx,
                raw_score=round(raw_score, 6),
                rrf_contribution=round(contrib, 8),
            )
            rrf_totals[cid] += contrib

        for rank_idx, (cid, raw_score, min_hop, paths) in enumerate(graph_hits, start=1):
            if cid not in self.chunks_by_id:
                continue
            contrib = 1.0 / (rrf_k + rank_idx)
            attr = ensure_attr(cid)
            attr.retrievers.append("graph")
            attr.graph = RetrieverModalityScore(
                surfaced=True,
                rank=rank_idx,
                raw_score=round(raw_score, 6),
                rrf_contribution=round(contrib, 8),
            )
            attr.min_graph_hops = min_hop
            attr.graph_paths = paths
            rrf_totals[cid] += contrib

        sorted_cids = sorted(
            rrf_totals.keys(),
            key=lambda cid: (
                round(rrf_totals[cid], 12),
                len(attributions[cid].retrievers),
                attributions[cid].bm25.raw_score or 0.0,
                attributions[cid].dense.raw_score or 0.0,
                cid,
            ),
            reverse=True,
        )[:top_k]

        results: list[RetrievedChunk] = []
        for final_rank, cid in enumerate(sorted_cids, start=1):
            chunk = self.chunks_by_id[cid]
            score_val = round(rrf_totals[cid], 8)
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    doc_type=chunk.doc_type,
                    text=chunk.text,
                    parent_headers=chunk.parent_headers,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    ingested_at=chunk.ingested_at,
                    source_timestamp=chunk.source_timestamp,
                    metadata=chunk.metadata,
                    rrf_score=score_val,
                    final_score=score_val,
                    final_rank=final_rank,
                    attribution=attributions[cid],
                )
            )
        return results
