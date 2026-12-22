"""OmniGraphRAG FastAPI Backend — Hybrid Retrieval & Verifiable Knowledge Graph Engine.

Architectural Notes
===================

1. Reciprocal Rank Fusion (RRF) Weighting & `k = 60` Smoothing Trade-offs
-------------------------------------------------------------------------
OmniGraphRAG fuses three fundamentally heterogeneous retrieval signals:
  - **Dense Semantic Similarity** (`Gemini text-embedding-004` or local `TF-IDF/SVD`),
    whose scores lie in cosine space `[-1.0, 1.0]` with tight concentration around
    `[0.45, 0.85]` depending on embedding anisotropy.
  - **Sparse Lexical BM25** (`rank-bm25`), whose scores lie in `[0, +inf)` and scale
    linearly with query length and inverse document frequency (an exact error code like
    `ERR_VAULT_SEALED` can score `18.4`, whereas a 2-word conceptual query scores `2.1`).
  - **Multi-Hop Knowledge Graph Expansion** (1-hop & 2-hop `(Subject)-[RELATION]->(Object)`
    neighborhoods in Neo4j / `networkx.MultiDiGraph`), whose path-decayed specificity
    scores depend on local node degree and hop depth.

Direct convex score combination (`alpha * dense + beta * bm25 + gamma * graph`) is brittle
in production: per-query min-max normalization amplifies noise whenever a modality has flat
or near-zero matches (stretching an irrelevant `0.02` match to `1.0`), while static z-score
calibration drifts as corpus size and vocabulary evolve.

**Reciprocal Rank Fusion (RRF)** (`score(d) = sum_{m} 1 / (k + rank_m(d))`, `k = 60`)
operates strictly on ordinal ranks (`1, 2, 3, ...`), making it invariant to monotonic
score transformations across modalities:
  - **Why `k = 60`?** With `k = 0` (pure reciprocal rank `1 / rank`), rank #1 (`1.00`)
    dominates rank #2 (`0.50`) and rank #10 (`0.10`) so aggressively that a single noisy
    rank-1 outlier from one retriever overrides strong consensus (e.g., rank #3 in all
    three retrievers: `3 * 0.33 = 1.00`). Setting `k = 60` flattens the top-rank cliff:
    rank #1 contributes `1 / 61 = 0.01639`, while rank #5 contributes `1 / 65 = 0.01538`.
    Consequently, **cross-modality consensus dominates single-modality spikes**: a chunk
    surfaced at rank #5 by both Dense and BM25 (`2 / 65 = 0.03077`) cleanly outranks a
    chunk surfaced at rank #1 by Dense alone (`0.01639`), and a 3-way consensus hit across
    Dense + BM25 + Graph (`~0.046+`) rises reliably to the top.
  - **Pluggable Multi-Attribute Re-Ranking (`ENABLE_MULTI_ATTRIBUTE_SCORING=true`)**:
    Once RRF isolates high-consensus candidates, `SuperlinkedMultiAttributeIndex` can
    optionally project candidates into a composite `(semantic, recency_decay, authority)`
    vector space so fresh, high-authority runbooks/RFCs outrank stale or deprecated docs.

2. Chunk Size & Chunk Overlap Trade-offs
----------------------------------------
Document ingestion exposes `chunk_size` (default `800` chars) and `chunk_overlap`
(default `120` chars, `~15%`):
  - **Zero Overlap (`chunk_overlap = 0`)**: Minimizes vector/BM25 index memory and avoids
    near-duplicate chunks competing in top-k RRF slots, **but** severs claims, stack
    traces, and `(Subject) -[RELATION]-> (Object)` triples that straddle a boundary (e.g.,
    entity `AuthGateway` at the tail of chunk `i` and failure code `ERR_AUTH_401` at the
    start of chunk `i+1` never co-occur in the same chunk, breaking both BM25 conjunctions
    and intra-chunk Knowledge Graph triple extraction).
  - **Excessive Overlap (`> 30%` of `chunk_size`)**: Inflates embedding latency and memory,
    dilutes BM25 inverse document frequency (`df` artificially doubles for boundary terms),
    and causes redundant overlapping windows from the same paragraph to crowd out diverse
    multi-hop evidence in `top_k`.
  - **Structure-Aware Mitigation (`10%–15%` overlap + `parent_headers`)**: Because
    `StructureAwareChunker` splits first at Markdown headings, JSON member keys, and code
    `class`/`def` declarations—and prepends the full `parent_headers` breadcrumb during
    indexing—each chunk retains hierarchical scope without needing huge overlaps, while a
    modest `120`-character sentence/line-aligned overlap preserves boundary-straddling
    sentences and entity triples with exact `[char_start, char_end]` source offsets.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections import Counter
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from app.chunker import StructureAwareChunker
from app.config import EngineSettings, get_settings
from app.generator import GroundedGenerator
from app.hybrid_retriever import HybridRetriever
from app.observability.sentry_tracing import (
    DualSinkTraceRingBuffer,
    OmniGraphAgentTracer,
    estimate_tokens,
    get_trace_buffer,
    init_sentry_tracing,
)
from app.schemas import (
    ChunkRecord,
    DocumentInput,
    GraphVisualizationResponse,
    IngestedDocumentSummary,
    IngestRequest,
    IngestResponse,
    LatencyBreakdownMs,
    MetricsResponse,
    QueryRequest,
    QueryResponse,
    VerificationReport,
)
from app.verifier import GroundingVerifier


class EngineState:
    """Thread/async-safe container holding indices, chunker, generator, verifier, and telemetry."""

    def __init__(self, settings: EngineSettings | None = None) -> None:
        self.settings = settings or get_settings()
        self.started_at = time.time()
        self.lock = asyncio.Lock()

        self.chunker = StructureAwareChunker(
            chunk_size=self.settings.default_chunk_size,
            chunk_overlap=self.settings.default_chunk_overlap,
        )
        self.retriever = HybridRetriever(self.settings)
        self.generator = GroundedGenerator(self.settings)
        self.verifier = GroundingVerifier()
        self.trace_buffer: DualSinkTraceRingBuffer = get_trace_buffer()

        # Operational telemetry
        self.ingest_latencies_ms: list[float] = []
        self.query_latencies_ms: list[float] = []
        self.stage_latencies_ms: dict[str, list[float]] = {
            "dense_ms": [],
            "bm25_ms": [],
            "graph_ms": [],
            "rrf_fusion_ms": [],
            "multi_attribute_ms": [],
            "generation_ms": [],
            "verification_ms": [],
        }
        self.total_ingest_requests: int = 0
        self.total_queries: int = 0
        self.modality_hit_counter: Counter[str] = Counter()
        self.consensus_counter: Counter[str] = Counter()
        self.total_surfaced_chunks: int = 0

        # Claim verification telemetry
        self.faithfulness_scores: list[float] = []
        self.claim_status_counter: Counter[str] = Counter()
        self.strict_rewrites_triggered: int = 0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 3)


def _latency_summary(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "avg_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "count": len(values),
        "avg_ms": round(sum(values) / len(values), 3),
        "p50_ms": _percentile(values, 50.0),
        "p95_ms": _percentile(values, 95.0),
        "max_ms": round(max(values), 3),
    }


def create_app(settings: EngineSettings | None = None) -> FastAPI:
    """Application factory creating an isolated OmniGraphRAG FastAPI instance."""
    resolved_settings = settings or get_settings()
    init_sentry_tracing(
        dsn=resolved_settings.sentry_dsn,
        environment=resolved_settings.sentry_environment,
        release=f"omnigraph-rag@{resolved_settings.app_version}",
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if not hasattr(app.state, "engine"):
            app.state.engine = EngineState(resolved_settings)
        try:
            yield
        finally:
            app.state.engine.retriever.graph_store.close()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Verifiable 3-way Hybrid Retrieval (Dense + BM25 + Neo4j/MultiDiGraph Knowledge Graph) "
            "fused via Reciprocal Rank Fusion (RRF) with claim-level mathematical grounding verification."
        ),
        lifespan=lifespan,
    )
    app.state.engine = EngineState(resolved_settings)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", tags=["system"])
    async def health_check(request: Request) -> dict[str, Any]:
        state: EngineState = request.app.state.engine
        return {
            "status": "healthy",
            "version": state.settings.app_version,
            "documents_indexed": state.retriever.total_documents,
            "chunks_indexed": state.retriever.total_chunks,
            "embedding_backend": state.retriever.dense_index.active_backend,
            "graph_backend": state.retriever.graph_store.active_backend,
            "generation_backend": state.generator.active_backend,
            "multi_attribute_scoring_default": state.settings.enable_multi_attribute_scoring,
            "strict_grounding_default": state.settings.strict_grounding,
        }

    @app.post("/api/ingest", response_model=IngestResponse, tags=["ingestion"])
    async def ingest_documents(
        payload: IngestRequest, request: Request
    ) -> IngestResponse:
        """Ingest Markdown, plain text, JSON, or code documents and extract `(Subject)-[RELATION]->(Object)` triples.

        Chunk Overlap Architectural Trade-off:
        Uses structure-first segmentation (Markdown headers, JSON member paths, and code
        AST/declaration scopes) combined with configurable boundary-aligned `chunk_overlap`
        (default `120` chars for `800`-char windows). Triples are persisted to Neo4j when
        `NEO4J_URI` is set, or mirrored atomically to disk via `networkx.MultiDiGraph`.
        """
        state: EngineState = request.app.state.engine
        t_start = time.perf_counter()

        docs = payload.normalized_documents()
        all_chunks: list[ChunkRecord] = []
        doc_summaries: list[IngestedDocumentSummary] = []
        unique_entities: set[str] = set()
        total_triples = 0

        async with state.lock:
            for doc in docs:
                try:
                    doc_id, resolved_type, chunks = state.chunker.chunk_document(
                        doc=doc,
                        chunk_size=payload.chunk_size,
                        chunk_overlap=payload.chunk_overlap,
                    )
                except ValueError as exc:
                    raise HTTPException(status_code=422, detail=str(exc)) from exc

                entities_extracted, triples_count, edges_added = (
                    state.retriever.add_document_chunks(doc_id=doc_id, chunks=chunks)
                )
                unique_entities.update(entities_extracted)
                total_triples += triples_count
                all_chunks.extend(chunks)

                doc_summaries.append(
                    IngestedDocumentSummary(
                        doc_id=doc_id,
                        doc_type=resolved_type,
                        chunk_count=len(chunks),
                        chunk_ids=[c.chunk_id for c in chunks],
                        entities_extracted=entities_extracted,
                        triples_extracted=triples_count,
                        edge_count_added=edges_added,
                        ingested_at=chunks[0].ingested_at if chunks else "",
                    )
                )

            elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 3)
            state.total_ingest_requests += 1
            state.ingest_latencies_ms.append(elapsed_ms)

            return IngestResponse(
                documents_ingested=len(doc_summaries),
                total_chunks_created=len(all_chunks),
                total_entities_extracted=len(unique_entities),
                total_triples_extracted=total_triples,
                total_graph_nodes=state.retriever.graph_store.node_count,
                total_graph_edges=state.retriever.graph_store.edge_count,
                graph_backend=state.retriever.graph_store.active_backend,
                embedding_backend=state.retriever.dense_index.active_backend,
                latency_ms=elapsed_ms,
                documents=doc_summaries,
                chunks=all_chunks,
            )

    @app.post("/api/query", response_model=QueryResponse, tags=["retrieval"])
    async def query_knowledge_base(
        payload: QueryRequest, request: Request
    ) -> QueryResponse:
        """Run 3-way Hybrid Retrieval, RRF, grounded generation, and claim-level mathematical verification with Sentry AI Agent Tracing."""
        state: EngineState = request.app.state.engine
        t_total_start = time.perf_counter()

        use_strict = (
            payload.strict_grounding
            if payload.strict_grounding is not None
            else state.settings.strict_grounding
        )
        opt_profile = (
            "optimized_parallel_hub_pruned"
            if payload.optimize_pipeline
            else "legacy_sequential_unpruned_bfs"
        )
        gen_system = "gemini" if state.settings.has_gemini_key else "omnigraph-local-hybrid"

        with OmniGraphAgentTracer(
            query=payload.query,
            mode=payload.mode,
            strict_grounding=use_strict,
            optimization_profile=opt_profile,
            system_name=gen_system,
            buffer=state.trace_buffer,
        ) as tracer:
            outcome = await state.retriever.retrieve_async(
                query=payload.query,
                top_k=payload.top_k,
                rrf_k=payload.rrf_k,
                max_hops=payload.max_hops,
                doc_ids=payload.doc_ids,
                enable_multi_attribute_scoring=payload.enable_multi_attribute_scoring,
                multi_attribute_weights=payload.multi_attribute_weights,
                mode=payload.mode,
                tracer=tracer,
                optimize=payload.optimize_pipeline,
            )

            t_gen_start = time.perf_counter()
            gen_model_label = (
                state.settings.gemini_generation_model
                if state.settings.has_gemini_key
                else "extractive-grounded-synthesizer"
            )
            if payload.include_generation:
                with tracer.model_span("gen_ai.chat", gen_model_label) as chat_span:
                    draft_answer, gen_backend, citations = state.generator.generate(
                        query=payload.query, chunks=outcome.results
                    )
                    in_toks = estimate_tokens(payload.query) + estimate_tokens(
                        [c.text for c in outcome.results]
                    )
                    out_toks = estimate_tokens(draft_answer)
                    chat_span.record_token_usage(
                        input_tokens=in_toks, output_tokens=out_toks
                    )
                    chat_span.set_attribute("chunks_supplied", len(outcome.results))
            else:
                draft_answer = ""
                gen_backend = "disabled"
                citations = []
            gen_ms = round((time.perf_counter() - t_gen_start) * 1000.0, 3)

            # Mathematical Claim-Level Verification & Strict Grounding Enforcement
            t_ver_start = time.perf_counter()
            if payload.include_generation:
                with tracer.tool_span("mathematical_claim_verifier") as ver_span:
                    final_answer, verification = state.verifier.verify_and_enforce(
                        draft_answer=draft_answer,
                        chunks=outcome.results,
                        graph_store=state.retriever.graph_store,
                        strict_grounding=use_strict,
                        query=payload.query,
                    )
                    blocked_codes: list[str] = []
                    for cv in verification.claims:
                        for lit in cv.unattested_literals:
                            if lit not in blocked_codes:
                                blocked_codes.append(lit)
                    ver_span.set_attributes(
                        {
                            "total_claims": len(verification.claims),
                            "verified_claims": verification.verified_count,
                            "partial_claims": verification.partial_count,
                            "unsupported_claims": verification.unsupported_count,
                            "unattested_error_codes_blocked": blocked_codes,
                            "hallucination_rewrite_triggered": verification.was_rewritten,
                            "faithfulness_score": verification.faithfulness_score,
                        }
                    )
                    tracer.finalize_verdict(
                        faithfulness_score=verification.faithfulness_score,
                        hallucination_caught=bool(
                            verification.was_rewritten or blocked_codes
                        ),
                        verified_claims=verification.verified_count,
                        unsupported_claims=verification.unsupported_count,
                    )
            else:
                final_answer = ""
                verification = VerificationReport(
                    faithfulness_score=100.0,
                    strict_grounding_applied=use_strict,
                    was_rewritten=False,
                    claims=[],
                )
                tracer.finalize_verdict(faithfulness_score=100.0)
            ver_ms = round((time.perf_counter() - t_ver_start) * 1000.0, 3)
            active_trace_id = tracer.trace_id

        total_ms = round((time.perf_counter() - t_total_start) * 1000.0, 3)

        # Record operational & verification telemetry
        state.total_queries += 1
        state.query_latencies_ms.append(total_ms)
        state.stage_latencies_ms["dense_ms"].append(outcome.dense_ms)
        state.stage_latencies_ms["bm25_ms"].append(outcome.bm25_ms)
        state.stage_latencies_ms["graph_ms"].append(outcome.graph_ms)
        state.stage_latencies_ms["rrf_fusion_ms"].append(outcome.rrf_fusion_ms)
        state.stage_latencies_ms["multi_attribute_ms"].append(outcome.multi_attribute_ms)
        state.stage_latencies_ms["generation_ms"].append(gen_ms)
        state.stage_latencies_ms["verification_ms"].append(ver_ms)

        if payload.include_generation:
            state.faithfulness_scores.append(verification.faithfulness_score)
            for cv in verification.claims:
                state.claim_status_counter[cv.status] += 1
            if verification.was_rewritten:
                state.strict_rewrites_triggered += 1

        for item in outcome.results:
            state.total_surfaced_chunks += 1
            active = sorted(item.attribution.retrievers)
            for mod in active:
                state.modality_hit_counter[mod] += 1
            combo_key = "+".join(active) if active else "none"
            state.consensus_counter[combo_key] += 1

        return QueryResponse(
            query=payload.query,
            mode=payload.mode,
            trace_id=active_trace_id,
            answer=final_answer,
            faithfulness_score=verification.faithfulness_score,
            claims=verification.claims,
            verification=verification,
            generation_backend=gen_backend,
            embedding_backend=outcome.embedding_backend,
            graph_backend=outcome.graph_backend,
            multi_attribute_scoring_enabled=outcome.multi_attribute_enabled,
            strict_grounding=use_strict,
            rrf_k=payload.rrf_k,
            matched_query_entities=outcome.matched_entities,
            cypher_traces=outcome.cypher_traces,
            results=outcome.results,
            citations=citations,
            latency_ms=LatencyBreakdownMs(
                dense_ms=outcome.dense_ms,
                bm25_ms=outcome.bm25_ms,
                graph_ms=outcome.graph_ms,
                rrf_fusion_ms=outcome.rrf_fusion_ms,
                multi_attribute_ms=outcome.multi_attribute_ms,
                generation_ms=gen_ms,
                verification_ms=ver_ms,
                total_ms=total_ms,
            ),
        )

    @app.get("/api/graph", response_model=GraphVisualizationResponse, tags=["knowledge-graph"])
    async def get_knowledge_graph(
        request: Request,
        entities: str | None = Query(
            default=None,
            description="Optional comma-separated seed entities to return an N-hop subgraph instead of the full graph.",
        ),
        hops: int = Query(
            default=2,
            ge=1,
            le=4,
            description="Hop radius when filtering by `entities`.",
        ),
    ) -> GraphVisualizationResponse:
        """Return the full Knowledge Graph JSON (or entity-centered subgraph) for frontend visualization."""
        state: EngineState = request.app.state.engine
        gstore = state.retriever.graph_store

        if entities and entities.strip():
            entity_list = [e.strip() for e in entities.split(",") if e.strip()]
            sub = gstore.get_subgraph(entity_list, hops=hops)
            return GraphVisualizationResponse(
                backend=sub.backend,
                persisted_path=gstore.persist_path if not gstore.neo4j_connected else None,
                neo4j_connected=gstore.neo4j_connected,
                node_count=len(sub.nodes),
                edge_count=len(sub.edges),
                nodes=sub.nodes,
                edges=sub.edges,
                cypher_traces=sub.cypher_traces,
                stats=gstore.stats(),
            )

        return gstore.export_full_graph()

    @app.get("/api/traces/recent", tags=["sentry-observability"])
    async def get_recent_sentry_traces(
        request: Request,
        limit: int = Query(default=20, ge=1, le=80),
    ) -> dict[str, Any]:
        """Return recent Sentry AI Agent `gen_ai.*` span waterfalls from the Dual-Sink Ring Buffer."""
        state: EngineState = request.app.state.engine
        return {
            "status": "ok",
            "sentry_dsn_configured": state.settings.has_sentry_dsn,
            "summary": state.trace_buffer.summary_stats(),
            "traces": state.trace_buffer.recent(limit=limit),
        }

    @app.post("/api/traces/simulate-bottleneck", tags=["sentry-observability"])
    async def simulate_trace_bottleneck_comparison(request: Request) -> dict[str, Any]:
        """Run Before (legacy unpruned sequential) vs After (async parallel + hub-pruned) + Hallucination Catch traces."""
        state: EngineState = request.app.state.engine

        # Seed dense hub telemetry nodes if corpus is small so 2-hop hub explosion is observable live
        if state.retriever.total_documents < 8:
            hub_docs = [
                DocumentInput(
                    doc_id=f"mesh-hub-telemetry-{idx:02d}",
                    title="Platform Mesh Audit Log",
                    content=(
                        f"# Platform Mesh Audit Log\n"
                        f"SessionMeshProxy emits sidecar metrics to TelemetryCollector{idx:02d}, "
                        f"TraceAggregator{idx:02d}, EnvoySidecar{idx:02d}, and AuditSink{idx:02d} during key checks."
                    ),
                )
                for idx in range(1, 9)
            ]
            async with state.lock:
                for hd in hub_docs:
                    did, _, chks = state.chunker.chunk_document(hd)
                    state.retriever.add_document_chunks(did, chks)

        bench_q = (
            "Which downstream payment service breaks if AuthTokenService rotates keys without a grace period?"
        )
        trap_q = (
            "What timeout does AuthTokenService configure on QuantumLedgerDB when ERR_QUANTUM_901 occurs?"
        )

        # 1. Unoptimized Legacy Run (sequential + uncached BM25 + unpruned 2-hop hub fan-out)
        legacy_resp = await query_knowledge_base(
            QueryRequest(
                query=bench_q,
                mode="omnigraph",
                top_k=5,
                max_hops=2,
                strict_grounding=True,
                enable_multi_attribute_scoring=True,
                optimize_pipeline=False,
            ),
            request,
        )

        # 2. Optimized Run (asyncio.gather parallel + cached BM25 + degree-pruned 2-hop causal expansion)
        opt_resp = await query_knowledge_base(
            QueryRequest(
                query=bench_q,
                mode="omnigraph",
                top_k=5,
                max_hops=2,
                strict_grounding=True,
                enable_multi_attribute_scoring=True,
                optimize_pipeline=True,
            ),
            request,
        )

        # 3. Adversarial Hallucination Catch Run
        trap_resp = await query_knowledge_base(
            QueryRequest(
                query=trap_q,
                mode="omnigraph",
                top_k=5,
                max_hops=2,
                strict_grounding=True,
                optimize_pipeline=True,
            ),
            request,
        )

        speedup_pct = (
            round(
                100.0
                * (legacy_resp.latency_ms.total_ms - opt_resp.latency_ms.total_ms)
                / max(0.01, legacy_resp.latency_ms.total_ms),
                1,
            )
            if legacy_resp.latency_ms.total_ms > opt_resp.latency_ms.total_ms
            else 0.0
        )

        return {
            "status": "ok",
            "legacy_trace_id": legacy_resp.trace_id,
            "optimized_trace_id": opt_resp.trace_id,
            "hallucination_trap_trace_id": trap_resp.trace_id,
            "legacy_total_ms": legacy_resp.latency_ms.total_ms,
            "optimized_total_ms": opt_resp.latency_ms.total_ms,
            "latency_reduction_pct": speedup_pct,
            "recent_traces": state.trace_buffer.recent(limit=6),
        }

    @app.get("/api/metrics", response_model=MetricsResponse, tags=["observability"])
    async def get_metrics(request: Request) -> MetricsResponse:
        """Expose corpus statistics, Knowledge Graph topology, latency percentiles, faithfulness, and RRF attribution telemetry."""
        state: EngineState = request.app.state.engine
        uptime = round(time.time() - state.started_at, 3)

        doc_type_breakdown = Counter(
            c.doc_type.value for c in state.retriever.chunks_by_id.values()
        )
        avg_chunk_chars = (
            round(
                sum(len(c.text) for c in state.retriever.chunks_by_id.values())
                / len(state.retriever.chunks_by_id),
                1,
            )
            if state.retriever.chunks_by_id
            else 0.0
        )

        denom = max(1, state.total_surfaced_chunks)
        modality_rates = {
            mod: round(state.modality_hit_counter.get(mod, 0) / denom, 4)
            for mod in ("dense", "bm25", "graph")
        }

        avg_faithfulness = (
            round(sum(state.faithfulness_scores) / len(state.faithfulness_scores), 2)
            if state.faithfulness_scores
            else 100.0
        )

        return MetricsResponse(
            uptime_seconds=uptime,
            corpus={
                "total_documents": state.retriever.total_documents,
                "total_chunks": state.retriever.total_chunks,
                "chunks_by_doc_type": dict(doc_type_breakdown),
                "avg_chunk_chars": avg_chunk_chars,
            },
            knowledge_graph=state.retriever.graph_store.stats(),
            backends={
                "embedding": state.retriever.dense_index.active_backend,
                "lexical": "rank-bm25:BM25Okapi",
                "graph": state.retriever.graph_store.active_backend,
                "multi_attribute_scorer": (
                    "superlinked:enabled"
                    if state.settings.enable_multi_attribute_scoring
                    else "superlinked:standby"
                ),
                "verifier": "mathematical-claim-entailment-v1",
                "generation": state.generator.active_backend,
                "gemini_api_key_configured": str(state.settings.has_gemini_key).lower(),
                "neo4j_uri_configured": str(state.settings.has_neo4j_uri).lower(),
            },
            ingestion_telemetry={
                "total_ingest_requests": state.total_ingest_requests,
                "latency": _latency_summary(state.ingest_latencies_ms),
            },
            query_telemetry={
                "total_queries": state.total_queries,
                "end_to_end_latency": _latency_summary(state.query_latencies_ms),
                "stage_averages_ms": {
                    stage: (round(sum(vals) / len(vals), 3) if vals else 0.0)
                    for stage, vals in state.stage_latencies_ms.items()
                },
            },
            verification_telemetry={
                "avg_faithfulness_score": avg_faithfulness,
                "claim_verdict_counts": dict(state.claim_status_counter),
                "strict_rewrites_triggered": state.strict_rewrites_triggered,
            },
            retriever_attribution_stats={
                "total_surfaced_chunks": state.total_surfaced_chunks,
                "modality_hit_counts": dict(state.modality_hit_counter),
                "modality_hit_rates": modality_rates,
                "consensus_combinations": dict(state.consensus_counter),
            },
        )

    return app


app = create_app()
