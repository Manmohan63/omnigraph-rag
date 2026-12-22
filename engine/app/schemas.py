"""Pydantic v2 domain models and API schemas for OmniGraphRAG."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DocumentType(str, Enum):
    """Supported ingestion formats for structure-aware chunking."""

    AUTO = "auto"
    MARKDOWN = "markdown"
    TEXT = "text"
    JSON = "json"
    CODE = "code"


class ChunkRecord(BaseModel):
    """Canonical representation of an ingested, offset-verifiable document chunk."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(..., description="Deterministic unique identifier for the chunk.")
    doc_id: str = Field(..., description="Identifier of the parent source document.")
    chunk_index: int = Field(..., ge=0, description="Zero-based sequential index in document.")
    doc_type: DocumentType = Field(..., description="Resolved structural document type.")
    text: str = Field(..., description="Exact verbatim substring from raw document.")
    parent_headers: list[str] = Field(
        default_factory=list,
        description="Ordered hierarchy of enclosing section headers, JSON keys, or code scopes.",
    )
    char_start: int = Field(
        ..., ge=0, description="Inclusive start character offset in the original document."
    )
    char_end: int = Field(
        ..., ge=0, description="Exclusive end character offset in the original document."
    )
    ingested_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(),
        description="ISO-8601 UTC timestamp when the chunk was created.",
    )
    source_timestamp: str | None = Field(
        default=None,
        description="Optional upstream document creation/modification timestamp from metadata.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary document- and chunk-level metadata.",
    )

    @property
    def contextualized_text(self) -> str:
        """Header-prefixed text used for dense and sparse indexing."""
        if self.parent_headers:
            breadcrumb = " > ".join(self.parent_headers)
            return f"[{breadcrumb}]\n{self.text}"
        return self.text


class KnowledgeTriple(BaseModel):
    """Directed `(Subject Entity) -[RELATION]-> (Object Entity)` knowledge graph triple."""

    subject: str = Field(..., description="Surface name of subject entity.")
    subject_id: str = Field(..., description="Canonical ID of subject entity.")
    subject_type: str = Field(default="CONCEPT", description="Entity category of subject.")
    relation: str = Field(
        ..., description="Normalized uppercase relation predicate (e.g., DEPENDS_ON, CALLS)."
    )
    object: str = Field(..., description="Surface name of object entity.")
    object_id: str = Field(..., description="Canonical ID of object entity.")
    object_type: str = Field(default="CONCEPT", description="Entity category of object.")
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    chunk_id: str | None = Field(default=None)
    doc_id: str | None = Field(default=None)
    extractor: Literal["gemini", "deterministic"] = "deterministic"


class GraphNodePayload(BaseModel):
    """Frontend-ready node representation for `/api/graph` and `get_subgraph`."""

    id: str = Field(..., description="Canonical entity ID.")
    label: str = Field(..., description="Human-readable entity display label.")
    entity_type: str = Field(..., description="Entity semantic category.")
    mention_count: int = Field(default=1, ge=1)
    chunk_ids: list[str] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    degree: int = Field(default=0, ge=0)


class GraphEdgePayload(BaseModel):
    """Frontend-ready directed edge representation `(source) -[relation]-> (target)`."""

    id: str = Field(..., description="Deterministic edge identifier.")
    source: str = Field(..., description="Subject entity canonical ID.")
    source_label: str = Field(..., description="Subject entity display label.")
    target: str = Field(..., description="Object entity canonical ID.")
    target_label: str = Field(..., description="Object entity display label.")
    relation: str = Field(..., description="Directed relation type.")
    weight: float = Field(default=1.0)
    confidence: float = Field(default=0.85)
    chunk_ids: list[str] = Field(default_factory=list)
    doc_ids: list[str] = Field(default_factory=list)
    extractor: str = Field(default="deterministic")


class CypherQueryTrace(BaseModel):
    """Executable/verifiable Cypher query trace emitted during ingestion or traversal."""

    operation: str = Field(..., description="Graph operation (e.g., subgraph_expansion, upsert_triple).")
    cypher: str = Field(..., description="Parameterized Neo4j Cypher statement.")
    parameters: dict[str, Any] = Field(default_factory=dict)
    executed_on: Literal["neo4j", "networkx_mirror"] = Field(
        ..., description="Backend that executed or simulated this Cypher traversal."
    )
    elapsed_ms: float = Field(default=0.0, ge=0.0)


class SubgraphResult(BaseModel):
    """Return payload for `GraphStore.get_subgraph(query_entities, hops=2)`."""

    seed_entities: list[str] = Field(default_factory=list)
    hops: int = Field(default=2, ge=1)
    backend: str
    nodes: list[GraphNodePayload] = Field(default_factory=list)
    edges: list[GraphEdgePayload] = Field(default_factory=list)
    cypher_traces: list[CypherQueryTrace] = Field(default_factory=list)


class GraphVisualizationResponse(BaseModel):
    """Response body for `GET /api/graph`."""

    status: Literal["ok"] = "ok"
    backend: str
    persisted_path: str | None = None
    neo4j_connected: bool = False
    node_count: int
    edge_count: int
    nodes: list[GraphNodePayload]
    edges: list[GraphEdgePayload]
    cypher_traces: list[CypherQueryTrace] = Field(default_factory=list)
    stats: dict[str, Any] = Field(default_factory=dict)


class EntityNode(BaseModel):
    """Knowledge graph entity extracted from one or more chunks."""

    entity_id: str = Field(..., description="Normalized canonical identifier for the entity.")
    name: str = Field(..., description="Human-readable surface form of the entity.")
    entity_type: str = Field(
        ...,
        description="Semantic category (ERROR_CODE, IDENTIFIER, ENDPOINT, COMPONENT, SECTION, CONCEPT).",
    )
    chunk_ids: list[str] = Field(
        default_factory=list, description="Chunk IDs mentioning this entity."
    )
    doc_ids: list[str] = Field(
        default_factory=list, description="Document IDs mentioning this entity."
    )
    mention_count: int = Field(default=1, ge=1)


class GraphPathEvidence(BaseModel):
    """Explainable 0-hop, 1-hop, or 2-hop graph path connecting query to chunk."""

    seed_entity: str = Field(..., description="Query-matched starting entity.")
    target_entity: str = Field(..., description="Entity present in the retrieved chunk.")
    hop_distance: int = Field(..., ge=0, le=2, description="Number of graph hops (0, 1, or 2).")
    path: list[str] = Field(
        ..., description="Ordered sequence of entity names along the traversal path."
    )
    relations: list[str] = Field(
        default_factory=list, description="Edge relation types traversed along the path."
    )


class RetrieverModalityScore(BaseModel):
    """Rank and score details for a single retrieval modality."""

    surfaced: bool = Field(
        default=False, description="True if this retriever surfaced the chunk."
    )
    rank: int | None = Field(
        default=None, ge=1, description="1-based rank in this retriever's ranked list."
    )
    raw_score: float | None = Field(
        default=None, description="Modality-native similarity, BM25, or graph score."
    )
    rrf_contribution: float = Field(
        default=0.0, ge=0.0, description="Contribution 1 / (k + rank) added to fused RRF score."
    )


class MultiAttributeBreakdown(BaseModel):
    """Per-chunk breakdown emitted by `SuperlinkedMultiAttributeScorer` when enabled."""

    enabled: bool = False
    semantic_score: float = 0.0
    recency_score: float = 0.0
    authority_score: float = 0.0
    composite_score: float = 0.0
    weights: dict[str, float] = Field(default_factory=dict)


class ChunkAttribution(BaseModel):
    """Full provenance showing which retrievers surfaced a chunk and why."""

    retrievers: list[Literal["dense", "bm25", "graph"]] = Field(
        default_factory=list,
        description="Names of retrieval channels that independently surfaced this chunk.",
    )
    dense: RetrieverModalityScore = Field(default_factory=RetrieverModalityScore)
    bm25: RetrieverModalityScore = Field(default_factory=RetrieverModalityScore)
    graph: RetrieverModalityScore = Field(default_factory=RetrieverModalityScore)
    min_graph_hops: int | None = Field(
        default=None,
        description="Shortest entity hop distance (0=direct seed, 1=1-hop, 2=2-hop) if surfaced by graph.",
    )
    graph_paths: list[GraphPathEvidence] = Field(
        default_factory=list,
        description="Multi-hop entity expansion paths linking the query to this chunk.",
    )
    multi_attribute: MultiAttributeBreakdown | None = Field(
        default=None,
        description="Sponsor-track multi-attribute score breakdown when ENABLE_MULTI_ATTRIBUTE_SCORING=true.",
    )


class RetrievedChunk(BaseModel):
    """A fused hybrid retrieval result with RRF score and per-retriever attribution."""

    chunk_id: str
    doc_id: str
    doc_type: DocumentType
    text: str
    parent_headers: list[str]
    char_start: int
    char_end: int
    ingested_at: str
    source_timestamp: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    rrf_score: float = Field(..., description="Reciprocal Rank Fusion score sum(1 / (k + rank)).")
    final_score: float = Field(
        default=0.0,
        description="Final ranking score (equals rrf_score unless multi-attribute scoring re-weights results).",
    )
    final_rank: int = Field(..., ge=1, description="1-based rank after fusion/re-scoring.")
    attribution: ChunkAttribution


# ---------------------------------------------------------------------------
# Claim-Level Answer Verification Schemas (`app/verifier.py`)
# ---------------------------------------------------------------------------

ClaimStatus = Literal["VERIFIED", "PARTIAL", "UNSUPPORTED"]


class ClaimVerification(BaseModel):
    """Mathematical grounding verdict for a single atomic factual claim."""

    claim: str = Field(..., description="Atomic factual claim extracted from the draft answer.")
    status: ClaimStatus = Field(
        ...,
        description="VERIFIED (direct entailment), PARTIAL (multi-hop inference), or UNSUPPORTED (potential hallucination).",
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Grounding confidence score in [0.0, 1.0]."
    )
    supporting_chunk_id: str | None = Field(
        default=None,
        description="Chunk ID providing primary grounding evidence (if VERIFIED or PARTIAL).",
    )
    highlighted_span: str | None = Field(
        default=None,
        description="Exact verbatim substring inside the source document supporting this claim.",
    )
    graph_path: str | None = Field(
        default=None,
        description="Formatted relational path (e.g., 'ServiceA -> DEPENDS_ON -> AuthDB') when corroborated via graph.",
    )
    unattested_literals: list[str] = Field(
        default_factory=list,
        description="Error codes, identifiers, or numbers asserted in the claim but absent from retrieved evidence.",
    )


class VerificationReport(BaseModel):
    """Aggregate faithfulness & claim-by-claim grounding audit for a generated answer."""

    faithfulness_score: float = Field(
        ..., ge=0.0, le=100.0, description="Overall response faithfulness percentage (0..100%)."
    )
    strict_grounding_applied: bool = Field(
        default=False,
        description="True when strict_grounding=true rewrote or flagged unsupported claims.",
    )
    was_rewritten: bool = Field(
        default=False,
        description="True if one or more UNSUPPORTED claims were pruned/flagged in the final answer.",
    )
    verified_count: int = 0
    partial_count: int = 0
    unsupported_count: int = 0
    claims: list[ClaimVerification] = Field(default_factory=list)
    flagged_claims: list[str] = Field(
        default_factory=list,
        description="Unsupported claims removed or flagged under strict_grounding=true.",
    )
    draft_answer: str | None = Field(
        default=None,
        description="Original pre-rewrite draft answer when was_rewritten=True.",
    )


# ---------------------------------------------------------------------------
# API Request / Response Payloads
# ---------------------------------------------------------------------------


class DocumentInput(BaseModel):
    """Single document payload for ingestion."""

    model_config = ConfigDict(extra="forbid")

    doc_id: str | None = Field(
        default=None,
        description="Optional stable document ID; auto-generated from content hash if omitted.",
    )
    title: str | None = Field(default=None, description="Optional document title.")
    content: str = Field(..., min_length=1, description="Raw document content to ingest.")
    doc_type: DocumentType = Field(
        default=DocumentType.AUTO,
        description="Document structure format (auto, markdown, text, json, code).",
    )
    filename: str | None = Field(
        default=None,
        description="Optional source filename used for format & language detection.",
    )
    timestamp: str | None = Field(
        default=None,
        description="Optional ISO-8601 source document timestamp preserved on every chunk.",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        description="Arbitrary document metadata propagated to chunks (e.g., authority, source_type).",
    )


class IngestRequest(BaseModel):
    """Request body for POST /api/ingest supporting single-doc or batch ingestion."""

    model_config = ConfigDict(extra="forbid")

    documents: list[DocumentInput] | None = Field(
        default=None, description="Batch of documents to ingest."
    )
    doc_id: str | None = Field(default=None, description="Shorthand single-document ID.")
    title: str | None = Field(default=None, description="Shorthand single-document title.")
    content: str | None = Field(default=None, description="Shorthand single-document content.")
    doc_type: DocumentType = Field(default=DocumentType.AUTO)
    filename: str | None = Field(default=None)
    timestamp: str | None = Field(default=None)
    metadata: dict[str, Any] = Field(default_factory=dict)

    chunk_size: int = Field(
        default=800,
        ge=64,
        le=16000,
        description="Maximum target characters per chunk.",
    )
    chunk_overlap: int = Field(
        default=120,
        ge=0,
        le=4000,
        description="Target character overlap between consecutive chunks in the same section.",
    )

    @model_validator(mode="after")
    def validate_payload_and_overlap(self) -> IngestRequest:
        if not self.documents and (self.content is None or not self.content.strip()):
            raise ValueError(
                "Provide either `documents` (non-empty list) or non-empty `content`."
            )
        if self.documents is not None and len(self.documents) == 0:
            raise ValueError("`documents` list must not be empty.")
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("`chunk_overlap` must be strictly less than `chunk_size`.")
        return self

    def normalized_documents(self) -> list[DocumentInput]:
        if self.documents:
            return self.documents
        assert self.content is not None
        return [
            DocumentInput(
                doc_id=self.doc_id,
                title=self.title,
                content=self.content,
                doc_type=self.doc_type,
                filename=self.filename,
                timestamp=self.timestamp,
                metadata=self.metadata,
            )
        ]


class IngestedDocumentSummary(BaseModel):
    """Per-document summary returned after ingestion."""

    doc_id: str
    doc_type: DocumentType
    chunk_count: int
    chunk_ids: list[str]
    entities_extracted: list[str]
    triples_extracted: int = 0
    edge_count_added: int
    ingested_at: str


class IngestResponse(BaseModel):
    """Response body for POST /api/ingest."""

    status: Literal["ok"] = "ok"
    documents_ingested: int
    total_chunks_created: int
    total_entities_extracted: int
    total_triples_extracted: int = 0
    total_graph_nodes: int
    total_graph_edges: int
    graph_backend: str = "networkx_disk"
    embedding_backend: str
    latency_ms: float
    documents: list[IngestedDocumentSummary]
    chunks: list[ChunkRecord]


class QueryRequest(BaseModel):
    """Request body for POST /api/query."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., min_length=1, description="Natural language or technical search query.")
    mode: Literal["omnigraph", "naive_vector"] = Field(
        default="omnigraph",
        description="Pipeline mode: 'omnigraph' (3-way RRF + 2-hop graph) or 'naive_vector' (dense-only baseline).",
    )
    top_k: int = Field(default=6, ge=1, le=50, description="Number of fused chunks to return.")
    rrf_k: int = Field(
        default=60,
        ge=1,
        le=500,
        description="Reciprocal Rank Fusion smoothing constant k in sum(1 / (k + rank)).",
    )
    max_hops: int = Field(
        default=2,
        ge=1,
        le=3,
        description="Maximum Knowledge Graph neighborhood expansion hops (1..3).",
    )
    doc_ids: list[str] | None = Field(
        default=None,
        description="Optional filter restricting retrieval to specific document IDs.",
    )
    include_generation: bool = Field(
        default=True,
        description="Whether to synthesize a grounded answer from retrieved chunks.",
    )
    strict_grounding: bool | None = Field(
        default=None,
        description="When true, automatically rewrites or flags any UNSUPPORTED claim in the generated answer.",
    )
    enable_multi_attribute_scoring: bool | None = Field(
        default=None,
        description="Optional per-query override for ENABLE_MULTI_ATTRIBUTE_SCORING.",
    )
    multi_attribute_weights: dict[str, float] | None = Field(
        default=None,
        description="Optional custom weights {'semantic': 0.6, 'recency': 0.2, 'authority': 0.2}.",
    )
    optimize_pipeline: bool = Field(
        default=True,
        description="When true (default), enables asyncio parallel retrieval, BM25 token caching, and high-degree 2-hop hub pruning.",
    )


class CitationSpan(BaseModel):
    """Verifiable citation linking generated claims back to exact character spans."""

    chunk_id: str
    doc_id: str
    parent_headers: list[str]
    char_start: int
    char_end: int
    rrf_score: float
    retrievers: list[str]
    excerpt: str


class LatencyBreakdownMs(BaseModel):
    """Fine-grained latency telemetry across retrieval, generation, and verification stages."""

    dense_ms: float
    bm25_ms: float
    graph_ms: float
    rrf_fusion_ms: float
    multi_attribute_ms: float = 0.0
    generation_ms: float
    verification_ms: float = 0.0
    total_ms: float


class QueryResponse(BaseModel):
    """Response body for POST /api/query."""

    query: str
    mode: Literal["omnigraph", "naive_vector"] = "omnigraph"
    trace_id: str | None = Field(
        default=None,
        description="Sentry AI Agent trace ID linking this response to GET /api/traces/recent.",
    )
    answer: str
    faithfulness_score: float = Field(
        default=100.0,
        ge=0.0,
        le=100.0,
        description="Overall claim-level faithfulness score (%) against retrieved chunks and graph triples.",
    )
    claims: list[ClaimVerification] = Field(
        default_factory=list,
        description="Per-claim verification verdicts, supporting chunk IDs, exact highlighted spans, and graph paths.",
    )
    verification: VerificationReport | None = Field(
        default=None,
        description="Detailed verification report including rewrite audit trail when strict_grounding=true.",
    )
    generation_backend: str
    embedding_backend: str
    graph_backend: str = "networkx_disk"
    multi_attribute_scoring_enabled: bool = False
    strict_grounding: bool = False
    rrf_k: int
    matched_query_entities: list[str]
    cypher_traces: list[CypherQueryTrace] = Field(default_factory=list)
    results: list[RetrievedChunk]
    citations: list[CitationSpan]
    latency_ms: LatencyBreakdownMs


class MetricsResponse(BaseModel):
    """Response body for GET /api/metrics."""

    status: Literal["ok"] = "ok"
    uptime_seconds: float
    corpus: dict[str, Any]
    knowledge_graph: dict[str, Any]
    backends: dict[str, str]
    ingestion_telemetry: dict[str, Any]
    query_telemetry: dict[str, Any]
    verification_telemetry: dict[str, Any] = Field(default_factory=dict)
    retriever_attribution_stats: dict[str, Any]
