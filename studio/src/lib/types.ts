/**
 * TypeScript API contracts mirroring `/engine/app/schemas.py`.
 */

export type DocumentType = "auto" | "markdown" | "text" | "json" | "code";

export interface DocumentInput {
  doc_id?: string;
  title?: string;
  content: string;
  doc_type?: DocumentType;
  filename?: string;
  timestamp?: string;
  metadata?: Record<string, unknown>;
}

export interface IngestResponse {
  status: "ok";
  documents_ingested: number;
  total_chunks_created: number;
  total_entities_extracted: number;
  total_triples_extracted: number;
  total_graph_nodes: number;
  total_graph_edges: number;
  graph_backend: string;
  embedding_backend: string;
  latency_ms: number;
}

export interface GraphPathEvidence {
  seed_entity: string;
  target_entity: string;
  hop_distance: number;
  path: string[];
  relations: string[];
}

export interface RetrieverModalityScore {
  surfaced: boolean;
  rank: number | null;
  raw_score: number | null;
  rrf_contribution: number;
}

export interface MultiAttributeBreakdown {
  enabled: boolean;
  semantic_score: number;
  recency_score: number;
  authority_score: number;
  composite_score: number;
  weights: Record<string, number>;
}

export interface ChunkAttribution {
  retrievers: Array<"dense" | "bm25" | "graph">;
  dense: RetrieverModalityScore;
  bm25: RetrieverModalityScore;
  graph: RetrieverModalityScore;
  min_graph_hops: number | null;
  graph_paths: GraphPathEvidence[];
  multi_attribute: MultiAttributeBreakdown | null;
}

export interface RetrievedChunk {
  chunk_id: string;
  doc_id: string;
  doc_type: DocumentType;
  text: string;
  parent_headers: string[];
  char_start: number;
  char_end: number;
  ingested_at: string;
  source_timestamp: string | null;
  metadata: Record<string, unknown>;
  rrf_score: number;
  final_score: number;
  final_rank: number;
  attribution: ChunkAttribution;
}

export type ClaimStatus = "VERIFIED" | "PARTIAL" | "UNSUPPORTED";

export interface ClaimVerification {
  claim: string;
  status: ClaimStatus;
  confidence: number;
  supporting_chunk_id: string | null;
  highlighted_span: string | null;
  graph_path: string | null;
  unattested_literals: string[];
}

export interface VerificationReport {
  faithfulness_score: number;
  strict_grounding_applied: boolean;
  was_rewritten: boolean;
  verified_count: number;
  partial_count: number;
  unsupported_count: number;
  claims: ClaimVerification[];
  flagged_claims: string[];
  draft_answer: string | null;
}

export interface CypherQueryTrace {
  operation: string;
  cypher: string;
  parameters: Record<string, unknown>;
  executed_on: "neo4j" | "networkx_mirror";
  elapsed_ms: number;
}

export interface LatencyBreakdownMs {
  dense_ms: number;
  bm25_ms: number;
  graph_ms: number;
  rrf_fusion_ms: number;
  multi_attribute_ms: number;
  generation_ms: number;
  verification_ms: number;
  total_ms: number;
}

export interface QueryResponse {
  query: string;
  mode: "omnigraph" | "naive_vector";
  answer: string;
  faithfulness_score: number;
  claims: ClaimVerification[];
  verification: VerificationReport | null;
  generation_backend: string;
  embedding_backend: string;
  graph_backend: string;
  multi_attribute_scoring_enabled: boolean;
  strict_grounding: boolean;
  rrf_k: number;
  matched_query_entities: string[];
  cypher_traces: CypherQueryTrace[];
  results: RetrievedChunk[];
  latency_ms: LatencyBreakdownMs;
}

export interface GraphNodePayload {
  id: string;
  label: string;
  entity_type: string;
  mention_count: number;
  chunk_ids: string[];
  doc_ids: string[];
  degree: number;
}

export interface GraphEdgePayload {
  id: string;
  source: string;
  source_label: string;
  target: string;
  target_label: string;
  relation: string;
  weight: number;
  confidence: number;
  chunk_ids: string[];
  doc_ids: string[];
  extractor: string;
}

export interface GraphVisualizationResponse {
  status: "ok";
  backend: string;
  persisted_path: string | null;
  neo4j_connected: boolean;
  node_count: number;
  edge_count: number;
  nodes: GraphNodePayload[];
  edges: GraphEdgePayload[];
  cypher_traces: CypherQueryTrace[];
  stats: Record<string, unknown>;
}

export interface HealthResponse {
  status: string;
  version: string;
  documents_indexed: number;
  chunks_indexed: number;
  embedding_backend: string;
  graph_backend: string;
  generation_backend: string;
  multi_attribute_scoring_default: boolean;
  strict_grounding_default: boolean;
}
