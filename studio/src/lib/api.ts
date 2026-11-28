import {
  DocumentInput,
  GraphVisualizationResponse,
  HealthResponse,
  IngestResponse,
  QueryResponse,
} from "./types";

export const ENGINE_BASE_URL =
  process.env.NEXT_PUBLIC_ENGINE_URL?.replace(/\/$/, "") ||
  "http://localhost:8000";

export async function fetchEngineHealth(): Promise<HealthResponse> {
  const res = await fetch(`${ENGINE_BASE_URL}/health`, {
    method: "GET",
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(`Engine health check failed (${res.status})`);
  }
  return res.json();
}

export async function ingestSampleDocuments(
  documents: DocumentInput[],
  chunkSize = 520,
  chunkOverlap = 64
): Promise<IngestResponse> {
  const res = await fetch(`${ENGINE_BASE_URL}/api/ingest`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      documents,
      chunk_size: chunkSize,
      chunk_overlap: chunkOverlap,
    }),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Ingestion failed (${res.status}): ${detail}`);
  }
  return res.json();
}

export async function runPipelineQuery(params: {
  query: string;
  mode: "omnigraph" | "naive_vector";
  topK?: number;
  maxHops?: number;
  strictGrounding?: boolean;
  enableMultiAttributeScoring?: boolean;
}): Promise<QueryResponse> {
  const res = await fetch(`${ENGINE_BASE_URL}/api/query`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      query: params.query,
      mode: params.mode,
      top_k: params.topK ?? (params.mode === "naive_vector" ? 2 : 5),
      rrf_k: 60,
      max_hops: params.maxHops ?? 2,
      strict_grounding: params.strictGrounding ?? true,
      enable_multi_attribute_scoring:
        params.enableMultiAttributeScoring ?? true,
    }),
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`Query failed (${res.status}): ${detail}`);
  }
  return res.json();
}

export async function fetchKnowledgeGraph(params?: {
  entities?: string[];
  hops?: number;
}): Promise<GraphVisualizationResponse> {
  const url = new URL(`${ENGINE_BASE_URL}/api/graph`);
  if (params?.entities && params.entities.length > 0) {
    url.searchParams.set("entities", params.entities.join(","));
    url.searchParams.set("hops", String(params.hops ?? 2));
  }
  const res = await fetch(url.toString(), { cache: "no-store" });
  if (!res.ok) {
    throw new Error(`Graph fetch failed (${res.status})`);
  }
  return res.json();
}
