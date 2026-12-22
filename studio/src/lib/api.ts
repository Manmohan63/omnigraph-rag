import { browserEdgeEngine } from "./clientRagEngine";
import { ENTERPRISE_SAMPLE_CORPUS } from "./sampleCorpus";
import {
  BottleneckSimulationResponse,
  DocumentInput,
  GraphVisualizationResponse,
  HealthResponse,
  IngestResponse,
  QueryResponse,
  RecentTracesResponse,
} from "./types";

export const ENGINE_BASE_URL =
  (
    process.env.NEXT_PUBLIC_API_URL ||
    process.env.NEXT_PUBLIC_ENGINE_URL ||
    ""
  ).replace(/\/$/, "") || "http://localhost:8000";

let useBrowserFallback = false;
let browserSeeded = false;

function ensureBrowserSeeded(): void {
  if (!browserSeeded) {
    browserEdgeEngine.ingest(ENTERPRISE_SAMPLE_CORPUS);
    browserSeeded = true;
  }
}

async function fetchWithTimeout(
  url: string,
  init?: RequestInit,
  timeoutMs = 2200
): Promise<Response> {
  const controller = new AbortController();
  const id = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(id);
  }
}

export async function fetchEngineHealth(): Promise<HealthResponse> {
  try {
    const res = await fetchWithTimeout(`${ENGINE_BASE_URL}/health`, {
      method: "GET",
      cache: "no-store",
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    useBrowserFallback = false;
    const data: HealthResponse = await res.json();
    return { ...data, runtime_mode: "fastapi_live" };
  } catch {
    useBrowserFallback = true;
    ensureBrowserSeeded();
    return browserEdgeEngine.getHealth();
  }
}

export async function ingestSampleDocuments(
  documents: DocumentInput[],
  chunkSize = 520,
  chunkOverlap = 64
): Promise<IngestResponse> {
  if (!useBrowserFallback) {
    try {
      const res = await fetchWithTimeout(
        `${ENGINE_BASE_URL}/api/ingest`,
        {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            documents,
            chunk_size: chunkSize,
            chunk_overlap: chunkOverlap,
          }),
        },
        6000
      );
      if (res.ok) return res.json();
    } catch {
      useBrowserFallback = true;
    }
  }
  browserSeeded = true;
  return browserEdgeEngine.ingest(documents);
}

export async function runPipelineQuery(params: {
  query: string;
  mode: "omnigraph" | "naive_vector";
  topK?: number;
  maxHops?: number;
  strictGrounding?: boolean;
  enableMultiAttributeScoring?: boolean;
}): Promise<QueryResponse> {
  if (!useBrowserFallback) {
    try {
      const res = await fetchWithTimeout(
        `${ENGINE_BASE_URL}/api/query`,
        {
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
        },
        8000
      );
      if (res.ok) return res.json();
    } catch {
      useBrowserFallback = true;
    }
  }
  ensureBrowserSeeded();
  return browserEdgeEngine.query(params);
}

export async function fetchKnowledgeGraph(params?: {
  entities?: string[];
  hops?: number;
}): Promise<GraphVisualizationResponse> {
  if (!useBrowserFallback) {
    try {
      const url = new URL(`${ENGINE_BASE_URL}/api/graph`);
      if (params?.entities && params.entities.length > 0) {
        url.searchParams.set("entities", params.entities.join(","));
        url.searchParams.set("hops", String(params.hops ?? 2));
      }
      const res = await fetchWithTimeout(url.toString(), { cache: "no-store" });
      if (res.ok) return res.json();
    } catch {
      useBrowserFallback = true;
    }
  }
  ensureBrowserSeeded();
  return browserEdgeEngine.getGraph();
}

export async function fetchRecentSentryTraces(
  limit = 15
): Promise<RecentTracesResponse> {
  if (!useBrowserFallback) {
    try {
      const res = await fetchWithTimeout(
        `${ENGINE_BASE_URL}/api/traces/recent?limit=${limit}`,
        { cache: "no-store" }
      );
      if (res.ok) return res.json();
    } catch {
      useBrowserFallback = true;
    }
  }
  ensureBrowserSeeded();
  return browserEdgeEngine.getRecentTraces(limit);
}

export async function runBottleneckSimulation(): Promise<BottleneckSimulationResponse> {
  if (!useBrowserFallback) {
    try {
      const res = await fetchWithTimeout(
        `${ENGINE_BASE_URL}/api/traces/simulate-bottleneck`,
        { method: "POST" },
        10000
      );
      if (res.ok) return res.json();
    } catch {
      useBrowserFallback = true;
    }
  }
  ensureBrowserSeeded();
  return browserEdgeEngine.simulateBottleneck();
}
