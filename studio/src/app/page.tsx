"use client";

import React, { useCallback, useEffect, useState } from "react";
import { AlertCircle } from "lucide-react";
import { TopBar } from "@/components/TopBar";
import { ComparisonPane } from "@/components/ComparisonPane";
import { KnowledgeGraphExplorer } from "@/components/KnowledgeGraphExplorer";
import { CitationInspector } from "@/components/CitationInspector";
import {
  ENGINE_BASE_URL,
  fetchEngineHealth,
  fetchKnowledgeGraph,
  ingestSampleDocuments,
  runPipelineQuery,
} from "@/lib/api";
import {
  ENTERPRISE_SAMPLE_CORPUS,
  PRESET_BENCHMARK_QUERIES,
} from "@/lib/sampleCorpus";
import {
  GraphVisualizationResponse,
  HealthResponse,
  IngestResponse,
  QueryResponse,
} from "@/lib/types";

export default function VerifiableIntelligenceStudioPage() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [engineOnline, setEngineOnline] = useState<boolean>(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const [ingesting, setIngesting] = useState<boolean>(false);
  const [lastIngest, setLastIngest] = useState<IngestResponse | null>(null);

  const [query, setQuery] = useState<string>(
    PRESET_BENCHMARK_QUERIES[0].query
  );
  const [querying, setQuerying] = useState<boolean>(false);
  const [naiveResult, setNaiveResult] = useState<QueryResponse | null>(null);
  const [omniResult, setOmniResult] = useState<QueryResponse | null>(null);
  const [graphData, setGraphData] =
    useState<GraphVisualizationResponse | null>(null);

  const [selectedClaimIndex, setSelectedClaimIndex] = useState<number>(0);
  const [strictGrounding, setStrictGrounding] = useState<boolean>(true);
  const [multiAttrScoring, setMultiAttrScoring] = useState<boolean>(true);

  const refreshStatusAndGraph = useCallback(async () => {
    try {
      const h = await fetchEngineHealth();
      setHealth(h);
      setEngineOnline(true);
      setErrorBanner(null);
      if (h.documents_indexed > 0) {
        const g = await fetchKnowledgeGraph();
        setGraphData(g);
      }
    } catch {
      setEngineOnline(false);
    }
  }, []);

  useEffect(() => {
    refreshStatusAndGraph();
  }, [refreshStatusAndGraph]);

  const executeDualComparison = useCallback(
    async (targetQuery?: string) => {
      const q = (targetQuery ?? query).trim();
      if (!q) return;
      setQuerying(true);
      setErrorBanner(null);
      try {
        const [naiveRes, omniRes, fullGraph] = await Promise.all([
          runPipelineQuery({
            query: q,
            mode: "naive_vector",
            topK: 2,
            strictGrounding: false,
            enableMultiAttributeScoring: false,
          }),
          runPipelineQuery({
            query: q,
            mode: "omnigraph",
            topK: 5,
            maxHops: 2,
            strictGrounding,
            enableMultiAttributeScoring: multiAttrScoring,
          }),
          fetchKnowledgeGraph(),
        ]);
        setNaiveResult(naiveRes);
        setOmniResult(omniRes);
        setGraphData(fullGraph);
        setSelectedClaimIndex(0);
        setEngineOnline(true);
      } catch (err) {
        setErrorBanner(
          err instanceof Error
            ? err.message
            : `Could not reach OmniGraphRAG backend at ${ENGINE_BASE_URL}`
        );
      } finally {
        setQuerying(false);
      }
    },
    [query, strictGrounding, multiAttrScoring]
  );

  const handleLoadSampleCorpus = async () => {
    setIngesting(true);
    setErrorBanner(null);
    try {
      const ing = await ingestSampleDocuments(ENTERPRISE_SAMPLE_CORPUS);
      setLastIngest(ing);
      const [h, g] = await Promise.all([
        fetchEngineHealth(),
        fetchKnowledgeGraph(),
      ]);
      setHealth(h);
      setGraphData(g);
      setEngineOnline(true);

      // Immediately execute the flagship 2-hop comparison so all 3 panes light up
      const defaultQ = query.trim() || PRESET_BENCHMARK_QUERIES[0].query;
      await executeDualComparison(defaultQ);
    } catch (err) {
      setErrorBanner(
        err instanceof Error
          ? err.message
          : `Failed connecting to FastAPI engine at ${ENGINE_BASE_URL}. Start uvicorn on port 8000.`
      );
    } finally {
      setIngesting(false);
    }
  };

  const activeClaim =
    omniResult?.claims?.[selectedClaimIndex] ??
    omniResult?.claims?.[0] ??
    null;

  return (
    <div className="min-h-screen lg:h-screen flex flex-col studio-grid-bg overflow-x-hidden lg:overflow-hidden">
      <TopBar
        health={health}
        engineOnline={engineOnline}
        ingesting={ingesting}
        lastIngest={lastIngest}
        strictGrounding={strictGrounding}
        onToggleStrictGrounding={() => setStrictGrounding((v) => !v)}
        multiAttrScoring={multiAttrScoring}
        onToggleMultiAttrScoring={() => setMultiAttrScoring((v) => !v)}
        onLoadSampleCorpus={handleLoadSampleCorpus}
      />

      {errorBanner && (
        <div className="bg-rose-950/80 border-b border-rose-500/40 px-5 py-2 flex items-center gap-2 text-xs text-rose-200">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <span>{errorBanner}</span>
        </div>
      )}

      {/* 3-Pane Studio Workspace */}
      <main className="flex-1 grid grid-cols-1 lg:grid-cols-12 min-h-0">
        {/* Left Pane (4 cols): Side-by-Side Naive RAG vs OmniGraphRAG */}
        <div className="lg:col-span-4 min-h-[520px] lg:min-h-0 lg:h-full overflow-hidden">
          <ComparisonPane
            query={query}
            onQueryChange={setQuery}
            onRunComparison={executeDualComparison}
            querying={querying}
            naiveResult={naiveResult}
            omniResult={omniResult}
            selectedClaimIndex={selectedClaimIndex}
            onSelectClaim={setSelectedClaimIndex}
          />
        </div>

        {/* Center Pane (5 cols): Interactive Knowledge Graph Explorer */}
        <div className="lg:col-span-5 min-h-[520px] lg:min-h-0 lg:h-full overflow-hidden">
          <KnowledgeGraphExplorer
            graph={graphData}
            omniResult={omniResult}
            activeClaim={activeClaim}
          />
        </div>

        {/* Right Pane (3 cols): Claim-by-Claim Citation Inspector */}
        <div className="lg:col-span-3 min-h-[520px] lg:min-h-0 lg:h-full overflow-hidden">
          <CitationInspector
            omniResult={omniResult}
            selectedClaimIndex={selectedClaimIndex}
            onSelectClaim={setSelectedClaimIndex}
          />
        </div>
      </main>
    </div>
  );
}
