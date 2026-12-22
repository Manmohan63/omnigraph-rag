"use client";

import React, { useCallback, useEffect, useRef, useState } from "react";
import { AlertCircle } from "lucide-react";
import { TopBar } from "@/components/TopBar";
import { ComparisonPane } from "@/components/ComparisonPane";
import { KnowledgeGraphExplorer } from "@/components/KnowledgeGraphExplorer";
import { CitationInspector } from "@/components/CitationInspector";
import { SentryTraceWaterfall } from "@/components/SentryTraceWaterfall";
import {
  ENGINE_BASE_URL,
  fetchEngineHealth,
  fetchKnowledgeGraph,
  fetchRecentSentryTraces,
  ingestSampleDocuments,
  runBottleneckSimulation,
  runPipelineQuery,
} from "@/lib/api";
import {
  ENTERPRISE_SAMPLE_CORPUS,
  PRESET_BENCHMARK_QUERIES,
} from "@/lib/sampleCorpus";
import {
  AgentTraceRecord,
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

  const [traces, setTraces] = useState<AgentTraceRecord[]>([]);
  const [traceDrawerOpen, setTraceDrawerOpen] = useState<boolean>(true);
  const [simulatingTrace, setSimulatingTrace] = useState<boolean>(false);
  const [lastSpeedupPct, setLastSpeedupPct] = useState<number | null>(null);

  const [selectedClaimIndex, setSelectedClaimIndex] = useState<number>(0);
  const [strictGrounding, setStrictGrounding] = useState<boolean>(true);
  const [multiAttrScoring, setMultiAttrScoring] = useState<boolean>(true);
  const autoBootstrapped = useRef<boolean>(false);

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
        const recentTraces = await fetchRecentSentryTraces(12);
        setNaiveResult(naiveRes);
        setOmniResult(omniRes);
        setGraphData(fullGraph);
        setTraces(recentTraces.traces);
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

  const handleLoadSampleCorpus = useCallback(async () => {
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

      const defaultQ = query.trim() || PRESET_BENCHMARK_QUERIES[0].query;
      await executeDualComparison(defaultQ);
    } catch (err) {
      setErrorBanner(
        err instanceof Error
          ? err.message
          : `Failed connecting to FastAPI engine at ${ENGINE_BASE_URL}`
      );
    } finally {
      setIngesting(false);
    }
  }, [query, executeDualComparison]);

  const handleSimulateBottleneck = async () => {
    setSimulatingTrace(true);
    setTraceDrawerOpen(true);
    try {
      const sim = await runBottleneckSimulation();
      setTraces(sim.recent_traces);
      setLastSpeedupPct(sim.latency_reduction_pct);
    } finally {
      setSimulatingTrace(false);
    }
  };

  // Auto-bootstrap sample corpus & initial 2-hop trace on first visit so live link is immediately interactive
  useEffect(() => {
    if (autoBootstrapped.current) return;
    autoBootstrapped.current = true;
    (async () => {
      const h = await fetchEngineHealth();
      setHealth(h);
      setEngineOnline(true);
      if (h.documents_indexed === 0) {
        await ingestSampleDocuments(ENTERPRISE_SAMPLE_CORPUS);
      }
      const updatedHealth = await fetchEngineHealth();
      setHealth(updatedHealth);
      await executeDualComparison(PRESET_BENCHMARK_QUERIES[0].query);
    })();
  }, [executeDualComparison]);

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
        traceDrawerOpen={traceDrawerOpen}
        onToggleTraceDrawer={() => setTraceDrawerOpen((v) => !v)}
        traceCount={traces.length}
        onLoadSampleCorpus={handleLoadSampleCorpus}
      />

      {errorBanner && (
        <div className="bg-rose-950/80 border-b border-rose-500/40 px-5 py-2 flex items-center gap-2 text-xs text-rose-200">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <span>{errorBanner}</span>
        </div>
      )}

      {/* 3-Pane Studio Workspace */}
      <main className="flex-1 grid grid-cols-1 lg:grid-cols-12 min-h-0 overflow-hidden">
        <div className="lg:col-span-4 min-h-[420px] lg:min-h-0 lg:h-full overflow-hidden">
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

        <div className="lg:col-span-5 min-h-[420px] lg:min-h-0 lg:h-full overflow-hidden">
          <KnowledgeGraphExplorer
            graph={graphData}
            omniResult={omniResult}
            activeClaim={activeClaim}
          />
        </div>

        <div className="lg:col-span-3 min-h-[420px] lg:min-h-0 lg:h-full overflow-hidden">
          <CitationInspector
            omniResult={omniResult}
            selectedClaimIndex={selectedClaimIndex}
            onSelectClaim={setSelectedClaimIndex}
          />
        </div>
      </main>

      {/* 4th Pane / Drawer: Sentry AI Agent Trace Waterfall */}
      <SentryTraceWaterfall
        traces={traces}
        isOpen={traceDrawerOpen}
        onToggleOpen={() => setTraceDrawerOpen((v) => !v)}
        onSimulateBottleneck={handleSimulateBottleneck}
        simulating={simulatingTrace}
        lastSpeedupPct={lastSpeedupPct}
      />
    </div>
  );
}
