"use client";

import React from "react";
import {
  Activity,
  CheckCircle2,
  Database,
  Loader2,
  Network,
  ShieldCheck,
  Sparkles,
  Sliders,
} from "lucide-react";
import { HealthResponse, IngestResponse } from "@/lib/types";

interface TopBarProps {
  health: HealthResponse | null;
  engineOnline: boolean;
  ingesting: boolean;
  lastIngest: IngestResponse | null;
  strictGrounding: boolean;
  onToggleStrictGrounding: () => void;
  multiAttrScoring: boolean;
  onToggleMultiAttrScoring: () => void;
  traceDrawerOpen: boolean;
  onToggleTraceDrawer: () => void;
  traceCount: number;
  onLoadSampleCorpus: () => void;
}

export function TopBar({
  health,
  engineOnline,
  ingesting,
  lastIngest,
  strictGrounding,
  onToggleStrictGrounding,
  multiAttrScoring,
  onToggleMultiAttrScoring,
  traceDrawerOpen,
  onToggleTraceDrawer,
  traceCount,
  onLoadSampleCorpus,
}: TopBarProps) {
  const docsCount = lastIngest?.documents_ingested ?? health?.documents_indexed ?? 0;
  const chunksCount = lastIngest?.total_chunks_created ?? health?.chunks_indexed ?? 0;
  const isEdgeMode = health?.runtime_mode === "browser_wasm_edge";

  return (
    <header className="border-b border-slate-800/80 bg-slate-950/90 backdrop-blur-md px-5 py-3 flex flex-wrap items-center justify-between gap-3 sticky top-0 z-30">
      {/* Brand Title */}
      <div className="flex items-center gap-3">
        <div className="h-9 w-9 rounded-xl bg-gradient-to-br from-indigo-500 via-indigo-600 to-emerald-500 p-[1px] shadow-neon-indigo">
          <div className="h-full w-full rounded-[11px] bg-slate-950 flex items-center justify-center">
            <Network className="w-5 h-5 text-emerald-400" />
          </div>
        </div>
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-base font-semibold tracking-tight text-white">
              OmniGraph<span className="text-indigo-400">RAG</span>
            </h1>
            <span className="text-[11px] font-medium px-2 py-0.5 rounded-full bg-indigo-500/15 text-indigo-300 border border-indigo-500/30">
              Verifiable Intelligence Studio
            </span>
          </div>
          <p className="text-xs text-slate-400">
            Dense + BM25 + 2-Hop Knowledge Graph · RRF (k=60) · Mathematical Grounding Verifier
          </p>
        </div>
      </div>

      {/* Center Engine Telemetry & Mode Switches */}
      <div className="flex flex-wrap items-center gap-2.5">
        <div
          className={`flex items-center gap-2 px-3 py-1.5 rounded-lg border text-xs ${
            engineOnline
              ? "bg-emerald-950/40 border-emerald-500/30 text-emerald-300"
              : "bg-rose-950/40 border-rose-500/30 text-rose-300"
          }`}
        >
          <Activity className="w-3.5 h-3.5" />
          <span>
            {engineOnline
              ? isEdgeMode
                ? "Edge Engine Online"
                : "Engine :8000 Online"
              : "Engine Offline"}
          </span>
          {engineOnline && (
            <span className="text-slate-400 border-l border-slate-700 pl-2">
              {docsCount} docs · {chunksCount} chunks
            </span>
          )}
        </div>

        <button
          type="button"
          onClick={onToggleTraceDrawer}
          className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium transition ${
            traceDrawerOpen
              ? "bg-purple-500/20 border-purple-400/60 text-purple-200"
              : "bg-slate-900 border-slate-800 text-slate-300 hover:text-white"
          }`}
          title="Toggle Sentry AI Agent Trace Waterfall (gen_ai.invoke_agent)"
        >
          <Activity className="w-3.5 h-3.5 text-purple-400" />
          Sentry Traces ({traceCount})
        </button>

        <button
          type="button"
          onClick={onToggleStrictGrounding}
          className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium transition ${
            strictGrounding
              ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
              : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
          }`}
          title="Automatically prune or flag UNSUPPORTED claims in generated responses"
        >
          <ShieldCheck className="w-3.5 h-3.5" />
          Strict Grounding: {strictGrounding ? "ON" : "OFF"}
        </button>

        <button
          type="button"
          onClick={onToggleMultiAttrScoring}
          className={`flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-medium transition ${
            multiAttrScoring
              ? "bg-indigo-500/15 border-indigo-500/40 text-indigo-300"
              : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
          }`}
          title="Enable Superlinked-style Multi-Attribute (Semantic + Recency + Authority) vector scoring"
        >
          <Sliders className="w-3.5 h-3.5" />
          Multi-Attr Scoring: {multiAttrScoring ? "ON" : "OFF"}
        </button>

        {/* One-Click Enterprise Corpus Loader */}
        <button
          type="button"
          onClick={onLoadSampleCorpus}
          disabled={ingesting}
          className="flex items-center gap-2 px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-gradient-to-r from-indigo-600 to-emerald-600 hover:from-indigo-500 hover:to-emerald-500 text-white shadow-neon-indigo disabled:opacity-60 transition"
        >
          {ingesting ? (
            <>
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Ingesting Corpus & Triples...
            </>
          ) : docsCount >= 5 ? (
            <>
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-200" />
              Reload Sample Microservices & Incident Docs
            </>
          ) : (
            <>
              <Database className="w-3.5 h-3.5" />
              Load Sample Microservices & Incident Docs
              <Sparkles className="w-3 h-3 text-emerald-200" />
            </>
          )}
        </button>
      </div>
    </header>
  );
}
