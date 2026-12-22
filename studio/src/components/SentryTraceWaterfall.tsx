"use client";

import React, { useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  ChevronDown,
  ChevronUp,
  Clock,
  Cpu,
  Flame,
  Loader2,
  ShieldAlert,
  ShieldCheck,
  Zap,
} from "lucide-react";
import { AgentTraceRecord, TraceSpanRecord } from "@/lib/types";

interface SentryTraceWaterfallProps {
  traces: AgentTraceRecord[];
  isOpen: boolean;
  onToggleOpen: () => void;
  onSimulateBottleneck: () => void;
  simulating: boolean;
  lastSpeedupPct: number | null;
}

function opBadgeStyle(op: string): string {
  if (op === "gen_ai.invoke_agent") {
    return "bg-purple-500/20 text-purple-300 border-purple-400/40";
  }
  if (op === "gen_ai.execute_tool") {
    return "bg-indigo-500/20 text-indigo-300 border-indigo-400/40";
  }
  if (op === "gen_ai.chat") {
    return "bg-emerald-500/20 text-emerald-300 border-emerald-400/40";
  }
  if (op === "gen_ai.embeddings") {
    return "bg-amber-500/20 text-amber-300 border-amber-400/40";
  }
  return "bg-slate-800 text-slate-300 border-slate-700";
}

function barFillStyle(span: TraceSpanRecord): string {
  const blocked =
    Array.isArray(span.attributes["unattested_error_codes_blocked"]) &&
    (span.attributes["unattested_error_codes_blocked"] as unknown[]).length > 0;
  if (blocked) return "from-rose-500 to-amber-500";
  if (span.op === "gen_ai.invoke_agent") return "from-purple-500 to-indigo-500";
  if (span.op === "gen_ai.chat") return "from-emerald-500 to-teal-400";
  if (span.op === "gen_ai.embeddings") return "from-amber-500 to-orange-400";
  return "from-indigo-500 to-cyan-400";
}

export function SentryTraceWaterfall({
  traces,
  isOpen,
  onToggleOpen,
  onSimulateBottleneck,
  simulating,
  lastSpeedupPct,
}: SentryTraceWaterfallProps) {
  const [selectedTraceIdx, setSelectedTraceIdx] = useState(0);
  const [selectedSpanId, setSelectedSpanId] = useState<string | null>(null);

  const activeTrace = traces[selectedTraceIdx] ?? traces[0] ?? null;

  const activeSpan = useMemo(() => {
    if (!activeTrace) return null;
    if (selectedSpanId) {
      const found = activeTrace.spans.find((s) => s.span_id === selectedSpanId);
      if (found) return found;
    }
    return (
      activeTrace.spans.find((s) => s.name === "knowledge_graph_2hop_expander") ??
      activeTrace.spans[0] ??
      null
    );
  }, [activeTrace, selectedSpanId]);

  const totalDuration = Math.max(activeTrace?.duration_ms ?? 1, 0.5);

  return (
    <section
      id="sentry-trace-drawer"
      className="border-t border-purple-500/35 bg-slate-950/95 backdrop-blur-md transition-all z-20"
    >
      {/* Drawer Header Bar */}
      <div className="px-5 py-2.5 flex flex-wrap items-center justify-between gap-3 bg-gradient-to-r from-purple-950/50 via-slate-950 to-indigo-950/40">
        <button
          type="button"
          onClick={onToggleOpen}
          className="flex items-center gap-2.5 text-left group"
        >
          <span className="h-6 w-6 rounded-lg bg-purple-500/20 border border-purple-400/40 flex items-center justify-center">
            <Activity className="w-3.5 h-3.5 text-purple-300" />
          </span>
          <div>
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold tracking-wide text-white">
                Sentry AI Agent Trace Waterfall
              </span>
              <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-purple-500/20 border border-purple-400/40 text-purple-200">
                gen_ai.invoke_agent
              </span>
              {activeTrace && (
                <span className="text-[10px] font-mono text-emerald-300">
                  {activeTrace.spans.length} spans · {activeTrace.duration_ms.toFixed(1)}ms ·{" "}
                  {activeTrace.total_tokens} tokens
                </span>
              )}
            </div>
          </div>
          {isOpen ? (
            <ChevronDown className="w-4 h-4 text-slate-400 group-hover:text-white" />
          ) : (
            <ChevronUp className="w-4 h-4 text-slate-400 group-hover:text-white" />
          )}
        </button>

        <div className="flex flex-wrap items-center gap-2">
          {lastSpeedupPct !== null && (
            <span className="text-[11px] font-semibold px-2.5 py-1 rounded-full bg-emerald-500/15 border border-emerald-400/40 text-emerald-300 flex items-center gap-1">
              <Zap className="w-3 h-3 text-emerald-400" />
              -{lastSpeedupPct}% P95 Latency Cut Verified
            </span>
          )}

          <button
            type="button"
            onClick={onSimulateBottleneck}
            disabled={simulating}
            className="flex items-center gap-1.5 px-3 py-1 rounded-lg text-[11px] font-semibold bg-purple-600 hover:bg-purple-500 text-white border border-purple-400/40 disabled:opacity-60 transition"
          >
            {simulating ? (
              <>
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
                Profiling Spans...
              </>
            ) : (
              <>
                <Flame className="w-3.5 h-3.5 text-amber-300" />
                Simulate Before/After Bottleneck & Hallucination Catch
              </>
            )}
          </button>
        </div>
      </div>

      {/* Expanded Waterfall Body */}
      {isOpen && (
        <div className="px-5 py-3.5 grid grid-cols-1 lg:grid-cols-12 gap-4 max-h-[340px] overflow-y-auto border-t border-slate-800/80">
          {/* Left + Center (8 cols): Trace Selector + Span Timeline Waterfall */}
          <div className="lg:col-span-8 space-y-2.5">
            {/* Trace History Selector Pills */}
            <div className="flex flex-wrap items-center gap-1.5">
              {traces.slice(0, 5).map((tr, idx) => {
                const selected = idx === selectedTraceIdx;
                const isLegacy = tr.optimization_profile.includes("legacy");
                return (
                  <button
                    key={tr.trace_id}
                    type="button"
                    onClick={() => {
                      setSelectedTraceIdx(idx);
                      setSelectedSpanId(null);
                    }}
                    className={`px-2.5 py-1 rounded-lg text-[10px] font-mono border transition flex items-center gap-1.5 ${
                      selected
                        ? "bg-purple-500/20 border-purple-400 text-white"
                        : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {tr.hallucination_caught ? (
                      <ShieldAlert className="w-3 h-3 text-rose-400" />
                    ) : isLegacy ? (
                      <AlertTriangle className="w-3 h-3 text-amber-400" />
                    ) : (
                      <ShieldCheck className="w-3 h-3 text-emerald-400" />
                    )}
                    <span>
                      {tr.hallucination_caught
                        ? "Hallucination Blocked"
                        : isLegacy
                        ? "Before: Unpruned 2-Hop"
                        : "After: Parallel + Pruned"}
                    </span>
                    <span className="text-slate-400">
                      ({tr.duration_ms.toFixed(1)}ms)
                    </span>
                  </button>
                );
              })}
            </div>

            {/* Span Waterfall Rows */}
            {activeTrace ? (
              <div className="rounded-xl border border-slate-800 bg-slate-900/50 divide-y divide-slate-800/70 overflow-hidden">
                {activeTrace.spans.map((span) => {
                  const isRoot = span.parent_span_id === null;
                  const isSelected = activeSpan?.span_id === span.span_id;
                  const leftPct = Math.min(
                    92,
                    Math.max(0, (span.start_offset_ms / totalDuration) * 100)
                  );
                  const widthPct = Math.min(
                    100 - leftPct,
                    Math.max(4, (span.duration_ms / totalDuration) * 100)
                  );
                  const inTok = span.attributes["gen_ai.usage.input_tokens"] as
                    | number
                    | undefined;
                  const outTok = span.attributes["gen_ai.usage.output_tokens"] as
                    | number
                    | undefined;

                  return (
                    <button
                      key={span.span_id}
                      type="button"
                      onClick={() => setSelectedSpanId(span.span_id)}
                      className={`w-full px-3 py-1.5 text-left grid grid-cols-12 items-center gap-2 text-[11px] transition ${
                        isSelected
                          ? "bg-purple-500/15"
                          : "hover:bg-slate-900/90"
                      }`}
                    >
                      {/* Op + Span Name */}
                      <div
                        className={`col-span-5 flex items-center gap-1.5 min-w-0 ${
                          isRoot ? "" : "pl-3"
                        }`}
                      >
                        <span
                          className={`text-[9px] font-mono px-1.5 py-0.5 rounded border shrink-0 ${opBadgeStyle(
                            span.op
                          )}`}
                        >
                          {span.op.replace("gen_ai.", "")}
                        </span>
                        <span className="font-mono text-slate-200 truncate">
                          {span.name}
                        </span>
                      </div>

                      {/* Waterfall Timeline Bar */}
                      <div className="col-span-5 h-3.5 rounded bg-slate-950/90 border border-slate-800/80 relative overflow-hidden">
                        <div
                          className={`absolute top-0.5 bottom-0.5 rounded bg-gradient-to-r ${barFillStyle(
                            span
                          )}`}
                          style={{
                            left: `${leftPct}%`,
                            width: `${widthPct}%`,
                          }}
                        />
                      </div>

                      {/* Duration & Token Badges */}
                      <div className="col-span-2 flex items-center justify-end gap-1.5 font-mono text-[10px]">
                        {(inTok !== undefined || outTok !== undefined) && (
                          <span className="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-300 border border-emerald-500/30">
                            {(inTok ?? 0) + (outTok ?? 0)}t
                          </span>
                        )}
                        <span className="text-slate-300">
                          {span.duration_ms.toFixed(1)}ms
                        </span>
                      </div>
                    </button>
                  );
                })}
              </div>
            ) : (
              <div className="rounded-xl border border-dashed border-slate-800 p-4 text-xs text-slate-400 text-center">
                Run a query or click &ldquo;Simulate Before/After Bottleneck&rdquo; to inspect
                Sentry <code className="text-purple-300">gen_ai.*</code> spans.
              </div>
            )}
          </div>

          {/* Right (4 cols): Selected Span `gen_ai.*` Attribute Inspector */}
          <div className="lg:col-span-4 rounded-xl border border-slate-800 bg-slate-900/70 p-3 flex flex-col justify-between space-y-2">
            {activeSpan && activeTrace ? (
              <>
                <div className="space-y-1.5">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[10px] font-semibold uppercase tracking-wider text-purple-300 flex items-center gap-1">
                      <Cpu className="w-3.5 h-3.5" />
                      Span Telemetry Attributes
                    </span>
                    <span className="text-[10px] font-mono text-slate-400 flex items-center gap-1">
                      <Clock className="w-3 h-3" />+{activeSpan.start_offset_ms.toFixed(1)}ms
                    </span>
                  </div>
                  <div className="text-xs font-mono text-white truncate">
                    {activeSpan.op} · {activeSpan.name}
                  </div>
                </div>

                <div className="max-h-[185px] overflow-y-auto rounded-lg bg-slate-950/90 border border-slate-800 p-2.5 space-y-1 font-mono text-[10px]">
                  {Object.entries(activeSpan.attributes).map(([k, v]) => (
                    <div
                      key={k}
                      className="flex items-start justify-between gap-2 border-b border-slate-900 pb-1 last:border-0"
                    >
                      <span className="text-indigo-300 shrink-0">{k}</span>
                      <span className="text-emerald-300 text-right break-all">
                        {typeof v === "object" ? JSON.stringify(v) : String(v)}
                      </span>
                    </div>
                  ))}
                </div>

                <div className="flex items-center justify-between text-[10px] font-mono text-slate-400 pt-1">
                  <span>trace_id: {activeTrace.trace_id.slice(0, 14)}…</span>
                  <span className="text-emerald-400">
                    faithfulness: {activeTrace.faithfulness_score.toFixed(0)}%
                  </span>
                </div>
              </>
            ) : (
              <div className="text-xs text-slate-500 my-auto text-center">
                Click any span bar to inspect <code className="text-purple-300">gen_ai.*</code>{" "}
                attributes and token usage.
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}
