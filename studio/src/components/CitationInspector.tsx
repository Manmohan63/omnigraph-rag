"use client";

import React from "react";
import {
  AlertOctagon,
  BookOpen,
  CheckCircle2,
  FileCode2,
  GitBranch,
  HelpCircle,
  Sparkles,
} from "lucide-react";
import { ClaimVerification, QueryResponse, RetrievedChunk } from "@/lib/types";

interface CitationInspectorProps {
  omniResult: QueryResponse | null;
  selectedClaimIndex: number;
  onSelectClaim: (idx: number) => void;
}

/**
 * Renders `chunkText` with the exact `highlightedSpan` illuminated in real time.
 */
function HighlightedDocumentBody({
  chunkText,
  highlightedSpan,
}: {
  chunkText: string;
  highlightedSpan: string | null;
}) {
  if (!highlightedSpan) {
    return (
      <pre className="whitespace-pre-wrap font-mono text-[11px] text-slate-300 leading-relaxed">
        {chunkText}
      </pre>
    );
  }

  const exactIndex = chunkText.indexOf(highlightedSpan);
  if (exactIndex === -1) {
    // Case-insensitive fallback if whitespace normalized
    const lowerIdx = chunkText
      .toLowerCase()
      .indexOf(highlightedSpan.toLowerCase());
    if (lowerIdx === -1) {
      return (
        <pre className="whitespace-pre-wrap font-mono text-[11px] text-slate-300 leading-relaxed">
          {chunkText}
        </pre>
      );
    }
    const before = chunkText.slice(0, lowerIdx);
    const match = chunkText.slice(lowerIdx, lowerIdx + highlightedSpan.length);
    const after = chunkText.slice(lowerIdx + highlightedSpan.length);
    return (
      <pre className="whitespace-pre-wrap font-mono text-[11px] text-slate-400 leading-relaxed">
        {before}
        <mark className="bg-emerald-500/25 text-emerald-200 border-b-2 border-emerald-400 px-1 py-0.5 rounded font-semibold shadow-neon-emerald">
          {match}
        </mark>
        {after}
      </pre>
    );
  }

  const before = chunkText.slice(0, exactIndex);
  const match = chunkText.slice(
    exactIndex,
    exactIndex + highlightedSpan.length
  );
  const after = chunkText.slice(exactIndex + highlightedSpan.length);

  return (
    <pre className="whitespace-pre-wrap font-mono text-[11px] text-slate-400 leading-relaxed">
      {before}
      <mark className="bg-emerald-500/25 text-emerald-100 border-b-2 border-emerald-400 px-1 py-0.5 rounded font-semibold">
        {match}
      </mark>
      {after}
    </pre>
  );
}

export function CitationInspector({
  omniResult,
  selectedClaimIndex,
  onSelectClaim,
}: CitationInspectorProps) {
  const claims = omniResult?.claims ?? [];
  const activeClaim: ClaimVerification | null =
    claims[selectedClaimIndex] ?? claims[0] ?? null;

  const supportingChunk: RetrievedChunk | null =
    activeClaim?.supporting_chunk_id && omniResult
      ? omniResult.results.find(
          (r) => r.chunk_id === activeClaim.supporting_chunk_id
        ) ?? null
      : null;

  const pathSegments = activeClaim?.graph_path
    ? activeClaim.graph_path.split("->").map((s) => s.trim())
    : [];

  return (
    <section className="flex flex-col h-full bg-slate-950/75 overflow-hidden">
      {/* Header */}
      <div className="p-4 border-b border-slate-800/80 bg-slate-900/40 flex items-center justify-between">
        <div className="flex items-center gap-2">
          <BookOpen className="w-4 h-4 text-emerald-400" />
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Claim-by-Claim Citation Inspector
          </h2>
        </div>
        {omniResult && (
          <span className="text-[11px] font-mono text-emerald-400">
            {omniResult.verification?.verified_count ?? 0} VERIFIED ·{" "}
            {omniResult.verification?.partial_count ?? 0} PARTIAL
          </span>
        )}
      </div>

      <div className="flex-1 overflow-y-auto p-4 space-y-4">
        {!omniResult || claims.length === 0 ? (
          <div className="rounded-xl border border-dashed border-slate-800 bg-slate-900/30 p-6 text-center space-y-2">
            <Sparkles className="w-6 h-6 text-emerald-400 mx-auto" />
            <p className="text-xs font-medium text-slate-300">
              No Active Claim Selected
            </p>
            <p className="text-[11px] text-slate-500 leading-relaxed">
              Run a query and click any sentence in the OmniGraphRAG answer to
              inspect its mathematical entailment score, verbatim source span,
              and multi-hop graph path.
            </p>
          </div>
        ) : (
          <>
            {/* Horizontal Claim Selector Pills */}
            <div className="space-y-1.5">
              <span className="text-[10px] uppercase tracking-wider text-slate-400 font-semibold">
                Atomic Factual Claims ({claims.length})
              </span>
              <div className="flex flex-wrap gap-1.5">
                {claims.map((c, idx) => {
                  const active = idx === selectedClaimIndex;
                  return (
                    <button
                      key={idx}
                      type="button"
                      onClick={() => onSelectClaim(idx)}
                      className={`px-2.5 py-1 rounded-lg text-[11px] font-medium border transition flex items-center gap-1.5 ${
                        active
                          ? "bg-emerald-500/20 border-emerald-400 text-emerald-200 shadow-neon-emerald"
                          : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {c.status === "VERIFIED" ? (
                        <CheckCircle2 className="w-3 h-3 text-emerald-400" />
                      ) : c.status === "PARTIAL" ? (
                        <HelpCircle className="w-3 h-3 text-indigo-400" />
                      ) : (
                        <AlertOctagon className="w-3 h-3 text-rose-400" />
                      )}
                      Claim #{idx + 1} ({Math.round(c.confidence * 100)}%)
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Active Claim Verdict Card */}
            {activeClaim && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-3.5 space-y-3">
                <div className="flex items-center justify-between gap-2">
                  <span
                    className={`text-[10px] font-bold px-2 py-0.5 rounded-full border ${
                      activeClaim.status === "VERIFIED"
                        ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                        : activeClaim.status === "PARTIAL"
                        ? "bg-indigo-500/15 border-indigo-500/40 text-indigo-300"
                        : "bg-rose-500/15 border-rose-500/40 text-rose-300"
                    }`}
                  >
                    {activeClaim.status}
                  </span>
                  <span className="text-xs font-mono text-slate-300">
                    Entailment Confidence:{" "}
                    <strong className="text-emerald-400">
                      {(activeClaim.confidence * 100).toFixed(1)}%
                    </strong>
                  </span>
                </div>

                <p className="text-xs text-white leading-relaxed font-medium">
                  &ldquo;{activeClaim.claim}.&rdquo;
                </p>

                {/* Multi-hop Graph Traversal Chain */}
                {pathSegments.length > 0 && (
                  <div className="rounded-lg bg-indigo-950/40 border border-indigo-500/30 p-2.5 space-y-1.5">
                    <div className="flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-indigo-300">
                      <GitBranch className="w-3.5 h-3.5 text-emerald-400" />
                      Verified Knowledge Graph Path
                    </div>
                    <div className="flex flex-wrap items-center gap-1.5 pt-0.5">
                      {pathSegments.map((seg, idx) => {
                        const isRelation = idx % 2 === 1;
                        return isRelation ? (
                          <span
                            key={idx}
                            className="text-[10px] font-mono px-1.5 py-0.5 rounded bg-slate-950 text-emerald-300 border border-emerald-500/30"
                          >
                            ─[{seg}]→
                          </span>
                        ) : (
                          <span
                            key={idx}
                            className="text-[11px] font-semibold px-2 py-0.5 rounded-md bg-indigo-500/20 text-indigo-100 border border-indigo-400/40"
                          >
                            {seg}
                          </span>
                        );
                      })}
                    </div>
                  </div>
                )}
              </div>
            )}

            {/* Exact Highlighted Source Document Card */}
            {supportingChunk ? (
              <div className="rounded-xl border border-emerald-500/35 bg-slate-900/70 overflow-hidden">
                <div className="px-3.5 py-2.5 bg-slate-950/80 border-b border-slate-800 flex items-center justify-between gap-2 flex-wrap">
                  <div className="flex items-center gap-2 min-w-0">
                    <FileCode2 className="w-4 h-4 text-emerald-400 shrink-0" />
                    <span className="text-xs font-semibold text-slate-100 truncate">
                      {supportingChunk.doc_id}
                    </span>
                  </div>
                  <span className="text-[10px] font-mono text-slate-400">
                    chars [{supportingChunk.char_start}..
                    {supportingChunk.char_end}]
                  </span>
                </div>

                {supportingChunk.parent_headers.length > 0 && (
                  <div className="px-3.5 py-1.5 bg-indigo-950/25 border-b border-slate-800/80 text-[10px] font-mono text-indigo-300 truncate">
                    § {supportingChunk.parent_headers.join(" > ")}
                  </div>
                )}

                <div className="p-3.5 bg-slate-950/50">
                  <HighlightedDocumentBody
                    chunkText={supportingChunk.text}
                    highlightedSpan={activeClaim?.highlighted_span ?? null}
                  />
                </div>

                {/* Multi-Attribute Sponsor Telemetry Footer if active */}
                {supportingChunk.attribution.multi_attribute?.enabled && (
                  <div className="px-3.5 py-2 bg-slate-950/90 border-t border-slate-800 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-slate-400">
                    <span>Multi-Attribute Vector Score:</span>
                    <div className="flex items-center gap-2 text-slate-300">
                      <span>
                        sem{" "}
                        {supportingChunk.attribution.multi_attribute.semantic_score.toFixed(
                          2
                        )}
                      </span>
                      <span>·</span>
                      <span>
                        rec{" "}
                        {supportingChunk.attribution.multi_attribute.recency_score.toFixed(
                          2
                        )}
                      </span>
                      <span>·</span>
                      <span>
                        auth{" "}
                        {supportingChunk.attribution.multi_attribute.authority_score.toFixed(
                          2
                        )}
                      </span>
                    </div>
                  </div>
                )}
              </div>
            ) : (
              activeClaim && (
                <div className="rounded-xl border border-rose-500/30 bg-rose-950/20 p-3.5 text-xs text-rose-200">
                  No supporting document span attested for this claim
                  {activeClaim.unattested_literals.length > 0 && (
                    <span>
                      {" "}
                      (unattested literals:{" "}
                      <code>{activeClaim.unattested_literals.join(", ")}</code>)
                    </span>
                  )}
                  .
                </div>
              )
            )}
          </>
        )}
      </div>
    </section>
  );
}
