"use client";

import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Code2,
  Compass,
  Maximize2,
  Network,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import {
  ClaimVerification,
  GraphEdgePayload,
  GraphNodePayload,
  GraphVisualizationResponse,
  QueryResponse,
} from "@/lib/types";

interface KnowledgeGraphExplorerProps {
  graph: GraphVisualizationResponse | null;
  omniResult: QueryResponse | null;
  activeClaim: ClaimVerification | null;
}

interface PositionedNode extends GraphNodePayload {
  x: number;
  y: number;
}

const KEY_RELATIONS = new Set([
  "DEPENDS_ON",
  "CAUSED_BY",
  "MITIGATED_BY",
  "TRIGGERS",
  "CALLS",
  "USES",
  "WRITES_TO",
  "ROUTES_TO",
]);

function computeDeterministicForceLayout(
  nodes: GraphNodePayload[],
  edges: GraphEdgePayload[],
  width: number,
  height: number
): PositionedNode[] {
  if (nodes.length === 0) return [];

  const cx = width / 2;
  const cy = height / 2;
  const radius = Math.min(width, height) * 0.34;

  // Deterministic circular initialization sorted by degree/entity_type
  const pos = nodes.map((n, i) => {
    const angle = (2 * Math.PI * i) / nodes.length - Math.PI / 2;
    const ringFactor = n.degree >= 4 ? 0.62 : 1.0;
    return {
      ...n,
      x: cx + Math.cos(angle) * radius * ringFactor,
      y: cy + Math.sin(angle) * radius * ringFactor,
    };
  });

  const idxById = new Map<string, number>();
  pos.forEach((n, idx) => idxById.set(n.id, idx));

  // Lightweight Fruchterman-Reingold style relaxation (deterministic, fast)
  const iterations = 90;
  const k = Math.sqrt((width * height) / Math.max(1, nodes.length)) * 0.68;

  for (let iter = 0; iter < iterations; iter++) {
    const dx = new Array<number>(pos.length).fill(0);
    const dy = new Array<number>(pos.length).fill(0);
    const temp = (1 - iter / iterations) * 28;

    // Repulsive forces
    for (let i = 0; i < pos.length; i++) {
      for (let j = i + 1; j < pos.length; j++) {
        const vx = pos[i].x - pos[j].x;
        const vy = pos[i].y - pos[j].y;
        const dist = Math.max(12, Math.hypot(vx, vy));
        const force = (k * k) / dist;
        const fx = (vx / dist) * force;
        const fy = (vy / dist) * force;
        dx[i] += fx;
        dy[i] += fy;
        dx[j] -= fx;
        dy[j] -= fy;
      }
    }

    // Attractive forces along edges
    for (const e of edges) {
      const sIdx = idxById.get(e.source);
      const tIdx = idxById.get(e.target);
      if (sIdx === undefined || tIdx === undefined) continue;
      const vx = pos[sIdx].x - pos[tIdx].x;
      const vy = pos[sIdx].y - pos[tIdx].y;
      const dist = Math.max(8, Math.hypot(vx, vy));
      const force = (dist * dist) / k;
      const fx = (vx / dist) * force * 0.55;
      const fy = (vy / dist) * force * 0.55;
      dx[sIdx] -= fx;
      dy[sIdx] -= fy;
      dx[tIdx] += fx;
      dy[tIdx] += fy;
    }

    // Gentle center gravity + bounded displacement
    for (let i = 0; i < pos.length; i++) {
      dx[i] += (cx - pos[i].x) * 0.04;
      dy[i] += (cy - pos[i].y) * 0.04;
      const mag = Math.max(1, Math.hypot(dx[i], dy[i]));
      pos[i].x = Math.min(
        width - 68,
        Math.max(68, pos[i].x + (dx[i] / mag) * Math.min(mag, temp))
      );
      pos[i].y = Math.min(
        height - 52,
        Math.max(52, pos[i].y + (dy[i] / mag) * Math.min(mag, temp))
      );
    }
  }

  return pos;
}

export function KnowledgeGraphExplorer({
  graph,
  omniResult,
  activeClaim,
}: KnowledgeGraphExplorerProps) {
  const [zoom, setZoom] = useState(1);
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null);
  const [showCypher, setShowCypher] = useState(false);
  const [filterSemanticOnly, setFilterSemanticOnly] = useState(true);
  const dragRef = useRef<{ active: boolean; startX: number; startY: number }>({
    active: false,
    startX: 0,
    startY: 0,
  });

  const canvasW = 760;
  const canvasH = 540;

  // Collect entities & relations traversed during the active OmniGraphRAG query
  const { traversedNodeIds, claimPathNodeLabels, traversedChunkIds } = useMemo(() => {
    const nodeIds = new Set<string>();
    const claimLabels = new Set<string>();
    const chunkIds = new Set<string>();

    if (omniResult) {
      omniResult.matched_query_entities.forEach((name) =>
        nodeIds.add(name.toLowerCase())
      );
      omniResult.results.forEach((r) => {
        chunkIds.add(r.chunk_id);
        r.attribution.graph_paths.forEach((gp) => {
          gp.path.forEach((p) => nodeIds.add(p.toLowerCase()));
        });
      });
    }

    if (activeClaim?.graph_path) {
      activeClaim.graph_path.split("->").forEach((seg) => {
        const trimmed = seg.trim().toLowerCase();
        if (trimmed) {
          claimLabels.add(trimmed);
          nodeIds.add(trimmed);
        }
      });
    }
    if (activeClaim?.supporting_chunk_id) {
      chunkIds.add(activeClaim.supporting_chunk_id);
    }

    return {
      traversedNodeIds: nodeIds,
      claimPathNodeLabels: claimLabels,
      traversedChunkIds: chunkIds,
    };
  }, [omniResult, activeClaim]);

  // Filter out noisy pure SECTION / generic co-occurrence clutter when semantic view is active
  const { visibleNodes, visibleEdges } = useMemo(() => {
    if (!graph) return { visibleNodes: [], visibleEdges: [] };

    let nodes = graph.nodes.filter((n) => n.entity_type !== "SECTION");
    if (nodes.length === 0) nodes = graph.nodes;

    // Cap to top 34 most connected / query-relevant nodes for crisp visual clarity
    nodes = [...nodes]
      .sort((a, b) => {
        const aHit = traversedNodeIds.has(a.id) || traversedNodeIds.has(a.label.toLowerCase()) ? 1 : 0;
        const bHit = traversedNodeIds.has(b.id) || traversedNodeIds.has(b.label.toLowerCase()) ? 1 : 0;
        return bHit - aHit || b.degree - a.degree || b.mention_count - a.mention_count;
      })
      .slice(0, 32);

    const keepIds = new Set(nodes.map((n) => n.id));
    let edges = graph.edges.filter(
      (e) => keepIds.has(e.source) && keepIds.has(e.target)
    );

    if (filterSemanticOnly) {
      const typedEdges = edges.filter((e) => KEY_RELATIONS.has(e.relation));
      if (typedEdges.length >= 3) {
        edges = typedEdges;
      }
    }

    return { visibleNodes: nodes, visibleEdges: edges };
  }, [graph, traversedNodeIds, filterSemanticOnly]);

  const positionedNodes = useMemo(
    () =>
      computeDeterministicForceLayout(
        visibleNodes,
        visibleEdges,
        canvasW,
        canvasH
      ),
    [visibleNodes, visibleEdges]
  );

  const nodeMap = useMemo(() => {
    const m = new Map<string, PositionedNode>();
    positionedNodes.forEach((n) => m.set(n.id, n));
    return m;
  }, [positionedNodes]);

  useEffect(() => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
  }, [graph?.node_count]);

  const isNodeTraversed = (n: PositionedNode) =>
    traversedNodeIds.has(n.id) ||
    traversedNodeIds.has(n.label.toLowerCase()) ||
    n.chunk_ids.some((cid) => traversedChunkIds.has(cid));

  const isNodeInActiveClaim = (n: PositionedNode) =>
    claimPathNodeLabels.has(n.id) ||
    claimPathNodeLabels.has(n.label.toLowerCase()) ||
    (activeClaim?.claim
      ? activeClaim.claim.toLowerCase().includes(n.label.toLowerCase())
      : false);

  const latestCypher =
    omniResult?.cypher_traces?.[0] ?? graph?.cypher_traces?.[0] ?? null;

  return (
    <section className="flex flex-col h-full bg-slate-950/50 border-r border-slate-800/80 overflow-hidden relative">
      {/* Header Controls */}
      <div className="p-4 border-b border-slate-800/80 bg-slate-900/40 flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2">
          <Compass className="w-4 h-4 text-emerald-400" />
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
            Interactive Knowledge Graph Explorer
          </h2>
          {graph && (
            <span className="text-[10px] font-mono px-2 py-0.5 rounded-full bg-slate-900 border border-slate-800 text-slate-400">
              {graph.node_count} nodes · {graph.edge_count} triples
            </span>
          )}
        </div>

        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => setFilterSemanticOnly((v) => !v)}
            className={`px-2 py-1 rounded-md text-[10px] font-medium border transition ${
              filterSemanticOnly
                ? "bg-indigo-500/15 border-indigo-500/40 text-indigo-300"
                : "bg-slate-900 border-slate-800 text-slate-400"
            }`}
          >
            {filterSemanticOnly ? "Causal Edges" : "All Edges"}
          </button>
          <button
            type="button"
            onClick={() => setShowCypher((v) => !v)}
            className={`flex items-center gap-1 px-2 py-1 rounded-md text-[10px] font-medium border transition ${
              showCypher
                ? "bg-emerald-500/15 border-emerald-500/40 text-emerald-300"
                : "bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200"
            }`}
          >
            <Code2 className="w-3 h-3" />
            Cypher
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.min(2.2, +(z + 0.2).toFixed(2)))}
            className="p-1 rounded-md bg-slate-900 border border-slate-800 text-slate-400 hover:text-white"
            title="Zoom in"
          >
            <ZoomIn className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setZoom((z) => Math.max(0.55, +(z - 0.2).toFixed(2)))}
            className="p-1 rounded-md bg-slate-900 border border-slate-800 text-slate-400 hover:text-white"
            title="Zoom out"
          >
            <ZoomOut className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => {
              setZoom(1);
              setPan({ x: 0, y: 0 });
            }}
            className="p-1 rounded-md bg-slate-900 border border-slate-800 text-slate-400 hover:text-white"
            title="Reset view"
          >
            <Maximize2 className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>

      {/* Interactive SVG Graph Canvas */}
      <div
        className="flex-1 relative overflow-hidden cursor-grab active:cursor-grabbing select-none"
        onMouseDown={(e) => {
          dragRef.current = {
            active: true,
            startX: e.clientX - pan.x,
            startY: e.clientY - pan.y,
          };
        }}
        onMouseMove={(e) => {
          if (!dragRef.current.active) return;
          setPan({
            x: e.clientX - dragRef.current.startX,
            y: e.clientY - dragRef.current.startY,
          });
        }}
        onMouseUp={() => {
          dragRef.current.active = false;
        }}
        onMouseLeave={() => {
          dragRef.current.active = false;
        }}
      >
        {!graph || graph.node_count === 0 ? (
          <div className="h-full flex flex-col items-center justify-center text-center p-8 space-y-2.5">
            <div className="h-12 w-12 rounded-2xl bg-indigo-500/10 border border-indigo-500/30 flex items-center justify-center">
              <Network className="w-6 h-6 text-indigo-400" />
            </div>
            <p className="text-xs font-medium text-slate-300">
              Knowledge Graph Empty
            </p>
            <p className="text-[11px] text-slate-500 max-w-xs">
              Click{" "}
              <span className="text-indigo-300 font-medium">
                Load Sample Microservices & Incident Docs
              </span>{" "}
              in the top bar to extract{" "}
              <code className="text-emerald-400">(Subject)-[RELATION]-&gt;(Object)</code>{" "}
              triples.
            </p>
          </div>
        ) : (
          <svg
            viewBox={`0 0 ${canvasW} ${canvasH}`}
            className="w-full h-full"
          >
            <defs>
              <filter id="neonEmeraldGlow" x="-40%" y="-40%" width="180%" height="180%">
                <feGaussianBlur stdDeviation="4" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
              <filter id="neonIndigoGlow" x="-40%" y="-40%" width="180%" height="180%">
                <feGaussianBlur stdDeviation="3.5" result="blur" />
                <feMerge>
                  <feMergeNode in="blur" />
                  <feMergeNode in="SourceGraphic" />
                </feMerge>
              </filter>
              <marker
                id="arrow-emerald"
                viewBox="0 0 10 10"
                refX="20"
                refY="5"
                markerWidth="5"
                markerHeight="5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#34d399" />
              </marker>
              <marker
                id="arrow-indigo"
                viewBox="0 0 10 10"
                refX="20"
                refY="5"
                markerWidth="5"
                markerHeight="5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#818cf8" />
              </marker>
              <marker
                id="arrow-muted"
                viewBox="0 0 10 10"
                refX="20"
                refY="5"
                markerWidth="4.5"
                markerHeight="4.5"
                orient="auto-start-reverse"
              >
                <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569" />
              </marker>
            </defs>

            <g
              transform={`translate(${pan.x}, ${pan.y}) scale(${zoom})`}
              style={{ transformOrigin: "center" }}
            >
              {/* Directed Relationship Edges */}
              {visibleEdges.map((edge) => {
                const src = nodeMap.get(edge.source);
                const dst = nodeMap.get(edge.target);
                if (!src || !dst) return null;

                const claimActive =
                  isNodeInActiveClaim(src) && isNodeInActiveClaim(dst);
                const queryActive =
                  claimActive ||
                  (isNodeTraversed(src) && isNodeTraversed(dst));

                const strokeColor = claimActive
                  ? "#10b981"
                  : queryActive
                  ? "#6366f1"
                  : "rgba(71, 85, 105, 0.45)";

                const midX = (src.x + dst.x) / 2;
                const midY = (src.y + dst.y) / 2;

                return (
                  <g key={edge.id}>
                    <line
                      x1={src.x}
                      y1={src.y}
                      x2={dst.x}
                      y2={dst.y}
                      stroke={strokeColor}
                      strokeWidth={claimActive ? 2.6 : queryActive ? 2.0 : 1.1}
                      markerEnd={
                        claimActive
                          ? "url(#arrow-emerald)"
                          : queryActive
                          ? "url(#arrow-indigo)"
                          : "url(#arrow-muted)"
                      }
                      filter={
                        claimActive
                          ? "url(#neonEmeraldGlow)"
                          : queryActive
                          ? "url(#neonIndigoGlow)"
                          : undefined
                      }
                      className={claimActive || queryActive ? "animate-edge-flow" : ""}
                    />
                    {(queryActive ||
                      edge.relation === "DEPENDS_ON" ||
                      edge.relation === "CAUSED_BY" ||
                      edge.relation === "MITIGATED_BY") && (
                      <g transform={`translate(${midX}, ${midY})`}>
                        <rect
                          x={-38}
                          y={-8}
                          width={76}
                          height={15}
                          rx={4}
                          fill="#05070e"
                          fillOpacity={0.88}
                          stroke={
                            claimActive
                              ? "rgba(16, 185, 129, 0.65)"
                              : queryActive
                              ? "rgba(99, 102, 241, 0.65)"
                              : "rgba(51, 65, 85, 0.7)"
                          }
                          strokeWidth={0.8}
                        />
                        <text
                          textAnchor="middle"
                          dy="3"
                          fontSize="7.5"
                          fontFamily="monospace"
                          fill={
                            claimActive
                              ? "#6ee7b7"
                              : queryActive
                              ? "#a5b4fc"
                              : "#94a3b8"
                          }
                        >
                          {edge.relation}
                        </text>
                      </g>
                    )}
                  </g>
                );
              })}

              {/* Entity Nodes */}
              {positionedNodes.map((node) => {
                const claimSpot = isNodeInActiveClaim(node);
                const traversed = isNodeTraversed(node);
                const isHovered = hoveredNodeId === node.id;

                const isError = node.entity_type === "ERROR_CODE";
                const fill = claimSpot
                  ? "#10b981"
                  : traversed
                  ? "#6366f1"
                  : isError
                  ? "#f43f5e"
                  : "#1e293b";

                const ringStroke = claimSpot
                  ? "#6ee7b7"
                  : traversed
                  ? "#a5b4fc"
                  : isError
                  ? "#fda4af"
                  : "#475569";

                const radius = claimSpot ? 12 : traversed ? 10.5 : 8;

                return (
                  <g
                    key={node.id}
                    transform={`translate(${node.x}, ${node.y})`}
                    onMouseEnter={() => setHoveredNodeId(node.id)}
                    onMouseLeave={() => setHoveredNodeId(null)}
                    className="cursor-pointer"
                  >
                    {(claimSpot || traversed) && (
                      <circle
                        r={radius + 6}
                        fill={
                          claimSpot
                            ? "rgba(16, 185, 129, 0.18)"
                            : "rgba(99, 102, 241, 0.18)"
                        }
                      />
                    )}
                    <circle
                      r={radius}
                      fill={fill}
                      stroke={ringStroke}
                      strokeWidth={claimSpot || isHovered ? 2.4 : 1.5}
                      filter={
                        claimSpot
                          ? "url(#neonEmeraldGlow)"
                          : traversed
                          ? "url(#neonIndigoGlow)"
                          : undefined
                      }
                    />
                    <text
                      y={radius + 13}
                      textAnchor="middle"
                      fontSize={claimSpot || traversed ? "10" : "9"}
                      fontWeight={claimSpot || traversed ? "600" : "400"}
                      fill={
                        claimSpot
                          ? "#ecfdf5"
                          : traversed
                          ? "#e0e7ff"
                          : "#94a3b8"
                      }
                    >
                      {node.label.length > 24
                        ? `${node.label.slice(0, 22)}…`
                        : node.label}
                    </text>
                  </g>
                );
              })}
            </g>
          </svg>
        )}

        {/* Bottom Floating Legend */}
        <div className="absolute bottom-3 left-3 right-3 flex flex-wrap items-center justify-between gap-2 pointer-events-none">
          <div className="flex flex-wrap items-center gap-3 px-3 py-1.5 rounded-lg bg-slate-950/90 border border-slate-800/90 text-[10px] text-slate-300">
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-400 shadow-neon-emerald" />
              Selected Claim Path
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-indigo-500 shadow-neon-indigo" />
              2-Hop Query Subgraph
            </span>
            <span className="flex items-center gap-1.5">
              <span className="h-2.5 w-2.5 rounded-full bg-rose-500" />
              Error Fault Node
            </span>
          </div>

          <div className="px-2.5 py-1 rounded-lg bg-slate-950/90 border border-slate-800 text-[10px] font-mono text-slate-400">
            DEPENDS_ON · CAUSED_BY · MITIGATED_BY
          </div>
        </div>
      </div>

      {/* Collapsible Live Cypher Query Trace Drawer */}
      {showCypher && (
        <div className="border-t border-slate-800 bg-slate-950 p-3 space-y-1.5">
          <div className="flex items-center justify-between text-[10px]">
            <span className="font-semibold uppercase tracking-wider text-emerald-400">
              Cypher Traversal Trace ({latestCypher?.executed_on ?? "networkx_mirror"})
            </span>
            <span className="font-mono text-slate-500">
              {latestCypher ? `${latestCypher.elapsed_ms}ms` : "idle"}
            </span>
          </div>
          <pre className="text-[10px] font-mono text-indigo-200 bg-slate-900/90 border border-slate-800 rounded-lg p-2.5 overflow-x-auto">
            {latestCypher
              ? `${latestCypher.cypher}\n// params: ${JSON.stringify(
                  latestCypher.parameters
                )}`
              : "MATCH (seed:Entity)-[r:RELATES*1..2]-(neighbor:Entity) RETURN seed, r, neighbor"}
          </pre>
        </div>
      )}
    </section>
  );
}
