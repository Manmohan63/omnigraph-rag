# OmniGraphRAG — Verifiable Intelligence Studio

Next.js 14 (App Router, TypeScript, Tailwind CSS, Lucide Icons) 3-pane workspace connected to the OmniGraphRAG FastAPI `/engine` (`http://localhost:8000`).

## 3-Pane Studio Layout

1. **Top Bar & One-Click Enterprise Corpus**: Loads 5 realistic microservice architecture specs, SEV-1 incident post-mortems, and JSON API changelogs into `/engine` (`POST /api/ingest`).
2. **Left Pane — Side-by-Side Comparison (`Naive Vector RAG` vs `OmniGraphRAG`)**: Executes simultaneous dual queries (`mode: "naive_vector"` vs `mode: "omnigraph"`) showing Naive RAG missing 2-hop service dependencies while OmniGraphRAG resolves them with a high-confidence Faithfulness badge.
3. **Center Pane — Interactive Knowledge Graph Explorer**: Force-directed SVG graph illuminating traversed entities and `DEPENDS_ON`, `CAUSED_BY`, and `MITIGATED_BY` edges in neon indigo & emerald, complete with zoom/pan controls and live Cypher query traces.
4. **Right Pane — Claim-by-Claim Citation Inspector**: Clicking any sentence in the OmniGraphRAG answer highlights the exact verbatim source span (`highlighted_span`) and multi-hop `graph_path` in real time.

## Quickstart

```powershell
# 1. Start the FastAPI Engine on :8000
cd ../engine
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000

# 2. Start the Next.js 14 Studio on :3000
cd ../studio
npm install
npm run dev
```
