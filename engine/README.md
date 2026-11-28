# OmniGraphRAG Engine

Production-grade FastAPI backend implementing verifiable **3-way Hybrid Retrieval** (Dense Semantic + Sparse BM25 + Multi-hop Knowledge Graph) fused via **Reciprocal Rank Fusion (RRF)** (`k = 60`), **Neo4j / Persistent MultiDiGraph** triple storage, **Superlinked-style Multi-Attribute Scoring**, and **Claim-Level Mathematical Grounding Verification**.

## Architecture

- **`app/chunker.py`** — Structure-aware document chunker for **Markdown**, **Plain Text**, **JSON/JSONL**, and **Source Code** with exact character-offset verifiability (`raw_content[char_start:char_end] == chunk.text`).
- **`app/graph_store.py`** — Extracts directed `(Subject Entity) -[RELATION]-> (Object Entity)` triples via Gemini (`GEMINI_API_KEY`) or deterministic verb/co-occurrence fallback, persisting to **Neo4j** (`NEO4J_URI`) with automatic fallback/mirroring to a disk-backed `networkx.MultiDiGraph` and `get_subgraph` Cypher traces.
- **`app/adapters/superlinked_idx.py`** — Pluggable multi-attribute composite vector scorer (`ENABLE_MULTI_ATTRIBUTE_SCORING=true`) combining semantic similarity, exponential recency decay, and document authority weights.
- **`app/hybrid_retriever.py`** — 3-way hybrid retrieval & Reciprocal Rank Fusion (`score = sum(1 / (k + rank))`, `k = 60`).
- **`app/verifier.py`** — Decomposes generated answers into atomic factual claims, classifies each as `VERIFIED`, `PARTIAL` (with `graph_path`), or `UNSUPPORTED`, extracts exact source `highlighted_span`s, computes `faithfulness_score` (%), and rewrites/flags unsupported claims when `strict_grounding=true`.
- **`app/main.py`** — FastAPI service exposing `POST /api/ingest`, `POST /api/query`, `GET /api/graph`, `GET /api/metrics`, and `GET /health`.

## Quickstart

```powershell
cd engine
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
