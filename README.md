# OmniGraphRAG

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](./engine)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](./engine/app/main.py)
[![Next.js 14](https://img.shields.io/badge/Next.js-14_App_Router-000000?logo=next.js&logoColor=white)](./studio)
[![Neo4j & NetworkX](https://img.shields.io/badge/Graph-Neo4j_%7C_MultiDiGraph-018BFF?logo=neo4j&logoColor=white)](./engine/app/graph_store.py)
[![Retrieval](https://img.shields.io/badge/Hybrid_RRF-Dense_%2B_BM25_%2B_2--Hop_Graph-10B981)](./engine/app/hybrid_retriever.py)
[![Tests](https://img.shields.io/badge/Pytest-12_Passed-22C55E?logo=pytest&logoColor=white)](./engine/tests/test_omnigraph_engine.py)

**OmniGraphRAG** is a production-grade, mathematically verifiable **3-Way Hybrid Retrieval & Knowledge-Graph RAG** engine paired with a 3-pane **Verifiable Intelligence Studio**.

Unlike naive dense-only vector RAG—which misses multi-hop service dependencies and silently hallucinates error codes—OmniGraphRAG fuses **Dense Embeddings** (`Gemini text-embedding-004` with offline `TF-IDF/SVD` fallback), **Sparse Lexical Search** (`rank-bm25`), and **1/2-Hop Knowledge Graph Expansion** (`Neo4j` + disk-persisted `networkx.MultiDiGraph`) via **Reciprocal Rank Fusion (`k = 60`)**, then decomposes and verifies every generated claim down to the **exact verbatim source character span** and **multi-hop graph path**.

---

## System Architecture

```mermaid
flowchart LR
    Docs["Docs (Markdown, JSON, Code, Text)"] --> Chunker["Structure-Aware Chunker (Exact Char Offsets + Parent Headers)"]
    Chunker --> DenseIdx["Dense Index (Gemini text-embedding-004 / TF-IDF+SVD)"]
    Chunker --> BM25Idx["Sparse Index (rank-bm25 Error-Code Tokenizer)"]
    Chunker --> GraphIdx["GraphStore (Neo4j + Persistent MultiDiGraph Triples)"]

    Query["User Query"] --> DenseIdx
    Query --> BM25Idx
    Query --> GraphIdx

    DenseIdx --> RRF["Reciprocal Rank Fusion (k = 60)"]
    BM25Idx --> RRF
    GraphIdx -->|"1-Hop & 2-Hop Paths + Cypher Trace"| RRF

    RRF --> MultiAttr["Superlinked Multi-Attribute Scorer (Semantic + Recency + Authority)"]
    MultiAttr --> Gen["Grounded Generator"]
    Gen --> Verifier["Atomic Claim Verifier & Strict Grounding Gate"]
    Verifier --> Studio["3-Pane Verifiable Intelligence Studio (:3000)"]
```

> Deep-dive engineering notes and Mermaid pipelines: **[`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md)**

---

## Core Capabilities

| Layer | Module | Highlights |
| :--- | :--- | :--- |
| **Structure-Aware Ingestion** | [`engine/app/chunker.py`](./engine/app/chunker.py) | Parses Markdown (protecting code fences), JSON/JSONL key paths, code `class`/`def` scopes, and plain text while guaranteeing `raw[char_start:char_end] == chunk.text`. |
| **3-Way Hybrid RRF** | [`engine/app/hybrid_retriever.py`](./engine/app/hybrid_retriever.py) | Fuses Dense + `rank-bm25` + 2-Hop Graph via $\sum \frac{1}{60 + \text{rank}_m(d)}$ with full per-chunk modality attribution. |
| **Neo4j & MultiDiGraph Store** | [`engine/app/graph_store.py`](./engine/app/graph_store.py) | Extracts `(Subject) -[RELATION]-> (Object)` triples (`DEPENDS_ON`, `CAUSED_BY`, `MITIGATED_BY`), writes Cypher to Neo4j when `NEO4J_URI` is set, and mirrors/persists to disk offline. |
| **Multi-Attribute Vector Track** | [`engine/app/adapters/superlinked_idx.py`](./engine/app/adapters/superlinked_idx.py) | Pluggable composite vector space (`ENABLE_MULTI_ATTRIBUTE_SCORING=true`) blending semantic relevance, exponential half-life recency decay, and document authority tiers. |
| **Mathematical Claim Verifier** | [`engine/app/verifier.py`](./engine/app/verifier.py) | Decomposes answers into atomic claims (`VERIFIED`, `PARTIAL`, `UNSUPPORTED`), enforces unattested error-code/number gates, computes `faithfulness_score` (%), and auto-rewrites hallucinations when `strict_grounding=true`. |
| **Verifiable Intelligence Studio** | [`studio/`](./studio) | Next.js 14 + TypeScript + Tailwind 3-pane workbench with one-click enterprise corpus loading, side-by-side Naive RAG vs. OmniGraphRAG comparison, neon interactive graph explorer, and real-time source-span citation highlighting. |

---

## Quickstart

### Option A: One-Command Docker Compose

```bash
cp .env.example .env
docker compose up --build
```
- **Studio UI**: `http://localhost:3000`
- **FastAPI Engine & OpenAPI Docs**: `http://localhost:8000/docs`
- *(Optional)* Launch with containerized **Neo4j 5**: `docker compose --profile neo4j up --build`

### Option B: Local Development (Zero API Keys Required Offline)

**1. Start the FastAPI Engine (`:8000`)**
```powershell
cd engine
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

**2. Start the Verifiable Intelligence Studio (`:3000`)**
```powershell
cd studio
npm install
npm run dev
```

Open `http://localhost:3000` and click **"Load Sample Microservices & Incident Docs"** in the top bar to ingest the 5-document enterprise corpus and run the live 2-hop comparison immediately.

### Environment Variables (Optional Upgrades)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(unset)* | Enables `text-embedding-004`, Gemini triple extraction, and Gemini 2.5 Flash generation. Automatically falls back to local `TF-IDF/SVD` + deterministic triple/answer synthesis when unset. |
| `NEO4J_URI` | *(unset)* | Connects `GraphStore` to Neo4j (`bolt://...` / `neo4j+s://...`). Falls back automatically to disk-persisted `networkx.MultiDiGraph`. |
| `ENABLE_MULTI_ATTRIBUTE_SCORING` | `true` | Activates Superlinked-style `(semantic, recency, authority)` composite scoring. |
| `STRICT_GROUNDING` | `true` | Automatically prunes/flags `UNSUPPORTED` claims and unattested query premises. |

---

## Benchmark Results (`benchmarks/rag_eval.py`)

Evaluated across **13 enterprise documents** (4 microservice dependency chains + 3 lexical distractors) and **20 test queries** (**14 multi-hop & exact error-code queries** + **6 adversarial false-premise hallucination traps**):

| Metric | Naive Dense-Only RAG | OmniGraphRAG (3-Way RRF + Verifier) | Delta |
| :--- | :---: | :---: | :---: |
| **1. Multi-Hop Recall@5 (%)** | 77.4% | **92.9%** | `+15.5%` |
| **2. Mean Reciprocal Rank (MRR)** | 0.571 | **0.702** | `+0.131` |
| **3. Citation Faithfulness / Hallucination Catch Rate (%)** | 73.2% / 0.0% | **88.2% / 100.0%** | `+15.0% / +100.0%` |
| **4. End-to-End Query + Verification Latency (p50 / p95 ms)** | 23.13 / 39.92 ms | **30.34 / 62.28 ms** | `+7.21 ms (p50)` |

Reproduce locally anytime (see full per-question audit in [`benchmarks/BENCHMARK_RESULTS.md`](./benchmarks/BENCHMARK_RESULTS.md)):

```powershell
python benchmarks/rag_eval.py
```

---

## API Reference (`/engine`)

- `POST /api/ingest` — Structure-aware single/batch document ingestion, triple extraction, and 3-way indexing.
- `POST /api/query` — 3-way RRF hybrid retrieval (`mode: "omnigraph" | "naive_vector"`), multi-attribute re-scoring, grounded generation, and atomic claim verification.
- `GET /api/graph` — Full Knowledge Graph JSON (or `?entities=...&hops=2` subgraph) with parameterized Cypher traces for visualization.
- `GET /api/metrics` — Corpus breakdown, graph topology stats, p50/p95 stage latencies, faithfulness averages, and retriever consensus telemetry.
- `GET /health` — Readiness and active backend probe.

---

## Repository Structure

```text
omnigraph-rag/
├── engine/                       # FastAPI Hybrid Retrieval & Knowledge Graph Backend
│   ├── app/
│   │   ├── adapters/
│   │   │   └── superlinked_idx.py  # Multi-attribute (semantic + recency + authority) scorer
│   │   ├── chunker.py              # Offset-exact Markdown, JSON, Code, & Text chunker
│   │   ├── graph_store.py          # Neo4j + persistent MultiDiGraph triple engine
│   │   ├── hybrid_retriever.py     # Dense + BM25 + 2-Hop Graph RRF (k=60) retriever
│   │   ├── verifier.py             # Atomic claim decomposer & mathematical grounding verifier
│   │   ├── generator.py            # Citation-grounded LLM / extractive synthesizer
│   │   └── main.py                 # FastAPI endpoints & telemetry
│   ├── tests/
│   │   └── test_omnigraph_engine.py
│   └── Dockerfile
├── studio/                       # Next.js 14 Verifiable Intelligence Studio (3-Pane UI)
│   ├── src/
│   │   ├── app/                    # App Router layout, dark-mode theme, & 3-pane workspace
│   │   ├── components/             # TopBar, ComparisonPane, KnowledgeGraphExplorer, CitationInspector
│   │   └── lib/                    # Typed API client & 5-doc Enterprise Sample Corpus
│   └── Dockerfile
├── benchmarks/
│   ├── rag_eval.py               # 20-question multi-hop & adversarial RAG evaluation suite
│   └── BENCHMARK_RESULTS.md      # Generated benchmark report
├── docs/
│   └── ARCHITECTURE.md           # Mermaid retrieval & claim-verification architecture specs
└── docker-compose.yml            # Turnkey multi-container orchestration
```

## Run Verification Suite

```powershell
# Backend unit & integration tests (12 tests)
cd engine && python -m pytest -v

# Studio TypeScript & production build check
cd ../studio && npm run build
```
