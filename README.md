# OmniGraphRAG

[![Live Studio Demo](https://img.shields.io/badge/Live_Demo-GitHub_Pages-6366F1?logo=github&logoColor=white)](https://manmohan63.github.io/omnigraph-rag/)
[![Sentry AI Agent Tracing](https://img.shields.io/badge/Sentry-gen__ai.*_Agent_Tracing-362D59?logo=sentry&logoColor=white)](./engine/app/observability/sentry_tracing.py)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](./engine)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)](./engine/app/main.py)
[![Next.js 14](https://img.shields.io/badge/Next.js-14_App_Router-000000?logo=next.js&logoColor=white)](./studio)
[![Tests](https://img.shields.io/badge/Pytest-14_Passed-22C55E?logo=pytest&logoColor=white)](./engine/tests)
[![License: MIT](https://img.shields.io/badge/License-MIT-F59E0B.svg)](./LICENSE)

> **Live Always-On Interactive Studio**: **[https://manmohan63.github.io/omnigraph-rag/](https://manmohan63.github.io/omnigraph-rag/)**

**OmniGraphRAG** is a production-grade, mathematically verifiable **3-Way Hybrid Retrieval & Knowledge-Graph RAG** engine instrumented with **Sentry AI Agent Monitoring (`gen_ai.*`)** and paired with an interactive **Verifiable Intelligence & Sentry Trace Waterfall Studio**.

![OmniGraphRAG Verifiable Intelligence Studio & Sentry AI Agent Waterfall](./docs/images/studio-3pane-sentry-overview.png)

Unlike naive dense-only vector RAG—which misses multi-hop service dependencies and silently hallucinates error codes—OmniGraphRAG fuses **Dense Embeddings** (`Gemini text-embedding-004` with offline `TF-IDF/SVD` fallback), **Sparse Lexical Search** (`rank-bm25`), and **1/2-Hop Knowledge Graph Expansion** (`Neo4j` + disk-persisted `networkx.MultiDiGraph`) via **Reciprocal Rank Fusion (`k = 60`)**, verifies every generated sentence down to the **exact verbatim source character span**, and traces every model & tool span with **Sentry AI Agent Monitoring**.

---

## System Architecture

```mermaid
flowchart LR
    Docs["Docs (Markdown, JSON, Code, Text)"] --> Chunker["Structure-Aware Chunker (Exact Char Offsets + Parent Headers)"]
    Chunker --> DenseIdx["Dense Index (Gemini text-embedding-004 / TF-IDF+SVD)"]
    Chunker --> BM25Idx["Sparse Index (rank-bm25 Error-Code Tokenizer)"]
    Chunker --> GraphIdx["GraphStore (Neo4j + Persistent MultiDiGraph Triples)"]

    Query["User Query"] --> Tracer["Sentry Root Agent Span (gen_ai.invoke_agent)"]
    Tracer --> DenseIdx
    Tracer --> BM25Idx
    Tracer --> GraphIdx

    DenseIdx --> RRF["Reciprocal Rank Fusion (k = 60) + Superlinked Multi-Attr"]
    BM25Idx --> RRF
    GraphIdx -->|"Hub-Pruned 1/2-Hop Paths + Cypher"| RRF

    RRF --> Gen["Grounded Generator (gen_ai.chat)"]
    Gen --> Verifier["Mathematical Claim Verifier (gen_ai.execute_tool)"]
    Verifier --> Studio["4-Pane Intelligence & Sentry Waterfall Studio"]
```

> Deep-dive engineering notes: **[`docs/ARCHITECTURE.md`](./docs/ARCHITECTURE.md)** · Sentry Agent Tracing case study: **[`docs/DEV_TO_SUBMISSION.md`](./docs/DEV_TO_SUBMISSION.md)**

---

## Sentry AI Agent Tracing & `-75.7%` P95 Optimization Case Study

Every query through `POST /api/query` is instrumented in [`engine/app/observability/sentry_tracing.py`](./engine/app/observability/sentry_tracing.py) using Sentry's `gen_ai.*` semantic conventions (`gen_ai.invoke_agent`, 5x `gen_ai.execute_tool` tool spans, `gen_ai.embeddings`, and `gen_ai.chat` with full input/output token accounting) plus a **Dual-Sink Local Trace Ring Buffer** (`GET /api/traces/recent` & `POST /api/traces/simulate-bottleneck`).

![Sentry Parallel Waterfall Optimization](./docs/images/sentry-waterfall-parallel-optimized.png)

Using Sentry span waterfalls on a 68-document (`4,318`-triple) microservice mesh workload ([`benchmarks/trace_optimization_benchmark.py`](./benchmarks/trace_optimization_benchmark.py)), we uncovered and fixed a quadratic 2-hop hub fan-out explosion, redundant Pydantic subgraph materialization, and serialized retrieval execution:

| Sentry Trace Metric | Before (`legacy_sequential_unpruned_bfs`) | After (`optimized_parallel_hub_pruned`) | Improvement |
| :--- | :---: | :---: | :---: |
| **End-to-End Agent P50 Latency** | 134.70 ms | **38.45 ms** | **`-71.5%`** |
| **End-to-End Agent P95 Latency** | 307.96 ms | **74.86 ms** | **`-75.7%`** |
| **`bm25_lexical_retriever` Avg Span** | 18.53 ms | **0.62 ms** | **`-96.6%`** |
| **`knowledge_graph_2hop_expander` Avg Span** | 89.27 ms | **3.67 ms** | **`-95.9%`** |
| **2-Hop Triples Traversed / Query** | 1458.4 | **51.5** | **`-96.5%`** |
| **Multi-Hop Recall@5 Accuracy** | 95.2% | **95.2%** | `+0.0%` (Zero Recall Loss) |
| **Hallucinations Caught (`mathematical_claim_verifier`)** | 6/6 (100.0%) | **6/6 (100.0%)** | `100.0% Blocked` |

![Sentry Hallucination Verifier Span](./docs/images/sentry-hallucination-verifier-span.png)

---

## Multi-Hop Accuracy Benchmark (`benchmarks/rag_eval.py`)

Evaluated across **13 enterprise documents** and **20 test queries** (**14 multi-hop & exact error-code queries** + **6 adversarial false-premise hallucination traps**):

| Metric | Naive Dense-Only RAG | OmniGraphRAG (3-Way RRF + Verifier) | Delta |
| :--- | :---: | :---: | :---: |
| **1. Multi-Hop Recall@5 (%)** | 77.4% | **92.9%** | `+15.5%` |
| **2. Mean Reciprocal Rank (MRR)** | 0.571 | **0.702** | `+0.131` |
| **3. Citation Faithfulness / Hallucination Catch Rate (%)** | 73.2% / 0.0% | **88.2% / 100.0%** | `+15.0% / +100.0%` |
| **4. End-to-End Query + Verification Latency (p50 / p95 ms)** | 23.13 / 39.92 ms | **30.34 / 62.28 ms** | `+7.21 ms (p50)` |

---

## Quickstart

### Option A: Instant Live Demo (No Setup)
Visit **[https://manmohan63.github.io/omnigraph-rag/](https://manmohan63.github.io/omnigraph-rag/)** in any browser.

### Option B: Docker Compose (`engine` + `studio`)
```bash
cp .env.example .env
docker compose up --build
```
- **Studio UI**: `http://localhost:3000`
- **FastAPI Engine & OpenAPI Docs**: `http://localhost:8000/docs`

### Option C: Local Development (Zero API Keys Required Offline)

```powershell
# 1. Start FastAPI Engine (:8000)
cd engine
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload

# 2. Start Verifiable Intelligence Studio (:3000)
cd ../studio
npm install
npm run dev
```

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SENTRY_DSN` | *(unset)* | Emits real `sentry-sdk` `gen_ai.*` agent transactions to Sentry while mirroring to the local Dual-Sink Ring Buffer (`GET /api/traces/recent`). |
| `GEMINI_API_KEY` | *(unset)* | Enables `text-embedding-004`, Gemini triple extraction, and Gemini 2.5 Flash generation (falls back offline to `TF-IDF/SVD` + deterministic synthesizer). |
| `NEO4J_URI` | *(unset)* | Connects `GraphStore` to Neo4j (falls back automatically to disk-persisted `networkx.MultiDiGraph`). |
| `ENABLE_MULTI_ATTRIBUTE_SCORING` | `true` | Activates Superlinked-style `(semantic, recency, authority)` composite scoring. |
| `STRICT_GROUNDING` | `true` | Automatically prunes/flags `UNSUPPORTED` claims and unattested query premises. |

---

## Verification & Benchmarks

```powershell
# Run all 14 backend & Sentry tracing tests
cd engine && python -m pytest -v

# Run 20-question Naive RAG vs. OmniGraphRAG evaluation
cd .. && python benchmarks/rag_eval.py

# Run Sentry before/after optimization benchmark
python benchmarks/trace_optimization_benchmark.py

# Build static GitHub Pages export
cd studio && $env:GITHUB_PAGES="true"; npm run build
```

## License

Released under the [MIT License](./LICENSE).
