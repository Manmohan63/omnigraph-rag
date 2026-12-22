---
title: "Cutting Multi-Hop GraphRAG P95 Latency by 75.7% & Catching Silent Hallucinations with Sentry AI Agent Tracing"
published: false
description: "How instrumenting our 3-way Hybrid RRF + Knowledge-Graph RAG agent with Sentry gen_ai.* spans exposed a quadratic 2-hop hub explosion, serialized retrieval bottlenecks, and unattested error-code hallucinations."
tags: sentrychallenge, ai, observability, python
cover_image: https://raw.githubusercontent.com/Manmohan63/omnigraph-rag/main/docs/images/studio-3pane-sentry-overview.png
---

*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02)*

## What I Built

During a SEV-1 production outage, the microservice throwing a `503` error is rarely the service that caused the incident—it is often **two dependency hops downstream** from an authentication service that rotated signing keys without a grace period or a storage controller that hit firmware throttling. Standard dense-only vector RAG fails on these incidents for two reasons:

1. **Multi-Hop Blindness**: The downstream payment topology doc (`CheckoutPaymentService`) and the upstream key-lifecycle spec (`AuthTokenService`) share **zero overlapping vocabulary**, connected only via an intermediate proxy (`SessionMeshProxy`).
2. **Opaque Agent Latency & Silent Hallucinations**: Multi-step GraphRAG agents orchestrate embeddings, lexical search, multi-hop graph traversal, rank fusion, LLM synthesis, and claim verification. Without span-level AI agent observability, tail latency balloons invisibly and fabricated error codes slip into answers.

To solve both, I upgraded **[OmniGraphRAG](https://github.com/Manmohan63/omnigraph-rag)**—a verifiable **3-Way Hybrid Retrieval (Dense + `rank-bm25` + 2-Hop Neo4j/MultiDiGraph) & Mathematical Claim-Verification Agent**—with first-class **Sentry AI Agent Monitoring** (`gen_ai.invoke_agent`, `gen_ai.execute_tool`, `gen_ai.embeddings`, `gen_ai.chat`) and a live **4-Pane Verifiable Intelligence & Sentry Trace Waterfall Studio**.

![OmniGraphRAG 3-Pane Studio + Sentry AI Agent Trace Waterfall](https://raw.githubusercontent.com/Manmohan63/omnigraph-rag/main/docs/images/studio-3pane-sentry-overview.png)

---

## Live Working Link & Source Repository

- **Always-On Interactive Working Link**: **[https://manmohan63.github.io/omnigraph-rag/](https://manmohan63.github.io/omnigraph-rag/)**
- **Public GitHub Repository (MIT License)**: **[https://github.com/Manmohan63/omnigraph-rag](https://github.com/Manmohan63/omnigraph-rag)**

### Try It in 15 Seconds (Zero Login Required)
1. Open **[https://manmohan63.github.io/omnigraph-rag/](https://manmohan63.github.io/omnigraph-rag/)** — the 5-document Enterprise Microservices & Incident corpus auto-loads and runs the 2-hop query simultaneously through **Naive Vector RAG** (left top, showing the missed 2-hop blind spot) and **OmniGraphRAG** (left bottom, resolving `AuthTokenService -> SessionMeshProxy -> CheckoutPaymentService` at **98% Faithfulness**).
2. Click any sentence in the OmniGraphRAG answer to watch the **Center Pane** illuminate the exact `DEPENDS_ON` / `CAUSED_BY` / `MITIGATED_BY` chain in neon emerald while the **Right Pane** highlights the exact verbatim character span.
3. In the bottom **Sentry AI Agent Trace Waterfall** drawer, click **"Simulate Before/After Bottleneck & Hallucination Catch"**, then click across the **`Before: Unpruned 2-Hop`**, **`After: Parallel + Pruned`**, and **`Hallucination Blocked`** trace pills and click individual span bars to inspect every `gen_ai.*` attribute and token badge!

---

## How I Instrumented OmniGraphRAG with Sentry Agent Tracing

In [`engine/app/observability/sentry_tracing.py`](https://github.com/Manmohan63/omnigraph-rag/blob/main/engine/app/observability/sentry_tracing.py), every agent execution enters `OmniGraphAgentTracer`, emitting real OpenTelemetry-native `sentry-sdk` spans adhering to **Sentry's AI Agent Monitoring semantic conventions** while mirroring every waterfall into a **Dual-Sink Local Trace Ring Buffer** (`GET /api/traces/recent`) so judges can inspect exact `gen_ai.*` spans directly in the UI without needing Sentry org access:

| Span Operation (`sentry.op`) | Span Name | Key `gen_ai.*` & Domain Telemetry Recorded |
| :--- | :--- | :--- |
| `gen_ai.invoke_agent` | `omnigraph.rag_agent` | `gen_ai.agent.name="OmniGraphVerifierAgent"`, `omnigraph.query_complexity`, `omnigraph.faithfulness_score`, `gen_ai.usage.total_tokens` |
| `gen_ai.embeddings` | `embeddings text-embedding-004` / `local-tfidf-svd-128d` | `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `fallback_mode` |
| `gen_ai.execute_tool` | `dense_vector_retriever` | `embedding_model`, `top_k_cosine_scores`, `candidates_matched`, `parallel_async`, `latency_ms` |
| `gen_ai.execute_tool` | `bm25_lexical_retriever` | `error_code_token_hits`, `top_k_bm25_scores`, `corpus_cache_hit`, `latency_ms` |
| `gen_ai.execute_tool` | `knowledge_graph_2hop_expander` | `seed_entities`, `hop1_triples_traversed`, `hop2_triples_traversed`, `high_degree_hubs_pruned`, `cypher_or_multidigraph_path_count` |
| `gen_ai.execute_tool` | `reciprocal_rank_fusion_superlinked` | `rrf_k=60`, `consensus_3way_hits`, `top_recency_score`, `top_authority_score` |
| `gen_ai.chat` | `chat gemini-2.5-flash` / `extractive-grounded-synthesizer` | `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `gen_ai.usage.total_tokens` |
| `gen_ai.execute_tool` | `mathematical_claim_verifier` | `total_claims`, `verified_claims`, `unsupported_claims`, `unattested_error_codes_blocked`, `hallucination_rewrite_triggered` |

```python
with OmniGraphAgentTracer(
    query=payload.query,
    mode=payload.mode,
    strict_grounding=use_strict,
    optimization_profile=opt_profile,
    system_name=gen_system,
    buffer=state.trace_buffer,
) as tracer:
    # 1. Parallel 3-way retrieval (emits gen_ai.embeddings + 4 gen_ai.execute_tool spans)
    outcome = await state.retriever.retrieve_async(
        query=payload.query, top_k=payload.top_k, tracer=tracer, optimize=payload.optimize_pipeline
    )

    # 2. Grounded synthesis model call (emits gen_ai.chat + input/output token usage)
    with tracer.model_span("gen_ai.chat", gen_model_label) as chat_span:
        draft_answer, gen_backend, citations = state.generator.generate(payload.query, outcome.results)
        chat_span.record_token_usage(input_tokens=in_toks, output_tokens=out_toks)

    # 3. Atomic claim verification & hallucination gate (emits gen_ai.execute_tool)
    with tracer.tool_span("mathematical_claim_verifier") as ver_span:
        final_answer, verification = state.verifier.verify_and_enforce(
            draft_answer=draft_answer,
            chunks=outcome.results,
            graph_store=state.retriever.graph_store,
            strict_grounding=use_strict,
            query=payload.query,
        )
        ver_span.set_attributes({
            "verified_claims": verification.verified_count,
            "unsupported_claims": verification.unsupported_count,
            "unattested_error_codes_blocked": blocked_codes,
            "hallucination_rewrite_triggered": verification.was_rewritten,
        })
```

---

## What the Traces Revealed: Cutting P95 Latency by 75.7% & Blocking Hallucinations

Once we scaled the benchmark corpus to **68 interconnected microservice and mesh-telemetry documents (`449` graph nodes, `4,318` directed triples)** in [`benchmarks/trace_optimization_benchmark.py`](https://github.com/Manmohan63/omnigraph-rag/blob/main/benchmarks/trace_optimization_benchmark.py), the Sentry waterfall immediately exposed three concrete engineering issues that aggregate HTTP response timers had completely hidden:

### Finding 1: Quadratic 2-Hop Hub Explosion + Hidden Pydantic Materialization (`knowledge_graph_2hop_expander`)
Our `knowledge_graph_2hop_expander` tool span averaged **`89.27 ms`** (and spiked past `220 ms` at P95), traversing **`1,458.4` 2-hop triples per query**. Inspecting the span attributes revealed two culprits:
- High-degree hub nodes (`SessionMeshProxy`, `FeatureStoreRedis`, and shared Markdown `SECTION` nodes with degree `> 30`) were fanning out across every noisy `CO_OCCURS_WITH` sidecar metric edge at hop 2, and `_shortest_relational_path` inside `verifier.py` was traversing `SECTION` bridges as well.
- Worse, `retrieve_neighborhood_chunks` was calling `self.get_subgraph(seed_ids, hops=2)` on every query—instantiating **thousands of unused `GraphEdgePayload` Pydantic objects** solely to attach a `CypherQueryTrace` string!

**The Fix**: We added **degree-aware causal hub pruning** (restricting hop-2 expansion on high-degree hubs to causal predicates like `DEPENDS_ON`, `CAUSED_BY`, `MITIGATED_BY`, and `TRIGGERS`, and pruning `SECTION` bridge nodes) plus lightweight Cypher trace emission. `2-Hop Triples Traversed` dropped by **`96.5%`** (`1,458.4` $\to$ **`51.5`**) and `knowledge_graph_2hop_expander` dropped by **`95.9%`** (`89.27 ms` $\to$ **`3.67 ms`**) with **zero loss in Multi-Hop Recall@5 (`95.2%`)**!

![Optimized Parallel Sentry AI Agent Waterfall](https://raw.githubusercontent.com/Manmohan63/omnigraph-rag/main/docs/images/sentry-waterfall-parallel-optimized.png)

### Finding 2: Serialized Retrieval Channels & Uncached BM25 Tokenization (`bm25_lexical_retriever`)
The waterfall showed `dense_vector_retriever`, `bm25_lexical_retriever` (`18.53 ms`), and `knowledge_graph_2hop_expander` executing sequentially back-to-back, with uncached corpus tokenization dominating BM25 latency.

**The Fix**: Pre-caching the dual-granularity tokenized BM25 corpus cut `bm25_lexical_retriever` by **`96.6%`** (`18.53 ms` $\to$ **`0.62 ms`**), and fan-out via `asyncio.gather` parallelized all three retrieval tools concurrently—visible directly as overlapping horizontal bars in the waterfall above!

### Finding 3: Catching Unattested Error-Code Hallucinations (`mathematical_claim_verifier`)
When testing adversarial prompts containing plausible-sounding but fabricated error codes and services (e.g., `ERR_QUANTUM_901`, `QuantumLedgerDB`, `/api/v9/quantum/teleport`), naive RAG pipelines echoed false premises (`0%` catch rate). By instrumenting `mathematical_claim_verifier` with `unattested_error_codes_blocked` and `hallucination_rewrite_triggered`, Sentry traces surfaced and blocked **`6/6` (`100.0%`)** of false-premise hallucinations automatically:

![Sentry Mathematical Claim Verifier Blocking Unattested Error Codes](https://raw.githubusercontent.com/Manmohan63/omnigraph-rag/main/docs/images/sentry-hallucination-verifier-span.png)

---

## Reproducible Before vs. After Benchmark Results

Generated via `python benchmarks/trace_optimization_benchmark.py` ([`benchmarks/results/sentry_trace_report.md`](https://github.com/Manmohan63/omnigraph-rag/blob/main/benchmarks/results/sentry_trace_report.md)):

| Sentry Trace Metric | Before (`legacy_sequential_unpruned_bfs`) | After (`optimized_parallel_hub_pruned`) | Improvement |
| :--- | :---: | :---: | :---: |
| **End-to-End Agent P50 Latency** | 134.70 ms | **38.45 ms** | **`-71.5%`** |
| **End-to-End Agent P95 Latency** | 307.96 ms | **74.86 ms** | **`-75.7%`** |
| **`bm25_lexical_retriever` Avg Span** | 18.53 ms | **0.62 ms** | **`-96.6%`** |
| **`knowledge_graph_2hop_expander` Avg Span** | 89.27 ms | **3.67 ms** | **`-95.9%`** |
| **2-Hop Triples Traversed / Query** | 1458.4 | **51.5** | **`-96.5%`** |
| **Multi-Hop Recall@5 Accuracy** | 95.2% | **95.2%** | `+0.0%` (Zero Recall Loss) |
| **Hallucinations Caught (`mathematical_claim_verifier`)** | 6/6 (100.0%) | **6/6 (100.0%)** | `100.0% Blocked` |
| **Avg Token Usage (`gen_ai.usage.total_tokens`)** | 365 tokens | **365 tokens** | Full Token Accounting |

And across our 20-question **Naive Dense-Only RAG vs. OmniGraphRAG** accuracy evaluation (`python benchmarks/rag_eval.py`):

| Metric | Naive Dense-Only RAG | OmniGraphRAG (3-Way RRF + Verifier) | Delta |
| :--- | :---: | :---: | :---: |
| **Multi-Hop Recall@5 (%)** | 77.4% | **92.9%** | `+15.5%` |
| **Mean Reciprocal Rank (MRR)** | 0.571 | **0.702** | `+0.131` |
| **Citation Faithfulness / Hallucination Catch Rate (%)** | 73.2% / 0.0% | **88.2% / 100.0%** | `+15.0% / +100.0%` |

---

## Key Takeaway

Treating AI agents as black-box `prompt -> response` calls makes it impossible to distinguish a slow vector index from a quadratic graph hub explosion or a silent premise hallucination. Adopting Sentry's `gen_ai.invoke_agent`, `gen_ai.execute_tool`, and `gen_ai.chat` span conventions turned every retrieval hop, token budget, and mathematical claim check into an observable, optimizable engineering artifact.
