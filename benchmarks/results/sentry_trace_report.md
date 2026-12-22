# Sentry AI Agent Tracing — Bottleneck Discovery & Optimization Report

**Corpus Scale**: `68` enterprise & mesh-hub documents (`68` chunks, `449` graph nodes, `4318` directed triples) · **Workload**: `20` multi-hop & adversarial queries (`benchmarks/rag_eval.py`).

## 1. What Sentry `gen_ai.*` Spans Revealed

Instrumenting `omnigraph.rag_agent` (`op="gen_ai.invoke_agent"`) with child `gen_ai.execute_tool` spans immediately exposed two compounding bottlenecks and one silent hallucination vector:
1. **Quadratic 2-Hop Hub Explosion (`knowledge_graph_2hop_expander`)**: High-degree infrastructure hubs (`SessionMeshProxy`, `FeatureStoreRedis`, and shared `SECTION` nodes with degree > 30) expanded every `CO_OCCURS_WITH` telemetry edge at hop 2 (`avg 1458` triples/query).
2. **Sequential Channel Serialization & Uncached BM25 Tokenization (`bm25_lexical_retriever`)**: Executing Dense -> BM25 -> Graph serially and re-tokenizing corpus chunks inflated `bm25_lexical_retriever` from sub-millisecond to `18.53 ms` avg.
3. **Unattested Premise Hallucinations (`mathematical_claim_verifier`)**: Adversarial prompts injecting fabricated codes (`ERR_QUANTUM_901, QuantumLedgerDB, ERR_SOLANA_BRIDGE_502, CryptoCustodyVault, /api/v9/quantum/teleport`) triggered `unattested_error_codes_blocked` tags in Sentry and were auto-rewritten (`6/6` = `100.0%` caught).

## 2. Before vs. After Optimization Telemetry (`gen_ai.invoke_agent`)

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

## 3. Canonical Sentry AI Agent Span Hierarchy Emitted

| Span Operation (`op`) | Span Name | Key `gen_ai.*` & Domain Attributes Recorded |
| :--- | :--- | :--- |
| `gen_ai.invoke_agent` | `omnigraph.rag_agent` | `gen_ai.agent.name="OmniGraphVerifierAgent"`, `omnigraph.faithfulness_score`, `gen_ai.usage.total_tokens` |
| `gen_ai.embeddings` | `embeddings local-tfidf-svd-128d` | `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `fallback_mode` |
| `gen_ai.execute_tool` | `dense_vector_retriever` | `top_k_cosine_scores`, `candidates_matched`, `parallel_async=true`, `latency_ms` |
| `gen_ai.execute_tool` | `bm25_lexical_retriever` | `error_code_token_hits`, `top_k_bm25_scores`, `corpus_cache_hit=true`, `latency_ms` |
| `gen_ai.execute_tool` | `knowledge_graph_2hop_expander` | `seed_entities`, `hop1_triples_traversed`, `hop2_triples_traversed`, `high_degree_hubs_pruned` |
| `gen_ai.execute_tool` | `reciprocal_rank_fusion_superlinked` | `rrf_k=60`, `consensus_3way_hits`, `top_recency_score`, `top_authority_score` |
| `gen_ai.chat` | `chat extractive-grounded-synthesizer` | `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` |
| `gen_ai.execute_tool` | `mathematical_claim_verifier` | `verified_claims`, `unsupported_claims`, `unattested_error_codes_blocked`, `hallucination_rewrite_triggered` |
