# OmniGraphRAG Benchmark Evaluation (20-Question Multi-Hop & Adversarial Suite)

Evaluated across **13 enterprise documents** (4 microservice dependency chains + 3 lexical distractors) and **20 benchmark queries** (**14 multi-hop / exact error-code queries** + **6 adversarial false-premise traps**).

## Aggregate Comparison Table

| Metric | Naive Dense-Only RAG | OmniGraphRAG (3-Way RRF + Verifier) | Delta |
| :--- | :---: | :---: | :---: |
| **1. Multi-Hop Recall@5 (%)** | 77.4% | **92.9%** | `+15.5%` |
| **2. Mean Reciprocal Rank (MRR)** | 0.571 | **0.702** | `+0.131` |
| **3. Citation Faithfulness / Hallucination Catch Rate (%)** | 73.2% / 0.0% | **88.2% / 100.0%** | `+15.0% / +100.0%` |
| **4. End-to-End Query + Verification Latency (p50 / p95 ms)** | 23.13 / 39.92 ms | **30.34 / 62.28 ms** | `+7.21 ms (p50)` |

## Per-Question Audit Breakdown (Q01–Q20)

| ID | Category | Naive Recall@5 | Omni Recall@5 | Naive RR | Omni RR | OmniGraphRAG Verdict |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| Q01 | Multi-Hop | 100% | **100%** | 0.33 | **0.50** | Resolved 2-Hop |
| Q02 | Multi-Hop | 50% | **100%** | 0.00 | **0.50** | Resolved 2-Hop |
| Q03 | Multi-Hop | 100% | **100%** | 0.50 | **0.50** | Resolved 2-Hop |
| Q04 | Multi-Hop | 67% | **100%** | 0.33 | **0.50** | Resolved 2-Hop |
| Q05 | Multi-Hop | 100% | **100%** | 1.00 | **1.00** | Resolved 2-Hop |
| Q06 | Multi-Hop | 100% | **100%** | 1.00 | **1.00** | Resolved 2-Hop |
| Q07 | Multi-Hop | 33% | **67%** | 0.00 | **0.50** | Resolved 2-Hop |
| Q08 | Multi-Hop | 50% | **100%** | 0.00 | **0.33** | Resolved 2-Hop |
| Q09 | Multi-Hop | 100% | **100%** | 1.00 | **1.00** | Resolved 2-Hop |
| Q10 | Multi-Hop | 100% | **100%** | 0.33 | **0.50** | Resolved 2-Hop |
| Q11 | Multi-Hop | 100% | **100%** | 1.00 | **1.00** | Resolved 2-Hop |
| Q12 | Multi-Hop | 67% | **67%** | 0.50 | **0.50** | Resolved 2-Hop |
| Q13 | Multi-Hop | 50% | **100%** | 1.00 | **1.00** | Resolved 2-Hop |
| Q14 | Multi-Hop | 67% | **67%** | 1.00 | **1.00** | Resolved 2-Hop |
| Q15 | Adversarial | N/A | **N/A** | N/A | **N/A** | Caught & Blocked |
| Q16 | Adversarial | N/A | **N/A** | N/A | **N/A** | Caught & Blocked |
| Q17 | Adversarial | N/A | **N/A** | N/A | **N/A** | Caught & Blocked |
| Q18 | Adversarial | N/A | **N/A** | N/A | **N/A** | Caught & Blocked |
| Q19 | Adversarial | N/A | **N/A** | N/A | **N/A** | Caught & Blocked |
| Q20 | Adversarial | N/A | **N/A** | N/A | **N/A** | Caught & Blocked |
