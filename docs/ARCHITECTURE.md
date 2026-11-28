# OmniGraphRAG — System Architecture & Mathematical Design

OmniGraphRAG is a verifiable **3-Way Hybrid Retrieval & Knowledge-Graph RAG** platform engineered to eliminate two systemic failure modes of standard vector RAG in production microservices and incident response:

1. **Multi-Hop Blindness**: Pure dense vector search cannot connect a symptom in `Service A` to a root cause in `Service C` when the intermediate dependency `Service A -> Service B -> Service C` spans separate documents with zero shared vocabulary.
2. **Silent Hallucinations & Unverifiable Citations**: Post-hoc LLM citations frequently reference entire documents without proving sentence-level entailment or catching fabricated error codes and numeric thresholds.

---

## Diagram 1: 3-Way Hybrid Retrieval & Reciprocal Rank Fusion (`k = 60`)

During `POST /api/query`, OmniGraphRAG executes three orthogonal retrieval channels concurrently, fuses their ordinal rankings via **Reciprocal Rank Fusion (RRF)**, and optionally re-scores top candidates in a **Superlinked-style Multi-Attribute Vector Space**.

```mermaid
flowchart TD
    Query["User Technical Query"] --> Dense["1. Dense Semantic Channel (Gemini text-embedding-004 or Local TF-IDF + SVD)"]
    Query --> Sparse["2. Sparse Lexical Channel (rank-bm25 Dual Identifier and Error-Code Tokenizer)"]
    Query --> SeedMatch["Entity & Symbol Matcher"]

    SeedMatch --> GraphStore["3. Neo4j Primary / Mirrored networkx.MultiDiGraph Store"]
    GraphStore --> Hop1["1-Hop Relational Neighbors (DEPENDS_ON, CAUSED_BY, CALLS)"]
    Hop1 --> Hop2["2-Hop Cascading Neighbors (MITIGATED_BY, TRIGGERS, WRITES_TO)"]

    Dense -->|"Ranked List R_dense (1..N)"| RRF["Reciprocal Rank Fusion: score(d) = sum(1 / (60 + rank_m(d)))"]
    Sparse -->|"Ranked List R_bm25 (1..N)"| RRF
    Hop2 -->|"Ranked List R_graph (1..N) + Cypher Traces"| RRF

    RRF --> Gate{"ENABLE_MULTI_ATTRIBUTE_SCORING?"}
    Gate -->|"false"| FusedTopK["Top-K Attributed Evidence Chunks"]
    Gate -->|"true"| Superlinked["Superlinked Composite Space (Semantic + Exponential Recency + Authority)"]
    Superlinked --> FusedTopK
```

### Why Reciprocal Rank Fusion (`k = 60`) Outperforms Linear Score Mixing

Combining raw retrieval scores via convex weights ($\alpha \cdot s_{\text{dense}} + \beta \cdot s_{\text{bm25}} + \gamma \cdot s_{\text{graph}}$) is fragile across heterogeneous modalities:
- **Dense cosine similarity** concentrates tightly in $[0.45, 0.85]$.
- **BM25 lexical scores** are unbounded $[0, +\infty)$ and spike sharply (`15.0+`) on rare hex codes or error literals (`ERR_NVME_QUEUE_0x7F`).
- **Graph hop scores** depend on node degree, inverse entity chunk frequency, and hop decay ($1.0 \to 0.62 \to 0.34$).

Per-query min-max normalization stretches noisy near-zero matches to `1.0` whenever a modality has no true hit. Instead, RRF fuses strictly on 1-based ranks:

$$\text{RRF}(d) = \sum_{m \in \{\text{dense}, \text{bm25}, \text{graph}\}} \frac{1}{k + \text{rank}_m(d)}, \quad k = 60$$

Setting $k = 60$ flattens the top-rank cliff ($1/61 \approx 0.01639$ vs. $1/65 \approx 0.01538$ at rank 5), ensuring **multi-retriever consensus beats single-retriever outliers**: a chunk corroborated at rank #4 by both BM25 and Graph ($2/64 = 0.03125$) reliably outranks a single-modality vector distractor at rank #1 ($0.01639$).

---

## Diagram 2: Atomic Claim Decomposition & Source-Span Verification Pipeline

Every generated response passes through `app/verifier.py` before returning from `POST /api/query`. Each sentence/clause is mathematically audited against retrieved chunks and the Knowledge Graph.

```mermaid
flowchart TD
    Chunks["Top-K Attributed Chunks + Graph Triples"] --> Gen["Grounded Generator (Gemini 2.5 Flash or Deterministic Extractive Synthesizer)"]
    Gen --> Draft["Draft Response with Inline Chunk Citations"]

    Draft --> PremiseGate["Adversarial Query-Premise Gate (Detects Unattested Error Codes, Endpoints, and Services)"]
    PremiseGate --> Decomp["Atomic Claim Decomposer (Sentence and Clause Splitter)"]

    Decomp --> LiteralCheck["Strict Literal & Numeric Gate (Flags Fabricated ERR_* Codes and Numbers)"]
    LiteralCheck --> SpanAlign["IDF-Weighted Lexical + Sub-Span Cosine Alignment"]
    SpanAlign --> HopBridge["Multi-Hop Graph Path Resolver (EntityA -> RELATION -> EntityB)"]

    HopBridge --> Verdict{"Entailment Classification"}
    Verdict -->|"Single-Chunk Coverage >= 0.62"| Verified["VERIFIED (Confidence 0.75..0.99 + Verbatim highlighted_span)"]
    Verdict -->|"Cross-Chunk Union + Graph Bridge"| Partial["PARTIAL (Confidence 0.48..0.84 + Multi-Hop graph_path)"]
    Verdict -->|"Low Coverage or Unattested Literal"| Unsupported["UNSUPPORTED (Potential Hallucination)"]

    Verified --> Score["Compute Faithfulness Score (%)"]
    Partial --> Score
    Unsupported --> StrictCheck{"strict_grounding == true?"}
    StrictCheck -->|"true"| Rewrite["Auto-Prune / Rewrite Unsupported Claims & Record Audit Trail"]
    StrictCheck -->|"false"| Score
    Rewrite --> Score
    Score --> UI["3-Pane Studio: Real-Time Highlighted Source Span & Neon Graph Path"]
```

---

## Key Architectural Invariants

### 1. Structure-Aware Chunking & Verbatim Character-Offset Invariant (`app/chunker.py`)
Every chunk emitted across **Markdown**, **Plain Text**, **JSON/JSONL**, and **Source Code** satisfies:

$$\texttt{raw\_document}[\texttt{chunk.char\_start} : \texttt{chunk.char\_end}] == \texttt{chunk.text}$$

Enclosing structural scope—Markdown ATX/Setext heading stacks (with fenced code blocks protected), JSON key paths, or `class`/`def` symbol hierarchies—is stored in `parent_headers` and prepended only on `chunk.contextualized_text` during indexing. This preserves byte-exact source highlighting in the studio UI while maintaining a `120`-character boundary-aligned overlap (`~15%`) to capture cross-sentence triples without diluting BM25 IDF.

### 2. Dual Neo4j + Disk-Persisted `MultiDiGraph` Store (`app/graph_store.py`)
- **Ingestion**: Extracts directed `(Subject Entity) -[RELATION]-> (Object Entity)` triples (`DEPENDS_ON`, `CAUSED_BY`, `MITIGATED_BY`, `TRIGGERS`, `CALLS`, `USES`, `WRITES_TO`) using Gemini structured JSON output when `GEMINI_API_KEY` is configured, falling back seamlessly to a deterministic syntactic verb-predicate and co-occurrence extractor offline.
- **Persistence**: Executes parameterized `UNWIND $triples ... MERGE` Cypher batches against **Neo4j** when `NEO4J_URI` is set, while maintaining an in-memory `networkx.MultiDiGraph` atomically persisted to disk (`GRAPH_PERSIST_PATH`) when `NEO4J_URI` is unset or offline.

### 3. Sponsor-Track Multi-Attribute Composite Vector Space (`app/adapters/superlinked_idx.py`)
When `ENABLE_MULTI_ATTRIBUTE_SCORING=true`, chunks are projected into a 6-dimensional composite inner-product space combining normalized semantic relevance ($s_{\text{sem}}$), exponential half-life recency decay ($s_{\text{rec}} = e^{-\ln(2)\,\Delta t / T_{1/2}}$), and source authority ($s_{\text{auth}} \in [0, 1]$ from `official_spec`, `rfc`, `runbook`, `postmortem`, or `deprecated` metadata), allowing query-time weight tuning without re-embedding.
