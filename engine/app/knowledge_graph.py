"""Entity extraction and multi-hop Knowledge Graph index for OmniGraphRAG.

Extracts technical entities (error codes, API endpoints, camelCase/PascalCase/snake_case
identifiers, backticked symbols, named concepts, and parent section scopes) and builds
a typed relational graph supporting 1-hop and 2-hop neighborhood expansion with full
path provenance.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any

from app.schemas import ChunkRecord, EntityNode, GraphPathEvidence

try:
    import networkx as nx
except ImportError:  # pragma: no cover - pure-Python fallback if networkx unavailable
    nx = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Entity & Relation Extraction Patterns
# ---------------------------------------------------------------------------

# Error codes, hex faults, CVE IDs, ticket/status codes (e.g., ERR_AUTH_401, 0x80070005, HTTP-503, ORA-01555)
_ERROR_CODE_RE = re.compile(
    r"\b(?:ERR_[A-Z0-9_]{2,}|[A-Z]{2,8}[-_]\d{3,6}|0x[0-9A-Fa-f]{4,16}|CVE-\d{4}-\d{4,7}|E\d{4,6})\b"
)

# HTTP routes / API paths (e.g., /api/ingest, /v1/embeddings)
_ENDPOINT_RE = re.compile(
    r"(?:(?:GET|POST|PUT|PATCH|DELETE)\s+)?(/[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_{}.-]+)+)"
)

# Backticked inline code / identifiers (`text-embedding-004`, `BM25Okapi`, `GEMINI_API_KEY`)
_BACKTICK_ENTITY_RE = re.compile(r"`([A-Za-z0-9_./:-]{3,64})`")

# CamelCase / PascalCase / SCREAMING_SNAKE / snake_case identifiers
_PASCAL_OR_CAMEL_RE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+|[a-z]+(?:[A-Z][a-z0-9]+)+|[A-Z][A-Z0-9]+(?:_[A-Z0-9]+)+|[a-z][a-z0-9]+(?:_[a-z0-9]+){1,4})\b"
)

# Hyphenated model/library identifiers (e.g., text-embedding-004, rank-bm25, gemini-2.5-flash)
_VERSIONED_ID_RE = re.compile(
    r"\b[a-zA-Z][a-zA-Z0-9]*(?:-[a-zA-Z0-9.]+){1,4}\b"
)

# Multi-word capitalized technical concepts (e.g., "Reciprocal Rank Fusion", "Knowledge Graph")
_CONCEPT_PHRASE_RE = re.compile(
    r"\b([A-Z][a-zA-Z0-9]+(?:\s+(?:[A-Z][a-zA-Z0-9]+|of|for|and)){1,3})\b"
)

# Single-word proper technical nouns (filtered heavily against stopwords)
_PROPER_TECH_NOUN_RE = re.compile(r"\b([A-Z][a-zA-Z0-9]{2,28})\b")

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")

_RELATION_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:depends\s+on|requires|relies\s+on|backed\s+by)\b", re.I), "DEPENDS_ON"),
    (re.compile(r"\b(?:calls|invokes|queries|requests|fetches\s+from)\b", re.I), "CALLS"),
    (re.compile(r"\b(?:triggers|causes|raises|throws|emits|produces|returns)\b", re.I), "TRIGGERS"),
    (re.compile(r"\b(?:uses|utilizes|leverages|embeds\s+with)\b", re.I), "USES"),
    (re.compile(r"\b(?:routes\s+to|forwards\s+to|connects\s+to|writes\s+to)\b", re.I), "ROUTES_TO"),
    (re.compile(r"\b(?:mitigates|prevents|resolves|fixes|handles)\b", re.I), "HANDLES"),
]

_STOP_PROPER_WORDS = {
    "the", "this", "that", "these", "those", "when", "where", "what", "which", "while",
    "with", "from", "into", "onto", "upon", "over", "under", "after", "before", "during",
    "within", "without", "between", "among", "through", "however", "therefore", "because",
    "although", "unless", "since", "until", "whether", "either", "neither", "both", "each",
    "every", "some", "many", "most", "more", "less", "other", "another", "such", "only",
    "also", "just", "very", "even", "still", "already", "always", "never", "often", "here",
    "there", "then", "than", "thus", "hence", "first", "second", "third", "next", "last",
    "true", "false", "none", "null", "note", "warning", "important", "example", "examples",
    "section", "overview", "summary", "introduction", "conclusion", "default", "optional",
    "required", "returns", "return", "raises", "args", "parameters", "attributes", "type",
    "string", "integer", "number", "boolean", "object", "array", "list", "dict", "set",
    "step", "part", "table", "figure", "line", "file", "data", "value", "values", "result",
    "results", "input", "output", "system", "service", "server", "client", "user", "users",
    "why", "how", "who", "does", "can", "will", "should", "must", "could", "would", "may",
}

_COMMON_HYPHEN_IGNORE = {
    "up-to-date", "out-of-the-box", "end-to-end", "step-by-step", "real-time",
    "built-in", "read-only", "non-empty", "high-level", "low-level", "trade-off",
    "trade-offs", "multi-hop", "3-way", "1-hop", "2-hop", "0-hop", "1-based", "0-based",
    "iso-8601", "utf-8", "top-k", "min-max", "per-chunk", "structure-aware",
}


def canonicalize_entity_id(name: str) -> str:
    """Normalize surface entity mentions into a canonical lookup key."""
    cleaned = name.strip().strip("`'\"()[]{}")
    cleaned = re.sub(r"^(?:class|def|func|function|type|rust)\s+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.lower()


@dataclass(slots=True)
class ExtractedMention:
    entity_id: str
    name: str
    entity_type: str


@dataclass(slots=True)
class _EdgeRecord:
    relation: str = "CO_OCCURS_WITH"
    weight: float = 1.0
    chunk_ids: set[str] = field(default_factory=set)


class KnowledgeGraphIndex:
    """In-memory property graph of entities, typed edges, and chunk inverted mappings."""

    def __init__(self) -> None:
        self._nodes: dict[str, EntityNode] = {}
        self._node_chunks: dict[str, set[str]] = defaultdict(set)
        self._node_docs: dict[str, set[str]] = defaultdict(set)
        self._chunk_entities: dict[str, set[str]] = defaultdict(set)

        # Adjacency structure (also mirrored into networkx.Graph when installed)
        self._adj: dict[str, dict[str, _EdgeRecord]] = defaultdict(dict)
        self._nx_graph: Any = nx.Graph() if nx is not None else None

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    @property
    def edge_count(self) -> int:
        if self._nx_graph is not None:
            return int(self._nx_graph.number_of_edges())
        return sum(len(nbrs) for nbrs in self._adj.values()) // 2

    def get_entity(self, entity_id: str) -> EntityNode | None:
        return self._nodes.get(entity_id)

    def extract_entities_from_text(
        self, text: str, parent_headers: list[str] | None = None
    ) -> list[ExtractedMention]:
        """Deterministically extract technical, structural, and conceptual entities."""
        found: dict[str, ExtractedMention] = {}

        def register(raw_name: str, etype: str) -> None:
            surface = raw_name.strip().strip("`'\".,;:()[]{}")
            if len(surface) < 2 or len(surface) > 80:
                return
            eid = canonicalize_entity_id(surface)
            if not eid or eid in _STOP_PROPER_WORDS or eid.isdigit():
                return
            # Priority ordering: ERROR_CODE > ENDPOINT > IDENTIFIER > COMPONENT > SECTION > CONCEPT
            if eid not in found:
                found[eid] = ExtractedMention(entity_id=eid, name=surface, entity_type=etype)

        # 1. Parent structural headers (sections, JSON keys, class/def symbols)
        if parent_headers:
            for hdr in parent_headers:
                clean_hdr = re.sub(r"^(?:class|def|func|function|type|rust)\s+", "", hdr).strip()
                clean_hdr = re.sub(r"^\d+(?:\.\d+)*\s+", "", clean_hdr).strip()
                if clean_hdr and not clean_hdr.startswith("["):
                    register(clean_hdr, "SECTION")

        # 2. Error codes & status identifiers
        for m in _ERROR_CODE_RE.finditer(text):
            register(m.group(0), "ERROR_CODE")

        # 3. API endpoints
        for m in _ENDPOINT_RE.finditer(text):
            register(m.group(1), "ENDPOINT")

        # 4. Backticked code symbols
        for m in _BACKTICK_ENTITY_RE.finditer(text):
            sym = m.group(1)
            if " " not in sym:
                register(sym, "IDENTIFIER")

        # 5. CamelCase, PascalCase, SCREAMING_SNAKE, snake_case identifiers
        for m in _PASCAL_OR_CAMEL_RE.finditer(text):
            register(m.group(0), "IDENTIFIER")

        # 6. Hyphenated model/package names containing digits or known technical patterns
        for m in _VERSIONED_ID_RE.finditer(text):
            tok = m.group(0)
            low = tok.lower()
            if low in _COMMON_HYPHEN_IGNORE:
                continue
            if any(ch.isdigit() for ch in tok) or len(tok) >= 8:
                register(tok, "COMPONENT")

        # 7. Multi-word capitalized concepts (strip leading stopword if e.g. "When TokenVault")
        for m in _CONCEPT_PHRASE_RE.finditer(text):
            words = m.group(1).split()
            while words and words[0].lower() in _STOP_PROPER_WORDS:
                words.pop(0)
            while words and words[-1].lower() in {"of", "for", "and"}:
                words.pop()
            if len(words) >= 2:
                register(" ".join(words), "CONCEPT")
            elif len(words) == 1 and words[0].lower() not in _STOP_PROPER_WORDS:
                register(words[0], "COMPONENT")

        # 8. Standalone proper technical nouns (e.g. Redis, Postgres, FastAPI, Gemini, Kafka)
        for m in _PROPER_TECH_NOUN_RE.finditer(text):
            word = m.group(1)
            if word.lower() not in _STOP_PROPER_WORDS and len(word) >= 4:
                register(word, "COMPONENT")

        return list(found.values())

    def ingest_chunk(self, chunk: ChunkRecord) -> tuple[list[str], int]:
        """Extract entities & edges from a chunk, updating graph nodes and adjacency.

        Returns `(extracted_entity_names, new_edges_added)`.
        """
        mentions = self.extract_entities_from_text(chunk.text, chunk.parent_headers)
        if not mentions:
            return [], 0

        edges_before = self.edge_count

        # Upsert entity nodes
        for m in mentions:
            self._node_chunks[m.entity_id].add(chunk.chunk_id)
            self._node_docs[m.entity_id].add(chunk.doc_id)
            self._chunk_entities[chunk.chunk_id].add(m.entity_id)

            if m.entity_id in self._nodes:
                node = self._nodes[m.entity_id]
                node.mention_count += 1
                node.chunk_ids = sorted(self._node_chunks[m.entity_id])
                node.doc_ids = sorted(self._node_docs[m.entity_id])
            else:
                self._nodes[m.entity_id] = EntityNode(
                    entity_id=m.entity_id,
                    name=m.name,
                    entity_type=m.entity_type,
                    chunk_ids=[chunk.chunk_id],
                    doc_ids=[chunk.doc_id],
                    mention_count=1,
                )
            if self._nx_graph is not None:
                self._nx_graph.add_node(
                    m.entity_id, name=self._nodes[m.entity_id].name, entity_type=m.entity_type
                )

        # Sentence-level explicit relation & strong co-occurrence extraction
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(chunk.text) if s.strip()]
        mention_by_id = {m.entity_id: m for m in mentions}

        for sent in sentences:
            sent_low = sent.lower()
            present_ids = [
                eid
                for eid, m in mention_by_id.items()
                if eid in sent_low or m.name.lower() in sent_low
            ]
            if len(present_ids) < 2:
                continue

            detected_rel = "CO_OCCURS_WITH"
            rel_boost = 1.5
            for rel_pat, rel_label in _RELATION_PATTERNS:
                if rel_pat.search(sent):
                    detected_rel = rel_label
                    rel_boost = 2.2
                    break

            for i in range(len(present_ids)):
                for j in range(i + 1, len(present_ids)):
                    self._upsert_edge(
                        present_ids[i],
                        present_ids[j],
                        relation=detected_rel,
                        weight_delta=rel_boost,
                        chunk_id=chunk.chunk_id,
                    )

        # Chunk-level & section-scope edges (weaker weight, connects section header to chunk entities)
        section_ids = [m.entity_id for m in mentions if m.entity_type == "SECTION"]
        non_section_ids = [m.entity_id for m in mentions if m.entity_type != "SECTION"]

        for sec_id in section_ids:
            for ent_id in non_section_ids:
                self._upsert_edge(
                    sec_id,
                    ent_id,
                    relation="DEFINED_IN_SECTION",
                    weight_delta=1.0,
                    chunk_id=chunk.chunk_id,
                )

        # Connect remaining co-occurring chunk entities (capped to avoid quadratic blowup on huge chunks)
        capped_ids = [m.entity_id for m in mentions[:28]]
        for i in range(len(capped_ids)):
            for j in range(i + 1, len(capped_ids)):
                u, v = capped_ids[i], capped_ids[j]
                if v not in self._adj[u]:
                    self._upsert_edge(
                        u,
                        v,
                        relation="CO_OCCURS_WITH",
                        weight_delta=0.6,
                        chunk_id=chunk.chunk_id,
                    )

        new_edges = max(0, self.edge_count - edges_before)
        return [m.name for m in mentions], new_edges

    def _upsert_edge(
        self, u: str, v: str, relation: str, weight_delta: float, chunk_id: str
    ) -> None:
        if u == v:
            return
        rec_uv = self._adj[u].get(v)
        if rec_uv is None:
            rec = _EdgeRecord(relation=relation, weight=weight_delta, chunk_ids={chunk_id})
            self._adj[u][v] = rec
            self._adj[v][u] = rec
        else:
            rec_uv.weight += weight_delta
            rec_uv.chunk_ids.add(chunk_id)
            if rec_uv.relation == "CO_OCCURS_WITH" and relation != "CO_OCCURS_WITH":
                rec_uv.relation = relation

        if self._nx_graph is not None:
            edge_rec = self._adj[u][v]
            self._nx_graph.add_edge(
                u,
                v,
                relation=edge_rec.relation,
                weight=edge_rec.weight,
            )

    def match_query_entities(self, query: str) -> list[str]:
        """Match query mentions and tokens against indexed graph entity nodes."""
        if not self._nodes:
            return []

        matched: dict[str, float] = {}
        query_low = query.lower()

        # 1. Run entity extractor directly on query
        extracted = self.extract_entities_from_text(query)
        for m in extracted:
            if m.entity_id in self._nodes:
                matched[m.entity_id] = max(matched.get(m.entity_id, 0.0), 3.0)

        # 2. Exact canonical substring / word-boundary scan over known graph entities
        query_tokens = set(re.findall(r"[a-z0-9_./:-]{3,}", query_low))
        for eid, node in self._nodes.items():
            if eid in matched:
                continue
            if len(eid) >= 3 and eid in query_low:
                # Verify word boundary so "api" doesn't match inside "rapid"
                pat = r"(?<![a-z0-9])" + re.escape(eid) + r"(?![a-z0-9])"
                if re.search(pat, query_low):
                    matched[eid] = 2.5
                    continue
            # Token overlap for multi-token or identifier entities
            eid_parts = set(re.findall(r"[a-z0-9]{3,}", eid))
            if eid_parts and eid_parts.issubset(query_tokens):
                matched[eid] = 2.0
            elif eid in query_tokens:
                matched[eid] = 2.2

        # Rank matched seeds by specificity (rarer entities first) and match confidence
        ranked_seeds = sorted(
            matched.keys(),
            key=lambda eid: (
                matched[eid] * self._entity_specificity(eid),
                len(eid),
            ),
            reverse=True,
        )
        return ranked_seeds[:12]

    def retrieve_neighborhood_chunks(
        self,
        query: str,
        max_hops: int = 2,
        top_n: int = 24,
        allowed_chunk_ids: set[str] | None = None,
    ) -> tuple[list[str], list[tuple[str, float, int, list[GraphPathEvidence]]]]:
        """Expand 0-hop, 1-hop, and 2-hop entity neighborhoods and rank candidate chunks.

        Returns:
            `(matched_seed_names, [(chunk_id, graph_score, min_hop, paths), ...])`
        """
        seed_ids = self.match_query_entities(query)
        if not seed_ids:
            return [], []

        hop_decay = {0: 1.0, 1: 0.62, 2: 0.34}
        max_hops = max(1, min(2, max_hops))

        chunk_scores: dict[str, float] = defaultdict(float)
        chunk_min_hop: dict[str, int] = {}
        chunk_paths: dict[str, list[GraphPathEvidence]] = defaultdict(list)

        for seed_id in seed_ids:
            seed_node = self._nodes[seed_id]
            seed_spec = self._entity_specificity(seed_id)

            # BFS up to `max_hops` from `seed_id`
            visited_hop: dict[str, int] = {seed_id: 0}
            queue: deque[tuple[str, int, list[str], list[str], float]] = deque(
                [(seed_id, 0, [seed_node.name], [], 1.0)]
            )

            while queue:
                curr_id, hop, path_names, path_rels, path_strength = queue.popleft()
                curr_spec = self._entity_specificity(curr_id)
                entity_score = (
                    hop_decay.get(hop, 0.2) * path_strength * math.sqrt(seed_spec * curr_spec)
                )

                for cid in self._node_chunks.get(curr_id, ()):
                    if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                        continue
                    chunk_scores[cid] += entity_score
                    if cid not in chunk_min_hop or hop < chunk_min_hop[cid]:
                        chunk_min_hop[cid] = hop

                    if len(chunk_paths[cid]) < 6:
                        evidence = GraphPathEvidence(
                            seed_entity=seed_node.name,
                            target_entity=self._nodes[curr_id].name,
                            hop_distance=hop,
                            path=list(path_names),
                            relations=list(path_rels),
                        )
                        if not any(
                            p.path == evidence.path and p.hop_distance == evidence.hop_distance
                            for p in chunk_paths[cid]
                        ):
                            chunk_paths[cid].append(evidence)

                if hop >= max_hops:
                    continue

                # Sort neighbors by edge weight so highest-affinity 1-hop/2-hop paths expand first
                neighbors = sorted(
                    self._adj.get(curr_id, {}).items(),
                    key=lambda kv: kv[1].weight,
                    reverse=True,
                )[:16]

                for nbr_id, edge_rec in neighbors:
                    next_hop = hop + 1
                    if nbr_id in visited_hop and visited_hop[nbr_id] < next_hop:
                        continue
                    visited_hop[nbr_id] = next_hop
                    edge_factor = min(1.8, math.log1p(edge_rec.weight))
                    queue.append(
                        (
                            nbr_id,
                            next_hop,
                            [*path_names, self._nodes[nbr_id].name],
                            [*path_rels, edge_rec.relation],
                            path_strength * edge_factor,
                        )
                    )

        ranked = sorted(
            chunk_scores.items(),
            key=lambda kv: (kv[1], -chunk_min_hop.get(kv[0], 99), kv[0]),
            reverse=True,
        )[:top_n]

        seed_names = [self._nodes[sid].name for sid in seed_ids]
        results = [
            (
                cid,
                round(score, 6),
                chunk_min_hop[cid],
                sorted(chunk_paths[cid], key=lambda p: p.hop_distance),
            )
            for cid, score in ranked
        ]
        return seed_names, results

    def _entity_specificity(self, entity_id: str) -> float:
        """Inverse chunk frequency weight so ubiquitous headers don't drown rare symbols."""
        total_chunks = max(1, len(self._chunk_entities))
        df = max(1, len(self._node_chunks.get(entity_id, ())))
        node = self._nodes.get(entity_id)
        type_boost = 1.0
        if node is not None:
            if node.entity_type == "ERROR_CODE":
                type_boost = 1.45
            elif node.entity_type in ("IDENTIFIER", "ENDPOINT"):
                type_boost = 1.25
            elif node.entity_type == "SECTION":
                type_boost = 0.85
        return type_boost * (1.0 + math.log((total_chunks + 1.0) / (df + 0.5)))

    def stats(self) -> dict[str, Any]:
        type_counts: dict[str, int] = defaultdict(int)
        for node in self._nodes.values():
            type_counts[node.entity_type] += 1
        top_entities = sorted(
            self._nodes.values(), key=lambda n: n.mention_count, reverse=True
        )[:10]
        return {
            "total_nodes": self.node_count,
            "total_edges": self.edge_count,
            "entity_types": dict(type_counts),
            "top_entities": [
                {"name": n.name, "type": n.entity_type, "mentions": n.mention_count}
                for n in top_entities
            ],
        }
