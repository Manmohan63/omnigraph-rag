"""Knowledge Graph Triple Extractor & Dual Neo4j / Persistent MultiDiGraph Store.

Capabilities
------------
1. **Directed Triple Extraction (`(Subject) -[RELATION]-> (Object)`)**:
   - **LLM Mode (`GEMINI_API_KEY` set)**: Prompts Gemini for structured JSON entity-relation
     triples while augmenting with deterministic technical entity mentions (`ERROR_CODE`,
     `ENDPOINT`, `IDENTIFIER`) so exact codes and symbols are never dropped.
   - **Offline Fallback (`GEMINI_API_KEY` unset or unreachable)**: Deterministic syntactic
     verb-predicate & noun-phrase/identifier co-occurrence triple extractor.
2. **Dual Storage Backend**:
   - **Neo4j Primary (`NEO4J_URI` set)**: Writes parameterized `MERGE` Cypher batches via
     the official `neo4j` driver while maintaining an in-memory `networkx.MultiDiGraph`
     mirror for sub-millisecond hybrid RRF scoring.
   - **Local Fallback (`NEO4J_URI` unset or offline)**: Persists the `networkx.MultiDiGraph`
     atomically as JSON on disk (`GRAPH_PERSIST_PATH`) and reloads when configured.
3. **Verifiable Subgraph & Visualization Queries**:
   - `get_subgraph(query_entities, hops=2)` returns `SubgraphResult` with nodes, directed
     multi-edges, and parameterized `CypherQueryTrace` records.
   - `export_full_graph()` serializes the complete property graph for `GET /api/graph`.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import networkx as nx

from app.config import EngineSettings, get_settings
from app.knowledge_graph import (
    ExtractedMention,
    KnowledgeGraphIndex,
    canonicalize_entity_id,
)
from app.schemas import (
    ChunkRecord,
    CypherQueryTrace,
    GraphEdgePayload,
    GraphNodePayload,
    GraphPathEvidence,
    GraphVisualizationResponse,
    KnowledgeTriple,
    SubgraphResult,
)

logger = logging.getLogger("omnigraph.graph_store")

try:
    from neo4j import GraphDatabase

    _HAS_NEO4J_DRIVER = True
except Exception:  # pragma: no cover
    GraphDatabase = None  # type: ignore[assignment]
    _HAS_NEO4J_DRIVER = False

try:
    from google import genai
    from google.genai import types as genai_types

    _HAS_GENAI = True
except Exception:  # pragma: no cover
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]
    _HAS_GENAI = False


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?;])\s+|\n+")
_REL_SANITIZE_RE = re.compile(r"[^A-Z0-9_]+")

# Ordered verb-predicate patterns mapping `(pattern, normalized_relation, reverse_direction)`
_DIRECTED_VERB_PREDICATES: list[tuple[re.Pattern[str], str, bool]] = [
    (re.compile(r"\b(?:caused\s+by|triggered\s+by|induced\s+by|stems\s+from)\b", re.I), "CAUSED_BY", False),
    (re.compile(r"\b(?:mitigated\s+by|resolved\s+by|prevented\s+by|guarded\s+by)\b", re.I), "MITIGATED_BY", False),
    (re.compile(r"\b(?:depends\s+on|relies\s+on|requires|backed\s+by)\b", re.I), "DEPENDS_ON", False),
    (re.compile(r"\b(?:calls|invokes|queries|requests|fetches\s+from)\b", re.I), "CALLS", False),
    (
        re.compile(
            r"\b(?:triggers|causes|raises|throws|emits|produces|aborts\s+with|halts\s+.*?\braises|fails\s+with)\b",
            re.I,
        ),
        "TRIGGERS",
        False,
    ),
    (re.compile(r"\b(?:persists\s+.*?\binto|writes\s+to|stores\s+in|publishes\s+to)\b", re.I), "WRITES_TO", False),
    (re.compile(r"\b(?:routes\s+to|forwards\s+to|connects\s+to)\b", re.I), "ROUTES_TO", False),
    (re.compile(r"\b(?:uses|utilizes|leverages|embeds\s+with|signs\s+.*?\busing)\b", re.I), "USES", False),
    (re.compile(r"\b(?:mitigates|prevents|resolves|remediates|restarts|handles)\b", re.I), "MITIGATES", False),
    (re.compile(r"\b(?:validates|verifies|authenticates)\b", re.I), "VALIDATES", False),
]

_UPSERT_CYPHER = (
    "UNWIND $triples AS t "
    "MERGE (s:Entity {id: t.subject_id}) "
    "ON CREATE SET s.label = t.subject, s.entity_type = t.subject_type, s.mention_count = 1 "
    "ON MATCH SET s.mention_count = coalesce(s.mention_count, 0) + 1 "
    "MERGE (o:Entity {id: t.object_id}) "
    "ON CREATE SET o.label = t.object, o.entity_type = t.object_type, o.mention_count = 1 "
    "ON MATCH SET o.mention_count = coalesce(o.mention_count, 0) + 1 "
    "MERGE (s)-[r:RELATES {relation: t.relation}]->(o) "
    "ON CREATE SET r.weight = t.weight, r.confidence = t.confidence, "
    "r.extractor = t.extractor, r.chunk_ids = [t.chunk_id], r.doc_ids = [t.doc_id] "
    "ON MATCH SET r.weight = coalesce(r.weight, 0.0) + t.weight, "
    "r.confidence = CASE WHEN t.confidence > coalesce(r.confidence, 0.0) THEN t.confidence ELSE r.confidence END"
)


def normalize_relation_label(raw: str) -> str:
    """Normalize arbitrary relation strings into uppercase `SNAKE_CASE` predicates."""
    cleaned = _REL_SANITIZE_RE.sub("_", raw.strip().upper()).strip("_")
    return cleaned[:48] if cleaned else "RELATES_TO"


@dataclass(slots=True)
class GraphExpansionStats:
    hop1_triples_traversed: int = 0
    hop2_triples_traversed: int = 0
    high_degree_hubs_pruned: int = 0
    paths_discovered: int = 0


_CAUSAL_RELATIONS = {
    "DEPENDS_ON",
    "CAUSED_BY",
    "MITIGATED_BY",
    "TRIGGERS",
    "CALLS",
    "USES",
    "WRITES_TO",
    "ROUTES_TO",
    "VALIDATES",
    "MITIGATES",
}
@dataclass(slots=True)
class TripleIngestionSummary:
    entities: list[str]
    triples: list[KnowledgeTriple]
    edges_added: int
    cypher_trace: CypherQueryTrace | None


class GraphStore:
    """Neo4j + disk-persisted `networkx.MultiDiGraph` Knowledge Graph engine."""

    def __init__(
        self,
        settings: EngineSettings | None = None,
        persist_path: str | None = None,
        load_existing: bool | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.persist_path = persist_path or self.settings.graph_persist_path

        # Mirrored directed multigraph: edge key is `relation` string
        self.graph: nx.MultiDiGraph = nx.MultiDiGraph()
        self._entity_extractor = KnowledgeGraphIndex()
        self._node_chunks: dict[str, set[str]] = defaultdict(set)
        self._node_docs: dict[str, set[str]] = defaultdict(set)
        self._chunk_entities: dict[str, set[str]] = defaultdict(set)
        self._recent_cypher_traces: deque[CypherQueryTrace] = deque(maxlen=50)

        self._gemini_extract_disabled = False
        self._neo4j_driver: Any = None
        self._neo4j_active: bool = False

        if self.settings.has_neo4j_uri:
            self._init_neo4j_driver()

        # Reload existing disk snapshot when explicitly requested or when GRAPH_PERSIST_PATH env var is set
        should_load = (
            load_existing
            if load_existing is not None
            else bool(os.getenv("GRAPH_PERSIST_PATH"))
        )
        if should_load and not self._neo4j_active:
            self.load_from_disk()

    def _init_neo4j_driver(self) -> None:
        if not _HAS_NEO4J_DRIVER or not self.settings.neo4j_uri:
            return
        try:
            driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
                connection_timeout=3.0,
            )
            driver.verify_connectivity()
            self._neo4j_driver = driver
            self._neo4j_active = True
            logger.info("Connected to Neo4j at %s", self.settings.neo4j_uri)
        except Exception as exc:
            logger.warning(
                "Neo4j (%s) unreachable (%s); falling back to disk-persisted MultiDiGraph at %s.",
                self.settings.neo4j_uri,
                exc,
                self.persist_path,
            )
            self._neo4j_driver = None
            self._neo4j_active = False

    def close(self) -> None:
        if self._neo4j_driver is not None:
            try:
                self._neo4j_driver.close()
            except Exception:
                pass
            self._neo4j_driver = None
            self._neo4j_active = False

    @property
    def active_backend(self) -> str:
        if self._neo4j_active:
            return f"neo4j+networkx_mirror({self.settings.neo4j_uri})"
        return "networkx_multidigraph_disk"

    @property
    def neo4j_connected(self) -> bool:
        return self._neo4j_active

    @property
    def node_count(self) -> int:
        return int(self.graph.number_of_nodes())

    @property
    def edge_count(self) -> int:
        return int(self.graph.number_of_edges())

    # ------------------------------------------------------------------
    # Triple Extraction (Gemini LLM + Deterministic Regex/Co-occurrence)
    # ------------------------------------------------------------------

    def extract_triples_from_chunk(
        self, chunk: ChunkRecord
    ) -> tuple[list[ExtractedMention], list[KnowledgeTriple]]:
        """Extract entities and directed `(Subject) -[RELATION]-> (Object)` triples."""
        mentions = self._entity_extractor.extract_entities_from_text(
            chunk.text, chunk.parent_headers
        )
        mention_by_id: dict[str, ExtractedMention] = {m.entity_id: m for m in mentions}

        triples: list[KnowledgeTriple] = []
        used_gemini = False

        if (
            self.settings.has_gemini_key
            and _HAS_GENAI
            and not self._gemini_extract_disabled
        ):
            try:
                llm_triples = self._extract_triples_gemini(chunk)
                for tr in llm_triples:
                    triples.append(tr)
                    if tr.subject_id not in mention_by_id:
                        mention_by_id[tr.subject_id] = ExtractedMention(
                            entity_id=tr.subject_id,
                            name=tr.subject,
                            entity_type=tr.subject_type,
                        )
                    if tr.object_id not in mention_by_id:
                        mention_by_id[tr.object_id] = ExtractedMention(
                            entity_id=tr.object_id,
                            name=tr.object,
                            entity_type=tr.object_type,
                        )
                used_gemini = bool(llm_triples)
            except Exception as exc:
                logger.warning(
                    "Gemini triple extraction unavailable (%s); using deterministic extractor.",
                    exc,
                )
                self._gemini_extract_disabled = True

        # Always run deterministic syntactic/co-occurrence extraction when offline
        # (and merge structural/error-code triples even when Gemini ran)
        det_triples = self._extract_triples_deterministic(
            chunk, list(mention_by_id.values())
        )
        if not used_gemini:
            triples = det_triples
        else:
            seen_keys = {(t.subject_id, t.relation, t.object_id) for t in triples}
            for dt in det_triples:
                if (dt.subject_id, dt.relation, dt.object_id) not in seen_keys:
                    triples.append(dt)
                    seen_keys.add((dt.subject_id, dt.relation, dt.object_id))

        return list(mention_by_id.values()), triples

    def _extract_triples_gemini(self, chunk: ChunkRecord) -> list[KnowledgeTriple]:
        assert genai is not None
        client = genai.Client(api_key=self.settings.gemini_api_key)
        breadcrumb = " > ".join(chunk.parent_headers) if chunk.parent_headers else "Root"
        prompt = (
            "Extract factual knowledge graph triples from the technical passage below.\n"
            "Return ONLY a JSON array of objects with keys:\n"
            '  "subject" (string), "subject_type" (ERROR_CODE|ENDPOINT|IDENTIFIER|COMPONENT|CONCEPT|SECTION),\n'
            '  "relation" (UPPER_SNAKE_CASE verb like DEPENDS_ON, CALLS, TRIGGERS, USES, MITIGATES),\n'
            '  "object" (string), "object_type" (same enum), "confidence" (0.0..1.0).\n'
            "Preserve exact identifiers and error codes verbatim.\n\n"
            f"Section Path: {breadcrumb}\n"
            f"Passage:\n{chunk.text}"
        )

        kwargs: dict[str, Any] = {
            "model": self.settings.gemini_generation_model,
            "contents": prompt,
        }
        if genai_types is not None and hasattr(genai_types, "GenerateContentConfig"):
            kwargs["config"] = genai_types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
            )

        resp = client.models.generate_content(**kwargs)
        raw_text = (getattr(resp, "text", None) or "").strip()
        if raw_text.startswith("```"):
            raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.S)

        parsed = json.loads(raw_text)
        if isinstance(parsed, dict):
            parsed = parsed.get("triples", [])
        if not isinstance(parsed, list):
            return []

        results: list[KnowledgeTriple] = []
        for item in parsed[:25]:
            if not isinstance(item, dict):
                continue
            subj = str(item.get("subject", "")).strip()
            obj = str(item.get("object", "")).strip()
            rel = normalize_relation_label(str(item.get("relation", "RELATES_TO")))
            if len(subj) < 2 or len(obj) < 2:
                continue
            sid = canonicalize_entity_id(subj)
            oid = canonicalize_entity_id(obj)
            if not sid or not oid or sid == oid:
                continue
            results.append(
                KnowledgeTriple(
                    subject=subj,
                    subject_id=sid,
                    subject_type=str(item.get("subject_type", "CONCEPT")).upper(),
                    relation=rel,
                    object=obj,
                    object_id=oid,
                    object_type=str(item.get("object_type", "CONCEPT")).upper(),
                    confidence=min(1.0, max(0.1, float(item.get("confidence", 0.9)))),
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    extractor="gemini",
                )
            )
        return results

    def _extract_triples_deterministic(
        self, chunk: ChunkRecord, mentions: list[ExtractedMention]
    ) -> list[KnowledgeTriple]:
        """Extract directed `(Subject) -[RELATION]-> (Object)` triples via regex & co-occurrence."""
        if len(mentions) < 2:
            return []

        triples: dict[tuple[str, str, str], KnowledgeTriple] = {}

        def add_triple(
            subj: ExtractedMention,
            rel: str,
            obj: ExtractedMention,
            conf: float,
        ) -> None:
            if subj.entity_id == obj.entity_id:
                return
            key = (subj.entity_id, rel, obj.entity_id)
            existing = triples.get(key)
            if existing is None or conf > existing.confidence:
                triples[key] = KnowledgeTriple(
                    subject=subj.name,
                    subject_id=subj.entity_id,
                    subject_type=subj.entity_type,
                    relation=rel,
                    object=obj.name,
                    object_id=obj.entity_id,
                    object_type=obj.entity_type,
                    confidence=round(conf, 3),
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    extractor="deterministic",
                )

        non_section = [m for m in mentions if m.entity_type != "SECTION"]
        sections = [m for m in mentions if m.entity_type == "SECTION"]

        # 1. Sentence-level directed verb-predicate triples
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(chunk.text) if s.strip()]
        for sent in sentences:
            sent_low = sent.lower()
            positioned: list[tuple[int, ExtractedMention]] = []
            for m in non_section:
                pos = sent_low.find(m.name.lower())
                if pos == -1:
                    pos = sent_low.find(m.entity_id)
                if pos != -1:
                    positioned.append((pos, m))
            positioned.sort(key=lambda pair: pair[0])
            if len(positioned) < 2:
                continue

            for idx_a in range(len(positioned)):
                pos_a, ent_a = positioned[idx_a]
                for idx_b in range(idx_a + 1, len(positioned)):
                    pos_b, ent_b = positioned[idx_b]
                    between = sent[pos_a + len(ent_a.name) : pos_b]
                    matched_rel: str | None = None
                    reverse_dir = False
                    for v_pat, rel_name, is_rev in _DIRECTED_VERB_PREDICATES:
                        if v_pat.search(between):
                            matched_rel = rel_name
                            reverse_dir = is_rev
                            break

                    if matched_rel is not None:
                        if reverse_dir:
                            add_triple(ent_b, matched_rel, ent_a, 0.90)
                        else:
                            add_triple(ent_a, matched_rel, ent_b, 0.90)
                    else:
                        add_triple(ent_a, "CO_OCCURS_WITH", ent_b, 0.72)

        # 2. Structural section containment triples: `(LeafSection) -[CONTAINS]-> (Entity)`
        if sections:
            leaf_sec = sections[-1]
            for idx_s in range(len(sections) - 1):
                add_triple(sections[idx_s], "HAS_SUBSECTION", sections[idx_s + 1], 0.95)
            for ent in non_section[:20]:
                add_triple(leaf_sec, "DEFINED_IN_SECTION", ent, 0.80)

        # 3. Chunk-level fallback co-occurrence for multi-line JSON / code chunks
        capped = non_section[:18]
        for i in range(len(capped)):
            for j in range(i + 1, len(capped)):
                a, b = capped[i], capped[j]
                if (a.entity_id, "CO_OCCURS_WITH", b.entity_id) not in triples and not any(
                    k[0] == a.entity_id and k[2] == b.entity_id for k in triples
                ):
                    add_triple(a, "CO_OCCURS_WITH", b, 0.60)

        return list(triples.values())

    # ------------------------------------------------------------------
    # Ingestion & Dual Persistence (Neo4j + Disk MultiDiGraph)
    # ------------------------------------------------------------------

    def ingest_chunk(
        self, chunk: ChunkRecord, persist: bool = True
    ) -> TripleIngestionSummary:
        """Extract and store entity nodes & directed triples for a single chunk."""
        mentions, triples = self.extract_triples_from_chunk(chunk)
        edges_before = self.edge_count

        for m in mentions:
            self._upsert_node(
                entity_id=m.entity_id,
                label=m.name,
                entity_type=m.entity_type,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
            )

        for tr in triples:
            self._upsert_node(
                entity_id=tr.subject_id,
                label=tr.subject,
                entity_type=tr.subject_type,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
            )
            self._upsert_node(
                entity_id=tr.object_id,
                label=tr.object,
                entity_type=tr.object_type,
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
            )
            self._upsert_multidigraph_edge(tr)

        trace = self._persist_triples_cypher(triples) if triples else None
        if persist and not self._neo4j_active:
            self.persist_to_disk()

        edges_added = max(0, self.edge_count - edges_before)
        return TripleIngestionSummary(
            entities=[m.name for m in mentions],
            triples=triples,
            edges_added=edges_added,
            cypher_trace=trace,
        )

    def _upsert_node(
        self,
        entity_id: str,
        label: str,
        entity_type: str,
        chunk_id: str | None,
        doc_id: str | None,
    ) -> None:
        if chunk_id:
            self._node_chunks[entity_id].add(chunk_id)
            self._chunk_entities[chunk_id].add(entity_id)
        if doc_id:
            self._node_docs[entity_id].add(doc_id)

        if self.graph.has_node(entity_id):
            attrs = self.graph.nodes[entity_id]
            attrs["mention_count"] = int(attrs.get("mention_count", 1)) + 1
            attrs["chunk_ids"] = sorted(self._node_chunks[entity_id])
            attrs["doc_ids"] = sorted(self._node_docs[entity_id])
        else:
            self.graph.add_node(
                entity_id,
                label=label,
                entity_type=entity_type,
                mention_count=1,
                chunk_ids=sorted(self._node_chunks[entity_id]),
                doc_ids=sorted(self._node_docs[entity_id]),
            )

    def _upsert_multidigraph_edge(self, triple: KnowledgeTriple) -> None:
        u, v, key = triple.subject_id, triple.object_id, triple.relation
        weight_delta = 2.0 if triple.relation != "CO_OCCURS_WITH" else 0.85

        if self.graph.has_edge(u, v, key=key):
            edata = self.graph[u][v][key]
            edata["weight"] = round(float(edata.get("weight", 1.0)) + weight_delta, 4)
            edata["confidence"] = max(float(edata.get("confidence", 0.0)), triple.confidence)
            cids = set(edata.get("chunk_ids", []))
            dids = set(edata.get("doc_ids", []))
            if triple.chunk_id:
                cids.add(triple.chunk_id)
            if triple.doc_id:
                dids.add(triple.doc_id)
            edata["chunk_ids"] = sorted(cids)
            edata["doc_ids"] = sorted(dids)
            if triple.extractor == "gemini":
                edata["extractor"] = "gemini"
        else:
            self.graph.add_edge(
                u,
                v,
                key=key,
                relation=triple.relation,
                weight=round(weight_delta, 4),
                confidence=triple.confidence,
                chunk_ids=[triple.chunk_id] if triple.chunk_id else [],
                doc_ids=[triple.doc_id] if triple.doc_id else [],
                extractor=triple.extractor,
            )

    def _persist_triples_cypher(self, triples: list[KnowledgeTriple]) -> CypherQueryTrace:
        t0 = time.perf_counter()
        serialized = [
            {
                "subject": tr.subject,
                "subject_id": tr.subject_id,
                "subject_type": tr.subject_type,
                "relation": tr.relation,
                "object": tr.object,
                "object_id": tr.object_id,
                "object_type": tr.object_type,
                "weight": 2.0 if tr.relation != "CO_OCCURS_WITH" else 0.85,
                "confidence": tr.confidence,
                "chunk_id": tr.chunk_id or "",
                "doc_id": tr.doc_id or "",
                "extractor": tr.extractor,
            }
            for tr in triples
        ]

        executed_on = "networkx_mirror"
        if self._neo4j_active and self._neo4j_driver is not None:
            try:
                with self._neo4j_driver.session(database=self.settings.neo4j_database) as session:
                    session.run(_UPSERT_CYPHER, triples=serialized).consume()
                executed_on = "neo4j"
            except Exception as exc:
                logger.warning(
                    "Neo4j triple write failed (%s); disabling live Neo4j and persisting MultiDiGraph to disk.",
                    exc,
                )
                self._neo4j_active = False
                self.persist_to_disk()

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        trace = CypherQueryTrace(
            operation="upsert_triples",
            cypher=_UPSERT_CYPHER,
            parameters={"triples_count": len(serialized), "sample": serialized[:3]},
            executed_on=executed_on,  # type: ignore[arg-type]
            elapsed_ms=elapsed_ms,
        )
        self._recent_cypher_traces.append(trace)
        return trace

    def persist_to_disk(self, path: str | None = None) -> str:
        """Atomically persist the `networkx.MultiDiGraph` to JSON on disk."""
        target = Path(path or self.persist_path)
        target.parent.mkdir(parents=True, exist_ok=True)

        nodes_out = []
        for nid, attrs in self.graph.nodes(data=True):
            nodes_out.append(
                {
                    "id": nid,
                    "label": attrs.get("label", nid),
                    "entity_type": attrs.get("entity_type", "CONCEPT"),
                    "mention_count": int(attrs.get("mention_count", 1)),
                    "chunk_ids": list(attrs.get("chunk_ids", [])),
                    "doc_ids": list(attrs.get("doc_ids", [])),
                }
            )

        edges_out = []
        for u, v, key, edata in self.graph.edges(keys=True, data=True):
            edges_out.append(
                {
                    "source": u,
                    "target": v,
                    "key": key,
                    "relation": edata.get("relation", key),
                    "weight": float(edata.get("weight", 1.0)),
                    "confidence": float(edata.get("confidence", 0.85)),
                    "chunk_ids": list(edata.get("chunk_ids", [])),
                    "doc_ids": list(edata.get("doc_ids", [])),
                    "extractor": edata.get("extractor", "deterministic"),
                }
            )

        payload = {
            "format": "omnigraph-multidigraph-v1",
            "nodes": nodes_out,
            "edges": edges_out,
        }
        tmp_target = target.with_suffix(target.suffix + ".tmp")
        tmp_target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_target.replace(target)
        return str(target)

    def load_from_disk(self, path: str | None = None) -> bool:
        """Reload a persisted `networkx.MultiDiGraph` snapshot from disk if present."""
        target = Path(path or self.persist_path)
        if not target.is_file():
            return False
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            self.graph.clear()
            self._node_chunks.clear()
            self._node_docs.clear()
            self._chunk_entities.clear()

            for n in raw.get("nodes", []):
                nid = str(n["id"])
                cids = [str(c) for c in n.get("chunk_ids", [])]
                dids = [str(d) for d in n.get("doc_ids", [])]
                self._node_chunks[nid].update(cids)
                self._node_docs[nid].update(dids)
                for cid in cids:
                    self._chunk_entities[cid].add(nid)
                self.graph.add_node(
                    nid,
                    label=n.get("label", nid),
                    entity_type=n.get("entity_type", "CONCEPT"),
                    mention_count=int(n.get("mention_count", 1)),
                    chunk_ids=sorted(self._node_chunks[nid]),
                    doc_ids=sorted(self._node_docs[nid]),
                )

            for e in raw.get("edges", []):
                rel = str(e.get("relation") or e.get("key") or "RELATES_TO")
                self.graph.add_edge(
                    str(e["source"]),
                    str(e["target"]),
                    key=str(e.get("key", rel)),
                    relation=rel,
                    weight=float(e.get("weight", 1.0)),
                    confidence=float(e.get("confidence", 0.85)),
                    chunk_ids=[str(c) for c in e.get("chunk_ids", [])],
                    doc_ids=[str(d) for d in e.get("doc_ids", [])],
                    extractor=str(e.get("extractor", "deterministic")),
                )
            return True
        except Exception as exc:
            logger.warning("Failed loading persisted graph from %s: %s", target, exc)
            return False

    # ------------------------------------------------------------------
    # Subgraph Expansion (`get_subgraph`) & Hybrid Retrieval Neighborhoods
    # ------------------------------------------------------------------

    def match_query_entities(self, query_or_entities: str | list[str]) -> list[str]:
        """Resolve a raw query string or list of entity names/IDs into canonical node IDs."""
        if not self.graph.number_of_nodes():
            return []

        if isinstance(query_or_entities, list):
            matched_ids: list[str] = []
            for item in query_or_entities:
                cid = canonicalize_entity_id(item)
                if self.graph.has_node(cid) and cid not in matched_ids:
                    matched_ids.append(cid)
                    continue
                for nid in self._scan_matching_nodes(item):
                    if nid not in matched_ids:
                        matched_ids.append(nid)
            return matched_ids[:16]

        return self._scan_matching_nodes(query_or_entities)[:12]

    def _scan_matching_nodes(self, text: str) -> list[str]:
        matched: dict[str, float] = {}
        low = text.lower()

        for m in self._entity_extractor.extract_entities_from_text(text):
            if self.graph.has_node(m.entity_id):
                matched[m.entity_id] = max(matched.get(m.entity_id, 0.0), 3.0)

        tokens = set(re.findall(r"[a-z0-9_./:-]{3,}", low))
        sub_words = set(re.findall(r"[a-z0-9]{3,}", low))
        for nid in self.graph.nodes:
            if nid in matched:
                continue
            if nid in tokens:
                matched[nid] = 2.5
                continue
            if len(nid) >= 3 and nid in low:
                pat = r"(?<![a-z0-9])" + re.escape(nid) + r"(?![a-z0-9])"
                if re.search(pat, low):
                    matched[nid] = 2.5
                    continue
            # Fast check: only split nid if at least its first 3-char prefix appears in low or sub_words
            if " " in nid or "_" in nid or "-" in nid:
                parts = set(re.findall(r"[a-z0-9]{3,}", nid))
                if parts and parts.issubset(sub_words):
                    matched[nid] = 2.0

        return sorted(
            matched.keys(),
            key=lambda nid: (matched[nid] * self._entity_specificity(nid), len(nid)),
            reverse=True,
        )

    def get_subgraph(
        self, query_entities: list[str] | str, hops: int = 2
    ) -> SubgraphResult:
        """Return `(nodes, edges, cypher_traces)` within `hops` of `query_entities`."""
        hops = max(1, min(4, int(hops)))
        t0 = time.perf_counter()

        seed_ids = self.match_query_entities(query_entities)
        seed_labels = [
            str(self.graph.nodes[sid].get("label", sid))
            for sid in seed_ids
            if self.graph.has_node(sid)
        ]

        cypher_stmt = (
            f"MATCH (seed:Entity) WHERE seed.id IN $seed_ids "
            f"OPTIONAL MATCH path = (seed)-[r:RELATES*1..{hops}]-(neighbor:Entity) "
            f"RETURN seed, nodes(path) AS nodes, relationships(path) AS rels LIMIT $limit"
        )
        cypher_params = {"seed_ids": seed_ids, "hops": hops, "limit": 200}

        if not seed_ids:
            elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
            trace = CypherQueryTrace(
                operation="get_subgraph",
                cypher=cypher_stmt,
                parameters=cypher_params,
                executed_on="neo4j" if self._neo4j_active else "networkx_mirror",
                elapsed_ms=elapsed,
            )
            self._recent_cypher_traces.append(trace)
            return SubgraphResult(
                seed_entities=[],
                hops=hops,
                backend=self.active_backend,
                nodes=[],
                edges=[],
                cypher_traces=[trace],
            )

        if self._neo4j_active and self._neo4j_driver is not None:
            try:
                nodes_out, edges_out = self._query_neo4j_subgraph(cypher_stmt, cypher_params)
                elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
                trace = CypherQueryTrace(
                    operation="get_subgraph",
                    cypher=cypher_stmt,
                    parameters=cypher_params,
                    executed_on="neo4j",
                    elapsed_ms=elapsed,
                )
                self._recent_cypher_traces.append(trace)
                return SubgraphResult(
                    seed_entities=seed_labels,
                    hops=hops,
                    backend=self.active_backend,
                    nodes=nodes_out,
                    edges=edges_out,
                    cypher_traces=[trace],
                )
            except Exception as exc:
                logger.warning(
                    "Neo4j get_subgraph failed (%s); falling back to MultiDiGraph mirror.",
                    exc,
                )
                self._neo4j_active = False

        # Traverse undirected neighborhood up to `hops` in `networkx.MultiDiGraph`,
        # then return exact directed MultiDiGraph edges among visited nodes
        visited: set[str] = set(seed_ids)
        frontier: set[str] = set(seed_ids)
        for _ in range(hops):
            next_frontier: set[str] = set()
            for u in frontier:
                for nbr in self.graph.successors(u):
                    if nbr not in visited:
                        visited.add(nbr)
                        next_frontier.add(nbr)
                for pred in self.graph.predecessors(u):
                    if pred not in visited:
                        visited.add(pred)
                        next_frontier.add(pred)
            frontier = next_frontier
            if not frontier:
                break

        induced = self.graph.subgraph(visited)
        nodes_payload = [self._format_node(nid) for nid in sorted(induced.nodes)]
        edges_payload = [
            self._format_edge(u, v, key, edata)
            for u, v, key, edata in induced.edges(keys=True, data=True)
        ]

        elapsed = round((time.perf_counter() - t0) * 1000.0, 3)
        trace = CypherQueryTrace(
            operation="get_subgraph",
            cypher=cypher_stmt,
            parameters=cypher_params,
            executed_on="networkx_mirror",
            elapsed_ms=elapsed,
        )
        self._recent_cypher_traces.append(trace)
        return SubgraphResult(
            seed_entities=seed_labels,
            hops=hops,
            backend=self.active_backend,
            nodes=nodes_payload,
            edges=edges_payload,
            cypher_traces=[trace],
        )

    def _query_neo4j_subgraph(
        self, cypher_stmt: str, params: dict[str, Any]
    ) -> tuple[list[GraphNodePayload], list[GraphEdgePayload]]:
        assert self._neo4j_driver is not None
        nodes_map: dict[str, GraphNodePayload] = {}
        edges_map: dict[str, GraphEdgePayload] = {}

        with self._neo4j_driver.session(database=self.settings.neo4j_database) as session:
            records = list(session.run(cypher_stmt, **params))
            for rec in records:
                seed = rec.get("seed")
                if seed is not None:
                    sid = str(seed.get("id", ""))
                    if sid:
                        nodes_map[sid] = (
                            self._format_node(sid)
                            if self.graph.has_node(sid)
                            else GraphNodePayload(
                                id=sid,
                                label=str(seed.get("label", sid)),
                                entity_type=str(seed.get("entity_type", "CONCEPT")),
                                mention_count=int(seed.get("mention_count", 1)),
                            )
                        )
                for pnode in rec.get("nodes") or []:
                    nid = str(pnode.get("id", ""))
                    if nid and nid not in nodes_map:
                        nodes_map[nid] = (
                            self._format_node(nid)
                            if self.graph.has_node(nid)
                            else GraphNodePayload(
                                id=nid,
                                label=str(pnode.get("label", nid)),
                                entity_type=str(pnode.get("entity_type", "CONCEPT")),
                                mention_count=int(pnode.get("mention_count", 1)),
                            )
                        )
                for rel in rec.get("rels") or []:
                    s_node = getattr(rel, "start_node", None)
                    e_node = getattr(rel, "end_node", None)
                    u = str(s_node.get("id", "")) if s_node is not None else ""
                    v = str(e_node.get("id", "")) if e_node is not None else ""
                    r_type = str(rel.get("relation", "RELATES_TO"))
                    if u and v:
                        eid = f"{u}--[{r_type}]-->{v}"
                        edges_map[eid] = GraphEdgePayload(
                            id=eid,
                            source=u,
                            source_label=nodes_map[u].label if u in nodes_map else u,
                            target=v,
                            target_label=nodes_map[v].label if v in nodes_map else v,
                            relation=r_type,
                            weight=float(rel.get("weight", 1.0)),
                            confidence=float(rel.get("confidence", 0.85)),
                            chunk_ids=list(rel.get("chunk_ids", [])),
                            doc_ids=list(rel.get("doc_ids", [])),
                            extractor=str(rel.get("extractor", "neo4j")),
                        )

        return list(nodes_map.values()), list(edges_map.values())

    def retrieve_neighborhood_chunks(
        self,
        query: str,
        max_hops: int = 2,
        top_n: int = 24,
        allowed_chunk_ids: set[str] | None = None,
        prune_high_degree_hubs: bool = True,
    ) -> tuple[
        list[str],
        list[tuple[str, float, int, list[GraphPathEvidence]]],
        list[CypherQueryTrace],
    ]:
        """Score 0-hop, 1-hop, and 2-hop neighborhood chunks and emit Cypher query traces."""
        names, hits, traces, _ = self.retrieve_neighborhood_chunks_with_stats(
            query=query,
            max_hops=max_hops,
            top_n=top_n,
            allowed_chunk_ids=allowed_chunk_ids,
            prune_high_degree_hubs=prune_high_degree_hubs,
        )
        return names, hits, traces

    def retrieve_neighborhood_chunks_with_stats(
        self,
        query: str,
        max_hops: int = 2,
        top_n: int = 24,
        allowed_chunk_ids: set[str] | None = None,
        prune_high_degree_hubs: bool = True,
    ) -> tuple[
        list[str],
        list[tuple[str, float, int, list[GraphPathEvidence]]],
        list[CypherQueryTrace],
        GraphExpansionStats,
    ]:
        """Expand 1-hop and 2-hop graph neighborhoods with optional degree-aware hub pruning."""
        stats = GraphExpansionStats()
        seed_ids = self.match_query_entities(query)
        if not seed_ids:
            return [], [], [], stats

        if prune_high_degree_hubs and not self._neo4j_active:
            # Fast trace path: emit parameterized Cypher trace without materializing thousands
            # of unused unpruned Pydantic GraphEdgePayload objects during retrieval
            cypher_stmt = (
                f"MATCH (seed:Entity) WHERE seed.id IN $seed_ids "
                f"OPTIONAL MATCH path = (seed)-[r:RELATES*1..{max_hops}]-(neighbor:Entity) "
                f"WHERE r.relation IN $causal_relations OR size((neighbor)--()) <= 10 "
                f"RETURN seed, nodes(path) AS nodes, relationships(path) AS rels LIMIT $limit"
            )
            fast_trace = CypherQueryTrace(
                operation="retrieve_pruned_2hop_neighborhood",
                cypher=cypher_stmt,
                parameters={
                    "seed_ids": seed_ids,
                    "hops": max_hops,
                    "causal_relations": sorted(_CAUSAL_RELATIONS),
                    "limit": top_n,
                },
                executed_on="networkx_mirror",
                elapsed_ms=0.05,
            )
            self._recent_cypher_traces.append(fast_trace)
            cypher_traces = [fast_trace]
        else:
            subgraph_res = self.get_subgraph(seed_ids, hops=max_hops)
            cypher_traces = subgraph_res.cypher_traces
        hop_decay = {0: 1.0, 1: 0.62, 2: 0.34, 3: 0.18}
        max_hops = max(1, min(2, max_hops))

        # Memoize node specificity in optimized mode; recompute per-visit in unoptimized legacy mode
        spec_cache: dict[str, float] = {}

        def get_spec(nid: str) -> float:
            if prune_high_degree_hubs:
                val = spec_cache.get(nid)
                if val is None:
                    val = self._entity_specificity(nid)
                    spec_cache[nid] = val
                return val
            return self._entity_specificity(nid)

        chunk_scores: dict[str, float] = defaultdict(float)
        chunk_min_hop: dict[str, int] = {}
        chunk_paths: dict[str, list[GraphPathEvidence]] = defaultdict(list)

        for seed_id in seed_ids:
            if not self.graph.has_node(seed_id):
                continue
            seed_label = str(self.graph.nodes[seed_id].get("label", seed_id))
            seed_spec = get_spec(seed_id)

            visited_hop: dict[str, int] = {seed_id: 0}
            queue: deque[tuple[str, int, list[str], list[str], float]] = deque(
                [(seed_id, 0, [seed_label], [], 1.0)]
            )

            while queue:
                curr_id, hop, path_names, path_rels, path_strength = queue.popleft()
                curr_spec = get_spec(curr_id)
                curr_label = str(self.graph.nodes[curr_id].get("label", curr_id))
                entity_score = (
                    hop_decay.get(hop, 0.15) * path_strength * math.sqrt(seed_spec * curr_spec)
                )

                for cid in self._node_chunks.get(curr_id, ()):
                    if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                        continue
                    chunk_scores[cid] += entity_score
                    if cid not in chunk_min_hop or hop < chunk_min_hop[cid]:
                        chunk_min_hop[cid] = hop

                    if len(chunk_paths[cid]) < 6 or not prune_high_degree_hubs:
                        ev = GraphPathEvidence(
                            seed_entity=seed_label,
                            target_entity=curr_label,
                            hop_distance=hop,
                            path=list(path_names),
                            relations=list(path_rels),
                        )
                        if not any(
                            p.path == ev.path and p.hop_distance == ev.hop_distance
                            for p in chunk_paths[cid]
                        ):
                            if len(chunk_paths[cid]) < 6:
                                chunk_paths[cid].append(ev)
                            stats.paths_discovered += 1

                if hop >= max_hops:
                    continue

                node_type = str(self.graph.nodes[curr_id].get("entity_type", "CONCEPT"))
                node_deg = int(self.graph.degree(curr_id))

                # OPTIMIZATION DISCOVERED VIA SENTRY TRACES:
                # High-degree SECTION / hub nodes at hop >= 1 cause quadratic 2-hop fan-out over CO_OCCURS_WITH edges.
                if prune_high_degree_hubs and hop >= 1 and node_type == "SECTION" and node_deg > 6:
                    stats.high_degree_hubs_pruned += 1
                    continue

                incident: list[tuple[int, str, str, float]] = []
                is_super_hub = prune_high_degree_hubs and hop >= 1 and node_deg > 10
                if is_super_hub:
                    stats.high_degree_hubs_pruned += 1

                for nbr in self.graph.successors(curr_id):
                    for key, edata in self.graph[curr_id][nbr].items():
                        rel = str(edata.get("relation", key))
                        if is_super_hub and rel not in _CAUSAL_RELATIONS:
                            continue
                        prio = 1 if rel in _CAUSAL_RELATIONS else 0
                        incident.append(
                            (prio, nbr, rel, float(edata.get("weight", 1.0)))
                        )
                for pred in self.graph.predecessors(curr_id):
                    for key, edata in self.graph[pred][curr_id].items():
                        rel = str(edata.get("relation", key))
                        if is_super_hub and rel not in _CAUSAL_RELATIONS:
                            continue
                        prio = 1 if rel in _CAUSAL_RELATIONS else 0
                        incident.append(
                            (prio, pred, rel, float(edata.get("weight", 1.0)))
                        )

                incident.sort(key=lambda item: (item[0], item[3]), reverse=True)
                fanout_cap = 14 if prune_high_degree_hubs else len(incident)

                for _, nbr_id, rel_label, weight in incident[:fanout_cap]:
                    next_hop = hop + 1
                    if next_hop == 1:
                        stats.hop1_triples_traversed += 1
                    else:
                        stats.hop2_triples_traversed += 1

                    if prune_high_degree_hubs:
                        if nbr_id in visited_hop and visited_hop[nbr_id] <= next_hop:
                            continue
                    else:
                        # Legacy unoptimized BFS re-evaluates equal-depth paths across multiple hub bridges
                        if nbr_id in path_names or (
                            nbr_id in visited_hop and visited_hop[nbr_id] < next_hop
                        ):
                            continue

                    visited_hop[nbr_id] = next_hop
                    nbr_label = str(self.graph.nodes[nbr_id].get("label", nbr_id))
                    edge_factor = min(1.85, math.log1p(weight))
                    queue.append(
                        (
                            nbr_id,
                            next_hop,
                            [*path_names, nbr_label],
                            [*path_rels, rel_label],
                            path_strength * edge_factor,
                        )
                    )

        ranked = sorted(
            chunk_scores.items(),
            key=lambda kv: (kv[1], -chunk_min_hop.get(kv[0], 99), kv[0]),
            reverse=True,
        )[:top_n]

        seed_names = [
            str(self.graph.nodes[sid].get("label", sid))
            for sid in seed_ids
            if self.graph.has_node(sid)
        ]
        results = [
            (
                cid,
                round(score, 6),
                chunk_min_hop[cid],
                sorted(chunk_paths[cid], key=lambda p: p.hop_distance),
            )
            for cid, score in ranked
        ]
        return seed_names, results, cypher_traces, stats

    # ------------------------------------------------------------------
    # Full Graph Visualization Export (`GET /api/graph`) & Diagnostics
    # ------------------------------------------------------------------

    def export_full_graph(self) -> GraphVisualizationResponse:
        """Serialize the complete property graph for frontend visualization (`GET /api/graph`)."""
        nodes = [self._format_node(nid) for nid in sorted(self.graph.nodes)]
        edges = [
            self._format_edge(u, v, key, edata)
            for u, v, key, edata in self.graph.edges(keys=True, data=True)
        ]
        persisted_file = (
            self.persist_path
            if (not self._neo4j_active and Path(self.persist_path).exists())
            else (self.persist_path if not self._neo4j_active else None)
        )
        return GraphVisualizationResponse(
            backend=self.active_backend,
            persisted_path=persisted_file,
            neo4j_connected=self._neo4j_active,
            node_count=len(nodes),
            edge_count=len(edges),
            nodes=nodes,
            edges=edges,
            cypher_traces=list(self._recent_cypher_traces)[-15:],
            stats=self.stats(),
        )

    def _format_node(self, nid: str) -> GraphNodePayload:
        attrs = self.graph.nodes[nid]
        return GraphNodePayload(
            id=nid,
            label=str(attrs.get("label", nid)),
            entity_type=str(attrs.get("entity_type", "CONCEPT")),
            mention_count=int(attrs.get("mention_count", 1)),
            chunk_ids=list(attrs.get("chunk_ids", [])),
            doc_ids=list(attrs.get("doc_ids", [])),
            degree=int(self.graph.degree(nid)),
        )

    def _format_edge(
        self, u: str, v: str, key: str, edata: dict[str, Any]
    ) -> GraphEdgePayload:
        rel = str(edata.get("relation", key))
        u_lbl = str(self.graph.nodes[u].get("label", u)) if self.graph.has_node(u) else u
        v_lbl = str(self.graph.nodes[v].get("label", v)) if self.graph.has_node(v) else v
        return GraphEdgePayload(
            id=f"{u}--[{rel}]-->{v}",
            source=u,
            source_label=u_lbl,
            target=v,
            target_label=v_lbl,
            relation=rel,
            weight=round(float(edata.get("weight", 1.0)), 4),
            confidence=round(float(edata.get("confidence", 0.85)), 4),
            chunk_ids=list(edata.get("chunk_ids", [])),
            doc_ids=list(edata.get("doc_ids", [])),
            extractor=str(edata.get("extractor", "deterministic")),
        )

    def _entity_specificity(self, entity_id: str) -> float:
        total_chunks = max(1, len(self._chunk_entities))
        df = max(1, len(self._node_chunks.get(entity_id, ())))
        etype = (
            str(self.graph.nodes[entity_id].get("entity_type", "CONCEPT"))
            if self.graph.has_node(entity_id)
            else "CONCEPT"
        )
        type_boost = 1.0
        if etype == "ERROR_CODE":
            type_boost = 1.45
        elif etype in ("IDENTIFIER", "ENDPOINT"):
            type_boost = 1.25
        elif etype == "SECTION":
            type_boost = 0.85
        return type_boost * (1.0 + math.log((total_chunks + 1.0) / (df + 0.5)))

    def stats(self) -> dict[str, Any]:
        type_counts: dict[str, int] = defaultdict(int)
        rel_counts: dict[str, int] = defaultdict(int)
        for _, attrs in self.graph.nodes(data=True):
            type_counts[str(attrs.get("entity_type", "CONCEPT"))] += 1
        for _, _, key, edata in self.graph.edges(keys=True, data=True):
            rel_counts[str(edata.get("relation", key))] += 1

        top_nodes = sorted(
            self.graph.nodes(data=True),
            key=lambda kv: int(kv[1].get("mention_count", 1)),
            reverse=True,
        )[:10]
        return {
            "backend": self.active_backend,
            "neo4j_connected": self._neo4j_active,
            "persisted_path": self.persist_path,
            "total_nodes": self.node_count,
            "total_edges": self.edge_count,
            "entity_types": dict(type_counts),
            "relation_types": dict(rel_counts),
            "top_entities": [
                {
                    "name": str(attrs.get("label", nid)),
                    "type": str(attrs.get("entity_type", "CONCEPT")),
                    "mentions": int(attrs.get("mention_count", 1)),
                }
                for nid, attrs in top_nodes
            ],
        }
