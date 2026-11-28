"""Comprehensive unit & integration tests for the OmniGraphRAG FastAPI Engine."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import networkx as nx
import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.adapters.superlinked_idx import SuperlinkedMultiAttributeIndex
from app.chunker import StructureAwareChunker
from app.config import EngineSettings
from app.graph_store import GraphStore
from app.hybrid_retriever import HybridRetriever
from app.main import create_app
from app.schemas import DocumentInput, DocumentType
from app.verifier import GroundingVerifier


# ---------------------------------------------------------------------------
# 1. Structure-Aware Chunker Tests (Markdown, Text, JSON, Code)
# ---------------------------------------------------------------------------


def test_markdown_chunking_preserves_headers_fences_and_exact_offsets() -> None:
    md_doc = (
        "# Storage Architecture\n"
        "OmniGraph uses tiered storage for resilience.\n\n"
        "## Write Path\n"
        "```python\n"
        "# Inside code fence: must NOT become a Markdown H1 header\n"
        "def write_wal(record):\n"
        "    return True\n"
        "```\n\n"
        "### Replication Quorum\n"
        "Synchronous quorum requires 2 of 3 replicas before acknowledging writes. "
        "If quorum is lost, the leader raises ERR_WAL_QUORUM_503 immediately.\n"
    )
    chunker = StructureAwareChunker(chunk_size=220, chunk_overlap=40)
    doc_id, dtype, chunks = chunker.chunk_document(
        DocumentInput(
            doc_id="storage-spec",
            title="OmniGraph Spec",
            content=md_doc,
            doc_type=DocumentType.AUTO,
            timestamp="2026-11-28T00:00:00Z",
            metadata={"author": "infra-team"},
        )
    )

    assert doc_id == "storage-spec"
    assert dtype == DocumentType.MARKDOWN
    assert len(chunks) >= 3

    for c in chunks:
        assert md_doc[c.char_start : c.char_end] == c.text
        assert c.chunk_id.startswith("storage-spec::c")
        assert c.ingested_at
        assert c.source_timestamp == "2026-11-28T00:00:00Z"
        assert c.metadata["author"] == "infra-team"
        assert "Inside code fence: must NOT become a Markdown H1 header" not in c.parent_headers

    quorum_chunks = [c for c in chunks if "ERR_WAL_QUORUM_503" in c.text]
    assert quorum_chunks
    assert quorum_chunks[0].parent_headers == [
        "OmniGraph Spec",
        "Storage Architecture",
        "Write Path",
        "Replication Quorum",
    ]


def test_json_and_code_chunking_preserve_structure_and_offsets() -> None:
    payload = {
        "services": {
            "auth_gateway": {
                "timeout_ms": 2500,
                "error_code": "ERR_GW_TIMEOUT_504",
                "description": "Handles JWT verification and upstream token introspection.",
            },
            "billing_worker": {
                "retry_limit": 5,
                "error_code": "ERR_STRIPE_WEBHOOK_402",
                "description": "Processes ledger settlements asynchronously via Kafka.",
            },
        }
    }
    raw_json = json.dumps(payload, indent=2)
    chunker = StructureAwareChunker(chunk_size=180, chunk_overlap=25)
    _, j_type, j_chunks = chunker.chunk_document(
        DocumentInput(doc_id="cfg-json", content=raw_json, filename="services.json")
    )
    assert j_type == DocumentType.JSON
    assert len(j_chunks) >= 2
    for c in j_chunks:
        assert raw_json[c.char_start : c.char_end] == c.text
    assert any("auth_gateway" in c.parent_headers for c in j_chunks)
    assert any("billing_worker" in c.parent_headers for c in j_chunks)

    raw_code = (
        "class TokenValidator:\n"
        "    def verify_signature(self, token: str) -> bool:\n"
        "        if not token:\n"
        "            raise RuntimeError('ERR_EMPTY_TOKEN')\n"
        "        return True\n\n"
        "    async def refresh_keyset(self) -> None:\n"
        "        await self._fetch_jwks()\n"
    )
    _, c_type, c_chunks = chunker.chunk_document(
        DocumentInput(doc_id="validator-py", content=raw_code, filename="validator.py"),
        chunk_size=140,
        chunk_overlap=20,
    )
    assert c_type == DocumentType.CODE
    for c in c_chunks:
        assert raw_code[c.char_start : c.char_end] == c.text
    assert any(
        "class TokenValidator" in c.parent_headers and "def refresh_keyset" in c.parent_headers
        for c in c_chunks
    )


def test_plain_text_overlap_and_section_detection() -> None:
    plain = (
        "1.1 Incident Summary\n"
        + ("The primary database experienced elevated replication lag across eu-west shards. " * 6)
        + "\n\n1.2 Mitigation Steps\n"
        + ("Operators throttled bulk backfill jobs and promoted standby replica node-07. " * 5)
    )
    chunker = StructureAwareChunker(chunk_size=240, chunk_overlap=50)
    _, t_type, t_chunks = chunker.chunk_document(
        DocumentInput(doc_id="postmortem-txt", content=plain, doc_type=DocumentType.TEXT)
    )
    assert t_type == DocumentType.TEXT
    assert len(t_chunks) >= 3
    for c in t_chunks:
        assert plain[c.char_start : c.char_end] == c.text
    sec1_chunks = [c for c in t_chunks if "1.1 Incident Summary" in c.parent_headers]
    assert len(sec1_chunks) >= 2
    assert sec1_chunks[1].char_start < sec1_chunks[0].char_end


# ---------------------------------------------------------------------------
# 2. 3-Way Hybrid Retriever, RRF Math, Multi-hop Graph, & Gemini/SVD Modes
# ---------------------------------------------------------------------------


def test_three_way_rrf_math_attribution_and_two_hop_graph_expansion(tmp_path: Path) -> None:
    settings = EngineSettings(
        gemini_api_key=None,
        rrf_k=60,
        svd_components=16,
        graph_persist_path=str(tmp_path / "rrf_graph.json"),
    )
    chunker = StructureAwareChunker(chunk_size=500, chunk_overlap=60)
    retriever = HybridRetriever(settings)

    corpus = [
        DocumentInput(
            doc_id="doc-edge",
            content=(
                "# Edge Routing\n"
                "CheckoutGateway validates incoming payment requests and calls SessionBroker "
                "to mint short-lived cryptographic session leases."
            ),
        ),
        DocumentInput(
            doc_id="doc-broker",
            content=(
                "# Broker Internals\n"
                "SessionBroker depends on VaultHSMCluster to sign ephemeral lease tokens "
                "using hardware-backed elliptic curve keys."
            ),
        ),
        DocumentInput(
            doc_id="doc-hsm",
            content=(
                "# Hardware Faults\n"
                "VaultHSMCluster halts signing operations and raises ERR_HSM_SEALED_0x99 "
                "whenever thermal tamper sensors trip in rack B4."
            ),
        ),
        DocumentInput(
            doc_id="doc-unrelated",
            content=(
                "# Frontend Styling\n"
                "CSS grid tokens control dark-mode typography spacing in the dashboard."
            ),
        ),
    ]

    for doc in corpus:
        did, _, chunks = chunker.chunk_document(doc)
        retriever.add_document_chunks(did, chunks)

    assert "local:tfidf-svd" in retriever.dense_index.active_backend

    outcome_hops = retriever.retrieve(query="CheckoutGateway", top_k=4, rrf_k=60, max_hops=2)
    by_doc = {r.doc_id: r for r in outcome_hops.results}
    assert "doc-edge" in by_doc
    assert "doc-broker" in by_doc
    assert "doc-hsm" in by_doc
    assert outcome_hops.cypher_traces

    hsm_res = by_doc["doc-hsm"]
    assert "graph" in hsm_res.attribution.retrievers
    assert hsm_res.attribution.min_graph_hops == 2
    assert any(p.hop_distance == 2 for p in hsm_res.attribution.graph_paths)

    outcome_err = retriever.retrieve(
        query="How to diagnose ERR_HSM_SEALED_0x99 in VaultHSMCluster?",
        top_k=4,
        rrf_k=60,
        max_hops=2,
    )
    assert outcome_err.results
    top = outcome_err.results[0]
    assert top.doc_id == "doc-hsm"
    assert set(top.attribution.retrievers) == {"dense", "bm25", "graph"}

    expected_rrf = 0.0
    for mod_score in (top.attribution.dense, top.attribution.bm25, top.attribution.graph):
        if mod_score.surfaced:
            assert mod_score.rank is not None and mod_score.rank >= 1
            contrib = 1.0 / (60 + mod_score.rank)
            assert pytest.approx(mod_score.rrf_contribution, abs=1e-7) == contrib
            expected_rrf += contrib
    assert pytest.approx(top.rrf_score, abs=1e-7) == expected_rrf


def test_gemini_text_embedding_004_path_when_api_key_set(tmp_path: Path) -> None:
    settings = EngineSettings(
        gemini_api_key="test-fake-gemini-key",
        gemini_embedding_model="text-embedding-004",
        graph_persist_path=str(tmp_path / "gemini_emb_graph.json"),
    )
    chunker = StructureAwareChunker()
    retriever = HybridRetriever(settings)

    mock_client = MagicMock()

    def fake_embed_content(model: str, contents: list[str], **kwargs):
        assert model == "text-embedding-004"
        embeddings = []
        for text in contents:
            vec = [1.0, 0.1, 0.0] if "consensus" in text.lower() else [0.1, 1.0, 0.0]
            embeddings.append(SimpleNamespace(values=vec))
        return SimpleNamespace(embeddings=embeddings)

    mock_client.models.embed_content.side_effect = fake_embed_content
    # Return structured JSON triples for GraphStore Gemini extraction too
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            [
                {
                    "subject": "Raft",
                    "subject_type": "CONCEPT",
                    "relation": "USES",
                    "object": "HeartbeatTimeouts",
                    "object_type": "CONCEPT",
                    "confidence": 0.96,
                }
            ]
        )
    )

    with (
        patch("app.hybrid_retriever.genai.Client", return_value=mock_client),
        patch("app.graph_store.genai.Client", return_value=mock_client),
    ):
        did, _, chunks = chunker.chunk_document(
            DocumentInput(
                doc_id="raft-doc",
                content="# Consensus\nRaft leader election uses randomized heartbeat timeouts.",
            )
        )
        retriever.add_document_chunks(did, chunks)
        outcome = retriever.retrieve("consensus leader election", top_k=3)

    assert outcome.embedding_backend == "gemini:text-embedding-004"
    assert outcome.results
    assert outcome.results[0].doc_id == "raft-doc"
    assert "dense" in outcome.results[0].attribution.retrievers
    assert mock_client.models.embed_content.call_count == 2


# ---------------------------------------------------------------------------
# 3. GraphStore: MultiDiGraph Disk Persistence, Neo4j Driver, & Cypher Traces
# ---------------------------------------------------------------------------


def test_graph_store_multidigraph_disk_persistence_and_get_subgraph(tmp_path: Path) -> None:
    persist_file = tmp_path / "persisted_kg.json"
    settings = EngineSettings(
        gemini_api_key=None,
        neo4j_uri=None,
        graph_persist_path=str(persist_file),
    )
    chunker = StructureAwareChunker()
    store = GraphStore(settings=settings, persist_path=str(persist_file), load_existing=False)
    assert isinstance(store.graph, nx.MultiDiGraph)

    _, _, c1 = chunker.chunk_document(
        DocumentInput(
            doc_id="d1",
            content="OrderOrchestrator calls InventoryLedger and depends on FraudScorer.",
        )
    )
    _, _, c2 = chunker.chunk_document(
        DocumentInput(
            doc_id="d2",
            content="InventoryLedger raises ERR_STOCK_NEGATIVE_422 during flash sales.",
        )
    )
    s1 = store.ingest_chunk(c1[0])
    s2 = store.ingest_chunk(c2[0])

    assert s1.triples and s2.triples
    assert persist_file.is_file()

    # Verify directed verb-extracted relations exist on the MultiDiGraph
    sub = store.get_subgraph(["OrderOrchestrator"], hops=2)
    assert "OrderOrchestrator" in sub.seed_entities
    node_ids = {n.id for n in sub.nodes}
    assert "orderorchestrator" in node_ids
    assert "inventoryledger" in node_ids
    assert "err_stock_negative_422" in node_ids

    relations_found = {e.relation for e in sub.edges}
    assert "CALLS" in relations_found or "DEPENDS_ON" in relations_found
    assert "TRIGGERS" in relations_found
    assert sub.cypher_traces
    assert sub.cypher_traces[0].executed_on == "networkx_mirror"
    assert "MATCH (seed:Entity)" in sub.cypher_traces[0].cypher

    # Reload into a brand-new GraphStore from disk snapshot
    reloaded = GraphStore(
        settings=settings, persist_path=str(persist_file), load_existing=True
    )
    assert reloaded.node_count == store.node_count
    assert reloaded.edge_count == store.edge_count
    sub_reloaded = reloaded.get_subgraph(["OrderOrchestrator"], hops=2)
    assert {n.id for n in sub_reloaded.nodes} == node_ids


def test_graph_store_neo4j_driver_execution_and_offline_fallback(tmp_path: Path) -> None:
    mock_driver = MagicMock()
    mock_session = MagicMock()
    mock_driver.session.return_value.__enter__.return_value = mock_session

    # Mock a Neo4j subgraph record response
    fake_seed = {"id": "apigateway", "label": "ApiGateway", "entity_type": "COMPONENT", "mention_count": 1}
    fake_nbr = {"id": "authservice", "label": "AuthService", "entity_type": "COMPONENT", "mention_count": 1}
    fake_rel = MagicMock()
    fake_rel.start_node = fake_seed
    fake_rel.end_node = fake_nbr
    fake_rel.get.side_effect = lambda k, default=None: {
        "relation": "CALLS",
        "weight": 2.0,
        "confidence": 0.9,
        "chunk_ids": ["d::c0"],
        "doc_ids": ["d"],
        "extractor": "deterministic",
    }.get(k, default)

    mock_result = MagicMock()
    mock_result.__iter__.return_value = iter(
        [{"seed": fake_seed, "nodes": [fake_seed, fake_nbr], "rels": [fake_rel]}]
    )
    mock_session.run.return_value = mock_result

    neo_settings = EngineSettings(
        gemini_api_key=None,
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="secret",
        graph_persist_path=str(tmp_path / "neo_mirror.json"),
    )

    with patch("app.graph_store.GraphDatabase.driver", return_value=mock_driver):
        store = GraphStore(settings=neo_settings)
        assert store.neo4j_connected is True
        chunker = StructureAwareChunker()
        _, _, chunks = chunker.chunk_document(
            DocumentInput(doc_id="neo-doc", content="ApiGateway calls AuthService over mTLS.")
        )
        ing = store.ingest_chunk(chunks[0])
        assert ing.cypher_trace is not None
        assert ing.cypher_trace.executed_on == "neo4j"

        sub = store.get_subgraph(["ApiGateway"], hops=2)
        assert sub.cypher_traces[0].executed_on == "neo4j"
        assert any(e.relation == "CALLS" for e in sub.edges)
        store.close()


# ---------------------------------------------------------------------------
# 4. Superlinked Multi-Attribute Relevance Scorer (`ENABLE_MULTI_ATTRIBUTE_SCORING`)
# ---------------------------------------------------------------------------


def test_superlinked_multi_attribute_scorer_boosts_fresh_authoritative_docs(
    tmp_path: Path,
) -> None:
    settings = EngineSettings(
        gemini_api_key=None,
        enable_multi_attribute_scoring=True,
        semantic_weight=0.45,
        recency_weight=0.30,
        authority_weight=0.25,
        recency_half_life_days=30.0,
        graph_persist_path=str(tmp_path / "superlinked_graph.json"),
    )
    chunker = StructureAwareChunker()
    retriever = HybridRetriever(settings)

    # Ingest two nearly identical documents on TLS rotation:
    # 1) Stale + deprecated draft from 240 days earlier
    # 2) Fresh + official_spec runbook from today
    stale_doc = DocumentInput(
        doc_id="tls-deprecated-draft",
        content=(
            "# Certificate Rotation\n"
            "Rotate EnvoyProxy mTLS certificates every 90 days using CertManagerAgent."
        ),
        timestamp="2026-03-01T00:00:00Z",
        metadata={"source_type": "deprecated"},
    )
    fresh_spec = DocumentInput(
        doc_id="tls-official-spec",
        content=(
            "# Certificate Rotation\n"
            "Rotate EnvoyProxy mTLS certificates every 24 hours using CertManagerAgent."
        ),
        timestamp="2026-11-27T00:00:00Z",
        metadata={"source_type": "official_spec", "authority": 1.0},
    )

    for d in (stale_doc, fresh_spec):
        did, _, chks = chunker.chunk_document(d)
        retriever.add_document_chunks(did, chks)

    outcome = retriever.retrieve(
        query="How often should EnvoyProxy mTLS certificates rotate with CertManagerAgent?",
        top_k=2,
    )
    assert outcome.multi_attribute_enabled is True
    assert len(outcome.results) == 2

    first, second = outcome.results[0], outcome.results[1]
    assert first.doc_id == "tls-official-spec"
    assert second.doc_id == "tls-deprecated-draft"
    assert first.attribution.multi_attribute is not None
    assert second.attribution.multi_attribute is not None
    assert (
        first.attribution.multi_attribute.recency_score
        > second.attribution.multi_attribute.recency_score
    )
    assert (
        first.attribution.multi_attribute.authority_score
        > second.attribution.multi_attribute.authority_score
    )
    assert first.final_score > second.final_score


# ---------------------------------------------------------------------------
# 5. FastAPI Endpoints (`/api/ingest`, `/api/query`, `/api/graph`, `/api/metrics`)
# ---------------------------------------------------------------------------


def test_fastapi_endpoints_end_to_end_and_architectural_docstrings(tmp_path: Path) -> None:
    module_doc = main_module.__doc__ or ""
    assert "Reciprocal Rank Fusion" in module_doc
    assert "k = 60" in module_doc
    assert "Chunk Overlap" in module_doc

    test_settings = EngineSettings(
        gemini_api_key=None,
        graph_persist_path=str(tmp_path / "api_graph.json"),
    )
    client = TestClient(create_app(test_settings))

    # 1. Validation check: chunk_overlap >= chunk_size rejected with 422
    bad_resp = client.post(
        "/api/ingest",
        json={"content": "hello world", "chunk_size": 100, "chunk_overlap": 100},
    )
    assert bad_resp.status_code == 422

    # 2. Batch ingest Markdown + JSON
    ingest_resp = client.post(
        "/api/ingest",
        json={
            "chunk_size": 450,
            "chunk_overlap": 60,
            "documents": [
                {
                    "doc_id": "runbook-md",
                    "title": "Payment Runbook",
                    "doc_type": "markdown",
                    "timestamp": "2026-11-28T04:00:00Z",
                    "metadata": {"source_type": "runbook"},
                    "content": (
                        "# Payment Runbook\n"
                        "## Ledger Sequencer\n"
                        "LedgerSequencer persists double-entry journal batches into CockroachCluster. "
                        "When clock skew exceeds 250ms, LedgerSequencer aborts with ERR_HLC_SKEW_409."
                    ),
                },
                {
                    "doc_id": "cockroach-cfg",
                    "doc_type": "json",
                    "timestamp": "2026-11-20T00:00:00Z",
                    "metadata": {"source_type": "official_spec"},
                    "content": json.dumps(
                        {
                            "cluster": "CockroachCluster",
                            "ntp_daemon": "ChronySyncService",
                            "max_offset_ms": 250,
                            "remediation": "Restart ChronySyncService and verify stratum-1 peers.",
                        },
                        indent=2,
                    ),
                },
            ],
        },
    )
    assert ingest_resp.status_code == 200
    ing_data = ingest_resp.json()
    assert ing_data["documents_ingested"] == 2
    assert ing_data["total_chunks_created"] == 2
    assert ing_data["total_triples_extracted"] >= 2
    assert ing_data["total_graph_nodes"] >= 3
    assert ing_data["total_graph_edges"] >= 2

    # 3. Query endpoint with grounded generation + Cypher traces + multi-attribute override
    query_resp = client.post(
        "/api/query",
        json={
            "query": "What happens when LedgerSequencer hits ERR_HLC_SKEW_409 and how is CockroachCluster remediated?",
            "top_k": 5,
            "rrf_k": 60,
            "max_hops": 2,
            "enable_multi_attribute_scoring": True,
        },
    )
    assert query_resp.status_code == 200
    q_data = query_resp.json()
    assert q_data["answer"]
    assert q_data["multi_attribute_scoring_enabled"] is True
    assert q_data["cypher_traces"]
    assert len(q_data["results"]) == 2
    assert len(q_data["citations"]) == 2
    assert q_data["results"][0]["doc_id"] == "runbook-md"
    assert "bm25" in q_data["results"][0]["attribution"]["retrievers"]
    assert q_data["results"][0]["attribution"]["multi_attribute"]["enabled"] is True
    top_chunk_id = q_data["results"][0]["chunk_id"]
    assert f"[{top_chunk_id}]" in q_data["answer"]

    # 4. Full Knowledge Graph visualization endpoint (`GET /api/graph`)
    graph_resp = client.get("/api/graph")
    assert graph_resp.status_code == 200
    g_data = graph_resp.json()
    assert g_data["status"] == "ok"
    assert g_data["node_count"] >= 3
    assert g_data["edge_count"] >= 2
    assert len(g_data["nodes"]) == g_data["node_count"]
    assert len(g_data["edges"]) == g_data["edge_count"]
    assert g_data["cypher_traces"]

    # Also verify entity-filtered subgraph query on `/api/graph`
    sub_resp = client.get("/api/graph", params={"entities": "LedgerSequencer", "hops": 2})
    assert sub_resp.status_code == 200
    assert sub_resp.json()["node_count"] >= 2

    # 5. Metrics endpoint check
    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    m_data = metrics_resp.json()
    assert m_data["corpus"]["total_documents"] == 2
    assert m_data["ingestion_telemetry"]["total_ingest_requests"] == 1
    assert m_data["query_telemetry"]["total_queries"] == 1
    assert m_data["retriever_attribution_stats"]["total_surfaced_chunks"] == 2
    assert m_data["knowledge_graph"]["total_nodes"] >= 3
    assert m_data["verification_telemetry"]["avg_faithfulness_score"] >= 80.0


# ---------------------------------------------------------------------------
# 6. Mathematical Grounding Verifier (`app/verifier.py` & `strict_grounding`)
# ---------------------------------------------------------------------------


def test_verifier_classifies_verified_partial_unsupported_and_enforces_strict_grounding(
    tmp_path: Path,
) -> None:
    settings = EngineSettings(
        gemini_api_key=None,
        graph_persist_path=str(tmp_path / "verifier_graph.json"),
    )
    chunker = StructureAwareChunker()
    retriever = HybridRetriever(settings)

    docs = [
        DocumentInput(
            doc_id="svc-a",
            content="ServiceAlpha calls TokenBroker to validate incoming gRPC metadata headers.",
        ),
        DocumentInput(
            doc_id="svc-b",
            content="TokenBroker depends on AuthPostgresDB for reading active signing keys.",
        ),
        DocumentInput(
            doc_id="svc-c",
            content=(
                "AuthPostgresDB raises ERR_PG_CONN_503 when connection pool exceeds 150 active sessions."
            ),
        ),
    ]
    raw_by_chunk_id: dict[str, str] = {}
    for d in docs:
        did, _, chks = chunker.chunk_document(d)
        for c in chks:
            raw_by_chunk_id[c.chunk_id] = d.content
        retriever.add_document_chunks(did, chks)

    outcome = retriever.retrieve("ServiceAlpha TokenBroker AuthPostgresDB", top_k=5, max_hops=2)
    verifier = GroundingVerifier()

    # Craft a 3-sentence LLM draft containing:
    # 1) Direct single-chunk entailment -> VERIFIED
    # 2) Multi-hop cross-chunk inference (ServiceAlpha -> TokenBroker -> AuthPostgresDB) -> PARTIAL
    # 3) Fabricated hallucination with unattested error code & number -> UNSUPPORTED
    draft = (
        "ServiceAlpha calls TokenBroker to validate incoming gRPC metadata headers. "
        "ServiceAlpha relies on AuthPostgresDB through TokenBroker for active signing keys. "
        "QuantumTelemetryDaemon automatically restarts every 999 minutes with ERR_QUANTUM_777."
    )

    rewritten, report = verifier.verify_and_enforce(
        draft_answer=draft,
        chunks=outcome.results,
        graph_store=retriever.graph_store,
        strict_grounding=True,
    )

    assert len(report.claims) == 3
    c_verified, c_partial, c_unsupported = report.claims

    # 1. VERIFIED check + verbatim highlighted_span check
    assert c_verified.status == "VERIFIED"
    assert c_verified.confidence >= 0.75
    assert c_verified.supporting_chunk_id is not None
    assert c_verified.highlighted_span is not None
    assert (
        c_verified.highlighted_span in raw_by_chunk_id[c_verified.supporting_chunk_id]
    )

    # 2. PARTIAL check + multi-hop graph_path check (`ServiceAlpha -> CALLS -> TokenBroker -> DEPENDS_ON -> AuthPostgresDB`)
    assert c_partial.status == "PARTIAL"
    assert 0.45 <= c_partial.confidence <= 0.85
    assert c_partial.supporting_chunk_id is not None
    assert c_partial.highlighted_span is not None
    assert (
        c_partial.highlighted_span in raw_by_chunk_id[c_partial.supporting_chunk_id]
    )
    assert c_partial.graph_path is not None
    assert "ServiceAlpha" in c_partial.graph_path
    assert "TokenBroker" in c_partial.graph_path
    assert "AuthPostgresDB" in c_partial.graph_path
    assert "->" in c_partial.graph_path

    # 3. UNSUPPORTED hallucination check
    assert c_unsupported.status == "UNSUPPORTED"
    assert c_unsupported.confidence < 0.45
    assert c_unsupported.supporting_chunk_id is None
    assert c_unsupported.highlighted_span is None
    assert "ERR_QUANTUM_777" in c_unsupported.unattested_literals
    assert "999" in c_unsupported.unattested_literals

    # 4. Overall faithfulness_score (%) = (1.0 + 0.65 + 0.0) / 3 * 100 = 55.0%
    assert pytest.approx(report.faithfulness_score, abs=0.1) == 55.0
    assert report.was_rewritten is True
    assert len(report.flagged_claims) == 1
    assert "ERR_QUANTUM_777" not in rewritten
    assert "[STRICT GROUNDING:" in rewritten


def test_api_query_strict_grounding_rewrites_hallucinated_llm_claim(tmp_path: Path) -> None:
    app = create_app(
        EngineSettings(
            gemini_api_key=None,
            graph_persist_path=str(tmp_path / "strict_api_graph.json"),
        )
    )
    client = TestClient(app)

    client.post(
        "/api/ingest",
        json={
            "doc_id": "redis-doc",
            "content": (
                "# Redis Cache\n"
                "BillingCache evicts expired session keys after 600 seconds using volatile-lru."
            ),
        },
    )

    # Simulate an LLM generator returning 1 grounded claim + 1 hallucinated claim
    def fake_hallucinating_generate(query, chunks):
        return (
            "BillingCache evicts expired session keys after 600 seconds using volatile-lru. "
            "BillingCache replicates synchronously to PlutoCluster with ERR_PLUTO_500.",
            "mock-llm",
            [],
        )

    with patch.object(app.state.engine.generator, "generate", side_effect=fake_hallucinating_generate):
        resp = client.post(
            "/api/query",
            json={
                "query": "How does BillingCache evict session keys?",
                "strict_grounding": True,
            },
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["strict_grounding"] is True
    assert body["faithfulness_score"] == 50.0
    assert body["verification"]["was_rewritten"] is True
    assert body["verification"]["verified_count"] == 1
    assert body["verification"]["unsupported_count"] == 1
    assert "PlutoCluster" not in body["answer"]
    assert "BillingCache evicts expired session keys" in body["answer"]


def test_side_by_side_naive_vector_vs_omnigraph_on_enterprise_corpus(
    tmp_path: Path,
) -> None:
    app = create_app(
        EngineSettings(
            gemini_api_key=None,
            graph_persist_path=str(tmp_path / "studio_demo_graph.json"),
        )
    )
    client = TestClient(app)

    client.post(
        "/api/ingest",
        json={
            "chunk_size": 520,
            "chunk_overlap": 64,
            "documents": [
                {
                    "doc_id": "arch-auth-token-spec",
                    "content": (
                        "# AuthTokenService Key Lifecycle\n"
                        "SessionMeshProxy depends on AuthTokenService JWKS endpoints to validate token key IDs. "
                        "When keys rotate without a grace period, ERR_JWKS_KID_MISMATCH is caused by AuthTokenService retiring the previous public key. "
                        "Rotation instability is mitigated by DualKeyGraceWindow."
                    ),
                },
                {
                    "doc_id": "arch-payment-topology",
                    "content": (
                        "# Payment Settlement Dependencies\n"
                        "CheckoutPaymentService depends on SessionMeshProxy to introspect caller bearer tokens over mTLS. "
                        "If SessionMeshProxy rejects requests with ERR_JWKS_KID_MISMATCH, CheckoutPaymentService fails checkouts with ERR_PAYMENT_GATEWAY_503."
                    ),
                },
                {
                    "doc_id": "ops-warehouse-rotation",
                    "content": (
                        "# Offline Warehouse Key Rotation\n"
                        "BatchParquetExporter rotates S3 envelope encryption keys without a grace period every Sunday."
                    ),
                },
            ],
        },
    )

    question = "Which downstream payment service breaks if AuthTokenService rotates keys without a grace period?"

    naive_resp = client.post(
        "/api/query",
        json={"query": question, "mode": "naive_vector", "top_k": 2},
    )
    omni_resp = client.post(
        "/api/query",
        json={"query": question, "mode": "omnigraph", "top_k": 5, "max_hops": 2},
    )
    graph_resp = client.get("/api/graph")

    assert naive_resp.status_code == 200
    assert omni_resp.status_code == 200
    assert graph_resp.status_code == 200

    naive_docs = {r["doc_id"] for r in naive_resp.json()["results"]}
    omni_docs = {r["doc_id"] for r in omni_resp.json()["results"]}

    # Naive Vector RAG gets trapped by 1-hop + S3 key-rotation distractor and misses 2-hop payment topology!
    assert "arch-payment-topology" not in naive_docs
    # OmniGraphRAG traverses AuthTokenService -> SessionMeshProxy -> CheckoutPaymentService!
    assert "arch-payment-topology" in omni_docs
    assert omni_resp.json()["faithfulness_score"] >= 95.0

    relations = {e["relation"] for e in graph_resp.json()["edges"]}
    assert {"DEPENDS_ON", "CAUSED_BY", "MITIGATED_BY"}.issubset(relations)


