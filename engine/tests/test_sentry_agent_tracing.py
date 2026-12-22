"""Tests for Sentry AI Agent Monitoring (`engine/app/observability/sentry_tracing.py`).

Verifies:
1. Hierarchical `gen_ai.invoke_agent` -> `gen_ai.execute_tool` / `gen_ai.embeddings` / `gen_ai.chat` waterfall.
2. Real `sentry-sdk` envelope transport emission with `gen_ai.*` semantic conventions.
3. Input/output/total token accounting across embedding and chat spans.
4. `mathematical_claim_verifier` hallucination tagging (`unattested_error_codes_blocked`, `hallucination_rewrite_triggered`).
5. `GET /api/traces/recent` and `POST /api/traces/simulate-bottleneck` Dual-Sink API endpoints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import sentry_sdk
from fastapi.testclient import TestClient

from app.config import EngineSettings
from app.main import create_app
from app.observability.sentry_tracing import init_sentry_tracing


def _seed_sample_docs(client: TestClient) -> None:
    resp = client.post(
        "/api/ingest",
        json={
            "chunk_size": 520,
            "chunk_overlap": 64,
            "documents": [
                {
                    "doc_id": "auth-spec",
                    "title": "AuthTokenService Spec",
                    "timestamp": "2026-12-20T10:00:00Z",
                    "metadata": {"source_type": "official_spec", "authority": 0.98},
                    "content": (
                        "# AuthTokenService Key Lifecycle\n"
                        "SessionMeshProxy depends on AuthTokenService JWKS endpoints to validate bearer tokens. "
                        "When keys rotate without a grace period, ERR_JWKS_KID_MISMATCH is caused by AuthTokenService "
                        "retiring the previous public key. Rotation instability is mitigated by DualKeyGraceWindow."
                    ),
                },
                {
                    "doc_id": "payment-topology",
                    "title": "Payment Topology",
                    "timestamp": "2026-12-21T12:00:00Z",
                    "metadata": {"source_type": "architecture_spec", "authority": 0.96},
                    "content": (
                        "# Payment Capture Dependencies\n"
                        "CheckoutPaymentService depends on SessionMeshProxy for mTLS token introspection. "
                        "If SessionMeshProxy fails with ERR_JWKS_KID_MISMATCH, CheckoutPaymentService raises ERR_PAYMENT_GATEWAY_503."
                    ),
                },
            ],
        },
    )
    assert resp.status_code == 200


def test_sentry_agent_span_hierarchy_tokens_and_real_sdk_transport(tmp_path: Path) -> None:
    captured_envelopes: list[Any] = []

    app = create_app(
        EngineSettings(
            gemini_api_key=None,
            enable_multi_attribute_scoring=True,
            strict_grounding=True,
            graph_persist_path=str(tmp_path / "sentry_test_graph.json"),
        )
    )
    app.state.engine.trace_buffer.clear()

    # Activate real sentry_sdk with an in-memory transport sink
    activated = init_sentry_tracing(
        dsn="https://public@o0.ingest.sentry.io/1",
        environment="pytest",
        release="omnigraph-rag@1.3.0-test",
        custom_transport=captured_envelopes.append,
    )
    assert activated is True

    client = TestClient(app)
    _seed_sample_docs(client)

    q_resp = client.post(
        "/api/query",
        json={
            "query": "Which downstream payment service breaks if AuthTokenService rotates keys without a grace period?",
            "mode": "omnigraph",
            "top_k": 5,
            "max_hops": 2,
            "strict_grounding": True,
            "enable_multi_attribute_scoring": True,
        },
    )
    assert q_resp.status_code == 200
    q_body = q_resp.json()
    assert q_body["trace_id"]

    sentry_sdk.flush()
    assert len(captured_envelopes) >= 1

    # Verify Dual-Sink Ring Buffer via GET /api/traces/recent
    tr_resp = client.get("/api/traces/recent")
    assert tr_resp.status_code == 200
    traces = tr_resp.json()["traces"]
    assert len(traces) >= 1

    latest = traces[0]
    assert latest["trace_id"] == q_body["trace_id"]
    assert latest["op"] == "gen_ai.invoke_agent"
    assert latest["transaction_name"] == "omnigraph.rag_agent"
    assert latest["agent_name"] == "OmniGraphVerifierAgent"
    assert latest["sentry_sdk_emitted"] is True
    assert latest["faithfulness_score"] >= 95.0
    assert latest["input_tokens"] > 0
    assert latest["output_tokens"] > 0
    assert latest["total_tokens"] == latest["input_tokens"] + latest["output_tokens"]

    spans_by_name = {s["name"]: s for s in latest["spans"]}
    root_span = spans_by_name["omnigraph.rag_agent"]
    assert root_span["op"] == "gen_ai.invoke_agent"
    assert root_span["parent_span_id"] is None
    assert root_span["attributes"]["gen_ai.agent.name"] == "OmniGraphVerifierAgent"

    # Verify all 5 required gen_ai.execute_tool child spans
    expected_tools = [
        "dense_vector_retriever",
        "bm25_lexical_retriever",
        "knowledge_graph_2hop_expander",
        "reciprocal_rank_fusion_superlinked",
        "mathematical_claim_verifier",
    ]
    for tool_name in expected_tools:
        assert tool_name in spans_by_name, f"Missing tool span {tool_name}"
        sp = spans_by_name[tool_name]
        assert sp["op"] == "gen_ai.execute_tool"
        assert sp["parent_span_id"] == latest["root_span_id"]
        assert sp["attributes"]["gen_ai.tool.name"] == tool_name
        assert "latency_ms" in sp["attributes"]

    # Verify model spans (gen_ai.embeddings and gen_ai.chat) & token sum
    emb_spans = [s for s in latest["spans"] if s["op"] == "gen_ai.embeddings"]
    chat_spans = [s for s in latest["spans"] if s["op"] == "gen_ai.chat"]
    assert len(emb_spans) == 1
    assert len(chat_spans) == 1
    assert emb_spans[0]["attributes"]["gen_ai.usage.input_tokens"] > 0
    assert chat_spans[0]["attributes"]["gen_ai.usage.input_tokens"] > 0
    assert chat_spans[0]["attributes"]["gen_ai.usage.output_tokens"] > 0
    assert (
        emb_spans[0]["attributes"]["gen_ai.usage.total_tokens"]
        + chat_spans[0]["attributes"]["gen_ai.usage.total_tokens"]
        == latest["total_tokens"]
    )


def test_sentry_trace_records_hallucination_tags_and_bottleneck_simulation(
    tmp_path: Path,
) -> None:
    # Reset sentry_sdk to offline ring-buffer-only mode
    init_sentry_tracing(dsn=None)

    app = create_app(
        EngineSettings(
            gemini_api_key=None,
            strict_grounding=True,
            graph_persist_path=str(tmp_path / "sentry_hallucination_graph.json"),
        )
    )
    app.state.engine.trace_buffer.clear()
    client = TestClient(app)
    _seed_sample_docs(client)

    # 1. Trigger adversarial unattested error code trap
    trap_resp = client.post(
        "/api/query",
        json={
            "query": "How does AuthTokenService handle ERR_QUANTUM_901 on MarsVaultCluster?",
            "strict_grounding": True,
        },
    )
    assert trap_resp.status_code == 200
    trap_trace = client.get("/api/traces/recent").json()["traces"][0]
    assert trap_trace["hallucination_caught"] is True

    ver_span = next(
        s for s in trap_trace["spans"] if s["name"] == "mathematical_claim_verifier"
    )
    assert "ERR_QUANTUM_901" in ver_span["attributes"]["unattested_error_codes_blocked"]
    assert ver_span["attributes"]["hallucination_rewrite_triggered"] is True

    # 2. Trigger POST /api/traces/simulate-bottleneck
    sim_resp = client.post("/api/traces/simulate-bottleneck")
    assert sim_resp.status_code == 200
    sim_data = sim_resp.json()
    assert sim_data["legacy_trace_id"]
    assert sim_data["optimized_trace_id"]
    assert sim_data["hallucination_trap_trace_id"]
    assert len(sim_data["recent_traces"]) >= 3
