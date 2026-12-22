"""First-Class Sentry AI Agent Tracing with Dual-Sink Local Trace Ring Buffer.

Implements Sentry's AI Agent Monitoring semantic conventions:
  - Root Agent Span: `op="gen_ai.invoke_agent"`, `name="omnigraph.rag_agent"`
    (`gen_ai.agent.name="OmniGraphVerifierAgent"`)
  - Tool Execution Spans: `op="gen_ai.execute_tool"` for all 5 RAG stages:
      1. `dense_vector_retriever`
      2. `bm25_lexical_retriever`
      3. `knowledge_graph_2hop_expander`
      4. `reciprocal_rank_fusion_superlinked`
      5. `mathematical_claim_verifier`
  - Model Execution Spans:
      - `op="gen_ai.embeddings"` (`gen_ai.request.model`, `gen_ai.usage.*`)
      - `op="gen_ai.chat"` (`gen_ai.request.model`, `gen_ai.usage.*`)

Dual-Sink Architecture
----------------------
Every span is emitted simultaneously to:
1. **Sentry SDK (`sentry_sdk`)**: Uses real `sentry_sdk.start_transaction` /
   `sentry_sdk.start_span` with `FastApiIntegration` when `SENTRY_DSN` (or a custom
   test transport) is configured.
2. **In-Memory + JSON-Exportable Ring Buffer (`DualSinkTraceRingBuffer`)**: Stores the
   full hierarchical span waterfall, token counts, bottleneck flags, and `gen_ai.*`
   attributes so `GET /api/traces/recent` and the Next.js Studio "Sentry AI Agent Trace
   Waterfall" tab render live traces without requiring Sentry organization credentials.
"""

from __future__ import annotations

import json
import logging
import math
import os
import time
import uuid
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

logger = logging.getLogger("omnigraph.sentry_tracing")

try:
    import sentry_sdk
    from sentry_sdk.integrations.fastapi import FastApiIntegration
    from sentry_sdk.integrations.starlette import StarletteIntegration

    _HAS_SENTRY_SDK = True
except Exception:  # pragma: no cover
    sentry_sdk = None  # type: ignore[assignment]
    FastApiIntegration = None  # type: ignore[assignment]
    StarletteIntegration = None  # type: ignore[assignment]
    _HAS_SENTRY_SDK = False


def estimate_tokens(text: str | list[str]) -> int:
    """Fast deterministic BPE-approximate token estimator (~3.8 chars/token + punctuation)."""
    if isinstance(text, list):
        return sum(estimate_tokens(t) for t in text)
    if not text:
        return 0
    # Combine whitespace word count * 1.32 and char count / 4.0 for accurate technical token estimation
    words = len(text.split())
    by_chars = math.ceil(len(text) / 4.0)
    by_words = math.ceil(words * 1.32)
    return max(1, (by_chars + by_words) // 2)


def classify_query_complexity(query: str) -> str:
    """Classify incoming query for `omnigraph.query_complexity` root span tagging."""
    q_low = query.lower()
    has_err = "err_" in q_low or "0x" in q_low or "503" in q_low or "409" in q_low or "422" in q_low
    has_multihop_cue = any(
        cue in q_low
        for cue in (
            "downstream",
            "upstream",
            "indirectly",
            "breaks if",
            "cascade",
            "trace",
            "root",
            "which service",
            "stemming from",
        )
    )
    if has_err and has_multihop_cue:
        return "multi_hop_error_cascade"
    if has_multihop_cue:
        return "multi_hop_dependency"
    if has_err:
        return "error_code_diagnostic"
    return "single_hop_lookup"


@dataclass(slots=True)
class TraceSpanRecord:
    """Serializable representation of a single Sentry `gen_ai.*` span."""

    span_id: str
    parent_span_id: str | None
    trace_id: str
    op: str
    name: str
    status: str = "ok"
    start_timestamp: str = ""
    start_offset_ms: float = 0.0
    duration_ms: float = 0.0
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class AgentTraceRecord:
    """Complete hierarchical Sentry AI Agent trace waterfall for one invocation."""

    trace_id: str
    root_span_id: str
    transaction_name: str
    op: str
    agent_name: str
    timestamp: str
    query: str
    mode: str
    optimization_profile: str
    status: str
    duration_ms: float
    faithfulness_score: float
    strict_grounding: bool
    hallucination_caught: bool
    input_tokens: int
    output_tokens: int
    total_tokens: int
    sentry_sdk_emitted: bool
    attributes: dict[str, Any] = field(default_factory=dict)
    spans: list[TraceSpanRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["spans"] = [s.to_dict() for s in self.spans]
        return data


class DualSinkTraceRingBuffer:
    """Thread-safe ring buffer persisting recent Sentry AI Agent traces in memory (& optional JSON)."""

    def __init__(self, maxlen: int = 80, persist_path: str | None = None) -> None:
        self._traces: deque[AgentTraceRecord] = deque(maxlen=maxlen)
        self.persist_path = persist_path

    def append(self, trace: AgentTraceRecord) -> None:
        self._traces.appendleft(trace)
        if self.persist_path:
            try:
                target = Path(self.persist_path)
                target.parent.mkdir(parents=True, exist_ok=True)
                payload = [t.to_dict() for t in list(self._traces)[:25]]
                target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            except Exception as exc:  # pragma: no cover
                logger.debug("Trace ring buffer disk flush skipped: %s", exc)

    def recent(self, limit: int = 20) -> list[dict[str, Any]]:
        sliced = list(self._traces)[: max(1, min(100, limit))]
        return [t.to_dict() for t in sliced]

    def clear(self) -> None:
        self._traces.clear()

    def summary_stats(self) -> dict[str, Any]:
        items = list(self._traces)
        if not items:
            return {
                "captured_traces": 0,
                "avg_duration_ms": 0.0,
                "avg_total_tokens": 0,
                "hallucinations_caught": 0,
            }
        return {
            "captured_traces": len(items),
            "avg_duration_ms": round(
                sum(t.duration_ms for t in items) / len(items), 2
            ),
            "avg_total_tokens": round(
                sum(t.total_tokens for t in items) / len(items)
            ),
            "hallucinations_caught": sum(1 for t in items if t.hallucination_caught),
        }


_GLOBAL_TRACE_BUFFER = DualSinkTraceRingBuffer(maxlen=80)
_SENTRY_ACTIVE = False


def get_trace_buffer() -> DualSinkTraceRingBuffer:
    return _GLOBAL_TRACE_BUFFER


def init_sentry_tracing(
    dsn: str | None = None,
    environment: str = "production",
    release: str = "omnigraph-rag@1.3.0",
    custom_transport: Callable[[Any], None] | None = None,
) -> bool:
    """Initialize `sentry_sdk` with FastAPI integration and 100% AI Agent trace sampling.

    Returns `True` if `sentry-sdk` is initialized with an active DSN or custom transport.
    """
    global _SENTRY_ACTIVE
    resolved_dsn = dsn if dsn is not None else os.getenv("SENTRY_DSN")

    if not _HAS_SENTRY_SDK:
        _SENTRY_ACTIVE = False
        return False

    if not resolved_dsn and custom_transport is None:
        # Cleanly close any active Sentry client so offline tests never flush to dummy hosts
        try:
            sentry_sdk.init(dsn=None)
        except Exception:  # pragma: no cover
            pass
        _SENTRY_ACTIVE = False
        return False

    effective_dsn = resolved_dsn or "https://omnigraphpublic@o0.ingest.sentry.io/1"
    integrations = []
    if StarletteIntegration is not None:
        integrations.append(StarletteIntegration())
    if FastApiIntegration is not None:
        integrations.append(FastApiIntegration())

    init_kwargs: dict[str, Any] = {
        "dsn": effective_dsn,
        "environment": environment,
        "release": release,
        "traces_sample_rate": 1.0,
        "integrations": integrations,
    }
    if custom_transport is not None:
        from sentry_sdk.transport import Transport

        class _EnvelopeCaptureTransport(Transport):
            def capture_envelope(self, envelope: Any) -> None:
                custom_transport(envelope)

        init_kwargs["transport"] = _EnvelopeCaptureTransport()

    sentry_sdk.init(**init_kwargs)
    _SENTRY_ACTIVE = True
    logger.info(
        "Initialized Sentry AI Agent Tracing (env=%s, custom_transport=%s)",
        environment,
        custom_transport is not None,
    )
    return True


def _start_sentry_span(op: str, name: str, is_root: bool = False) -> Any:
    """Start a real Sentry span across both `sentry-sdk` v2 (`op=`) and v3 OTel (`name=` + `sentry.op`)."""
    if is_root and hasattr(sentry_sdk, "start_transaction"):
        return sentry_sdk.start_transaction(op=op, name=name)
    try:
        return sentry_sdk.start_span(op=op, name=name)
    except TypeError:
        cm = sentry_sdk.start_span(name=name)
        return cm


def _set_sentry_attr(span_obj: Any, key: str, value: Any) -> None:
    """Attach attribute onto a Sentry Span across both v2 (`set_data`) and v3 (`set_attribute`)."""
    if span_obj is None:
        return
    # Ensure OTel-compatible primitive/sequence attribute values for sentry-sdk v3
    safe_val = value
    if isinstance(value, dict):
        safe_val = json.dumps(value)
    elif value is None:
        return
    if hasattr(span_obj, "set_attribute"):
        span_obj.set_attribute(key, safe_val)
    elif hasattr(span_obj, "set_data"):
        span_obj.set_data(key, safe_val)


class SpanHandle:
    """Mutable handle allowing pipeline stages to attach `gen_ai.*` attributes & token counts."""

    def __init__(
        self,
        record: TraceSpanRecord,
        sentry_span: Any = None,
        root_tracer: OmniGraphAgentTracer | None = None,
    ) -> None:
        self.record = record
        self._sentry_span = sentry_span
        self._root = root_tracer

    def set_attribute(self, key: str, value: Any) -> None:
        self.record.attributes[key] = value
        if self._sentry_span is not None:
            try:
                _set_sentry_attr(self._sentry_span, key, value)
            except Exception:  # pragma: no cover
                pass

    def set_attributes(self, mapping: dict[str, Any]) -> None:
        for k, v in mapping.items():
            self.set_attribute(k, v)

    def record_token_usage(
        self, input_tokens: int = 0, output_tokens: int = 0
    ) -> None:
        total = input_tokens + output_tokens
        self.set_attribute("gen_ai.usage.input_tokens", input_tokens)
        self.set_attribute("gen_ai.usage.output_tokens", output_tokens)
        self.set_attribute("gen_ai.usage.total_tokens", total)
        if self._root is not None:
            self._root.add_tokens(input_tokens=input_tokens, output_tokens=output_tokens)

    def set_status(self, status: str) -> None:
        self.record.status = status
        if self._sentry_span is not None:
            try:
                self._sentry_span.set_status(status)
            except Exception:  # pragma: no cover
                pass


class OmniGraphAgentTracer:
    """Per-request context manager creating a Sentry `gen_ai.invoke_agent` waterfall."""

    def __init__(
        self,
        query: str,
        mode: str = "omnigraph",
        strict_grounding: bool = True,
        optimization_profile: str = "optimized_parallel_hub_pruned",
        system_name: str = "gemini",
        buffer: DualSinkTraceRingBuffer | None = None,
    ) -> None:
        self.query = query
        self.mode = mode
        self.strict_grounding = strict_grounding
        self.optimization_profile = optimization_profile
        self.system_name = system_name
        self.buffer = buffer if buffer is not None else _GLOBAL_TRACE_BUFFER

        self.trace_id = uuid.uuid4().hex
        self.root_span_id = uuid.uuid4().hex[:16]
        self.started_iso = datetime.now(timezone.utc).isoformat()
        self._t0 = 0.0

        self.input_tokens = 0
        self.output_tokens = 0
        self.faithfulness_score = 100.0
        self.hallucination_caught = False
        self.status = "ok"

        self.root_attributes: dict[str, Any] = {
            "gen_ai.system": system_name,
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": "OmniGraphVerifierAgent",
            "gen_ai.agent.description": (
                "Verifiable 3-Way Hybrid Retrieval (Dense + BM25 + 2-Hop Graph) & Claim Grounding Agent"
            ),
            "omnigraph.query": query,
            "omnigraph.query_complexity": classify_query_complexity(query),
            "omnigraph.mode": mode,
            "omnigraph.strict_grounding": strict_grounding,
            "omnigraph.optimization_profile": optimization_profile,
        }

        self.spans: list[TraceSpanRecord] = []
        self._sentry_cm: Any = None
        self._sentry_tx: Any = None
        self._active_span_stack: list[str] = [self.root_span_id]

    def add_tokens(self, input_tokens: int = 0, output_tokens: int = 0) -> None:
        self.input_tokens += max(0, int(input_tokens))
        self.output_tokens += max(0, int(output_tokens))

    def set_root_attribute(self, key: str, value: Any) -> None:
        self.root_attributes[key] = value
        if self._sentry_tx is not None:
            try:
                _set_sentry_attr(self._sentry_tx, key, value)
            except Exception:  # pragma: no cover
                pass

    def finalize_verdict(
        self,
        faithfulness_score: float,
        hallucination_caught: bool = False,
        verified_claims: int = 0,
        unsupported_claims: int = 0,
    ) -> None:
        self.faithfulness_score = round(float(faithfulness_score), 2)
        self.hallucination_caught = bool(hallucination_caught)
        self.set_root_attribute("omnigraph.faithfulness_score", self.faithfulness_score)
        self.set_root_attribute("omnigraph.hallucination_caught", self.hallucination_caught)
        self.set_root_attribute("omnigraph.verified_claims", verified_claims)
        self.set_root_attribute("omnigraph.unsupported_claims", unsupported_claims)
        if self._sentry_tx is not None:
            try:
                _set_sentry_attr(
                    self._sentry_tx,
                    "faithfulness_tier",
                    "high" if self.faithfulness_score >= 90 else "degraded",
                )
                _set_sentry_attr(
                    self._sentry_tx,
                    "hallucination_caught",
                    str(self.hallucination_caught).lower(),
                )
            except Exception:  # pragma: no cover
                pass

    def __enter__(self) -> OmniGraphAgentTracer:
        self._t0 = time.perf_counter()
        if _HAS_SENTRY_SDK and _SENTRY_ACTIVE:
            try:
                self._sentry_cm = _start_sentry_span(
                    op="gen_ai.invoke_agent",
                    name="omnigraph.rag_agent",
                    is_root=True,
                )
                self._sentry_tx = self._sentry_cm.__enter__()
                _set_sentry_attr(self._sentry_tx, "sentry.op", "gen_ai.invoke_agent")
                trace_ctx = getattr(self._sentry_tx, "trace_id", None)
                if trace_ctx:
                    self.trace_id = str(trace_ctx)
                for k, v in self.root_attributes.items():
                    _set_sentry_attr(self._sentry_tx, k, v)
            except Exception as exc:  # pragma: no cover
                logger.debug("Sentry root span start skipped: %s", exc)
                self._sentry_cm = None
                self._sentry_tx = None
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        duration_ms = round((time.perf_counter() - self._t0) * 1000.0, 3)
        if exc_type is not None:
            self.status = "internal_error"

        total_tokens = self.input_tokens + self.output_tokens
        self.set_root_attribute("gen_ai.usage.input_tokens", self.input_tokens)
        self.set_root_attribute("gen_ai.usage.output_tokens", self.output_tokens)
        self.set_root_attribute("gen_ai.usage.total_tokens", total_tokens)

        emitted_to_sentry = False
        if self._sentry_cm is not None:
            try:
                self._sentry_cm.__exit__(exc_type, exc_val, exc_tb)
                emitted_to_sentry = True
            except Exception:  # pragma: no cover
                pass

        root_span_record = TraceSpanRecord(
            span_id=self.root_span_id,
            parent_span_id=None,
            trace_id=self.trace_id,
            op="gen_ai.invoke_agent",
            name="omnigraph.rag_agent",
            status=self.status,
            start_timestamp=self.started_iso,
            start_offset_ms=0.0,
            duration_ms=duration_ms,
            attributes=dict(self.root_attributes),
        )

        trace_record = AgentTraceRecord(
            trace_id=self.trace_id,
            root_span_id=self.root_span_id,
            transaction_name="omnigraph.rag_agent",
            op="gen_ai.invoke_agent",
            agent_name="OmniGraphVerifierAgent",
            timestamp=self.started_iso,
            query=self.query,
            mode=self.mode,
            optimization_profile=self.optimization_profile,
            status=self.status,
            duration_ms=duration_ms,
            faithfulness_score=self.faithfulness_score,
            strict_grounding=self.strict_grounding,
            hallucination_caught=self.hallucination_caught,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            total_tokens=total_tokens,
            sentry_sdk_emitted=emitted_to_sentry,
            attributes=dict(self.root_attributes),
            spans=[root_span_record, *self.spans],
        )
        self.buffer.append(trace_record)

    def record_parallel_tool_span(
        self,
        tool_name: str,
        start_perf: float,
        end_perf: float,
        started_iso: str,
        attributes: dict[str, Any],
    ) -> TraceSpanRecord:
        """Record a concurrently executed `gen_ai.execute_tool` span directly under `root_span_id`."""
        span_id = uuid.uuid4().hex[:16]
        offset_ms = round(max(0.0, (start_perf - self._t0) * 1000.0), 3)
        duration_ms = round(max(0.001, (end_perf - start_perf) * 1000.0), 3)

        merged_attrs: dict[str, Any] = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tool_name,
            "gen_ai.tool.type": "function",
            **attributes,
            "latency_ms": duration_ms,
        }

        if _HAS_SENTRY_SDK and _SENTRY_ACTIVE:
            try:
                with _start_sentry_span(op="gen_ai.execute_tool", name=tool_name) as s_span:
                    _set_sentry_attr(s_span, "sentry.op", "gen_ai.execute_tool")
                    for k, v in merged_attrs.items():
                        _set_sentry_attr(s_span, k, v)
            except Exception:  # pragma: no cover
                pass

        rec = TraceSpanRecord(
            span_id=span_id,
            parent_span_id=self.root_span_id,
            trace_id=self.trace_id,
            op="gen_ai.execute_tool",
            name=tool_name,
            status="ok",
            start_timestamp=started_iso,
            start_offset_ms=offset_ms,
            duration_ms=duration_ms,
            attributes=merged_attrs,
        )
        self.spans.append(rec)
        return rec

    @contextmanager
    def tool_span(
        self,
        tool_name: str,
        description: str | None = None,
        initial_attributes: dict[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        """Record a `gen_ai.execute_tool` child span."""
        attrs = {
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tool_name,
            "gen_ai.tool.type": "function",
        }
        if description:
            attrs["gen_ai.tool.description"] = description
        if initial_attributes:
            attrs.update(initial_attributes)

        with self._child_span(
            op="gen_ai.execute_tool",
            name=tool_name,
            initial_attributes=attrs,
        ) as handle:
            yield handle

    @contextmanager
    def model_span(
        self,
        op: str,
        model_name: str,
        initial_attributes: dict[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        """Record a `gen_ai.chat` or `gen_ai.embeddings` model call child span."""
        operation_short = "embeddings" if "embeddings" in op else "chat"
        span_name = f"{operation_short} {model_name}"
        attrs = {
            "gen_ai.system": self.system_name,
            "gen_ai.operation.name": operation_short,
            "gen_ai.request.model": model_name,
        }
        if initial_attributes:
            attrs.update(initial_attributes)

        with self._child_span(
            op=op,
            name=span_name,
            initial_attributes=attrs,
        ) as handle:
            yield handle

    @contextmanager
    def _child_span(
        self,
        op: str,
        name: str,
        initial_attributes: dict[str, Any] | None = None,
    ) -> Iterator[SpanHandle]:
        span_id = uuid.uuid4().hex[:16]
        parent_id = self._active_span_stack[-1] if self._active_span_stack else self.root_span_id
        start_perf = time.perf_counter()
        offset_ms = round(max(0.0, (start_perf - self._t0) * 1000.0), 3)
        started_iso = datetime.now(timezone.utc).isoformat()

        rec = TraceSpanRecord(
            span_id=span_id,
            parent_span_id=parent_id,
            trace_id=self.trace_id,
            op=op,
            name=name,
            status="ok",
            start_timestamp=started_iso,
            start_offset_ms=offset_ms,
            duration_ms=0.0,
            attributes=dict(initial_attributes or {}),
        )
        self.spans.append(rec)

        sentry_cm = None
        sentry_span_obj = None
        if _HAS_SENTRY_SDK and _SENTRY_ACTIVE:
            try:
                sentry_cm = _start_sentry_span(op=op, name=name)
                sentry_span_obj = sentry_cm.__enter__()
                _set_sentry_attr(sentry_span_obj, "sentry.op", op)
                for k, v in rec.attributes.items():
                    _set_sentry_attr(sentry_span_obj, k, v)
            except Exception:  # pragma: no cover
                sentry_cm = None
                sentry_span_obj = None

        handle = SpanHandle(rec, sentry_span=sentry_span_obj, root_tracer=self)
        self._active_span_stack.append(span_id)
        exc_info: tuple[Any, Any, Any] = (None, None, None)
        try:
            yield handle
        except Exception as exc:
            rec.status = "internal_error"
            rec.attributes["error.message"] = str(exc)
            exc_info = (type(exc), exc, exc.__traceback__)
            raise
        finally:
            self._active_span_stack.pop()
            rec.duration_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
            rec.attributes["latency_ms"] = rec.duration_ms
            if sentry_span_obj is not None:
                try:
                    _set_sentry_attr(sentry_span_obj, "latency_ms", rec.duration_ms)
                except Exception:  # pragma: no cover
                    pass
            if sentry_cm is not None:
                try:
                    sentry_cm.__exit__(*exc_info)
                except Exception:  # pragma: no cover
                    pass
