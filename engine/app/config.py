"""Runtime configuration for the OmniGraphRAG FastAPI backend."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

_DEFAULT_GRAPH_PATH = str(
    Path(__file__).resolve().parent.parent / "data" / "knowledge_graph.json"
)


def _parse_bool(val: str | None, default: bool = False) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(slots=True)
class EngineSettings:
    """Centralized configuration loaded from environment variables."""

    app_name: str = "OmniGraphRAG Engine"
    app_version: str = "1.3.0"

    # Sentry AI Agent Observability configuration
    sentry_dsn: str | None = field(
        default_factory=lambda: os.getenv("SENTRY_DSN") or None
    )
    sentry_environment: str = field(
        default_factory=lambda: os.getenv("SENTRY_ENVIRONMENT", "production")
    )
    sentry_traces_sample_rate: float = field(
        default_factory=lambda: float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "1.0"))
    )

    # Gemini configuration (optional: triggers local TF-IDF/SVD + deterministic fallback when unset)
    gemini_api_key: str | None = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY") or None
    )
    gemini_embedding_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004")
    )
    gemini_generation_model: str = field(
        default_factory=lambda: os.getenv("GEMINI_GENERATION_MODEL", "gemini-2.5-flash")
    )

    # Neo4j & Persistent Graph Store configuration
    neo4j_uri: str | None = field(
        default_factory=lambda: os.getenv("NEO4J_URI") or None
    )
    neo4j_user: str = field(
        default_factory=lambda: os.getenv("NEO4J_USER")
        or os.getenv("NEO4J_USERNAME")
        or "neo4j"
    )
    neo4j_password: str = field(
        default_factory=lambda: os.getenv("NEO4J_PASSWORD", "")
    )
    neo4j_database: str = field(
        default_factory=lambda: os.getenv("NEO4J_DATABASE", "neo4j")
    )
    graph_persist_path: str = field(
        default_factory=lambda: os.getenv("GRAPH_PERSIST_PATH", _DEFAULT_GRAPH_PATH)
    )

    # Pluggable Sponsor Track: Multi-Attribute Vector Scoring (Superlinked-style)
    enable_multi_attribute_scoring: bool = field(
        default_factory=lambda: _parse_bool(
            os.getenv("ENABLE_MULTI_ATTRIBUTE_SCORING"), default=False
        )
    )
    semantic_weight: float = field(
        default_factory=lambda: float(os.getenv("MULTI_ATTR_SEMANTIC_WEIGHT", "0.60"))
    )
    recency_weight: float = field(
        default_factory=lambda: float(os.getenv("MULTI_ATTR_RECENCY_WEIGHT", "0.20"))
    )
    authority_weight: float = field(
        default_factory=lambda: float(os.getenv("MULTI_ATTR_AUTHORITY_WEIGHT", "0.20"))
    )
    recency_half_life_days: float = field(
        default_factory=lambda: float(os.getenv("RECENCY_HALF_LIFE_DAYS", "30.0"))
    )

    # Mathematical Answer Verification & Strict Grounding
    strict_grounding: bool = field(
        default_factory=lambda: _parse_bool(
            os.getenv("STRICT_GROUNDING"), default=False
        )
    )

    # Chunking defaults
    default_chunk_size: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_CHUNK_SIZE", "800"))
    )
    default_chunk_overlap: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_CHUNK_OVERLAP", "120"))
    )

    # Retrieval & RRF defaults
    rrf_k: int = field(default_factory=lambda: int(os.getenv("RRF_K", "60")))
    svd_components: int = field(
        default_factory=lambda: int(os.getenv("SVD_COMPONENTS", "128"))
    )
    default_top_k: int = field(
        default_factory=lambda: int(os.getenv("DEFAULT_TOP_K", "8"))
    )
    candidate_pool_multiplier: int = field(
        default_factory=lambda: int(os.getenv("CANDIDATE_POOL_MULTIPLIER", "4"))
    )
    max_graph_hops: int = field(
        default_factory=lambda: int(os.getenv("MAX_GRAPH_HOPS", "2"))
    )

    @property
    def has_gemini_key(self) -> bool:
        return bool(self.gemini_api_key and self.gemini_api_key.strip())

    @property
    def has_neo4j_uri(self) -> bool:
        return bool(self.neo4j_uri and self.neo4j_uri.strip())

    @property
    def has_sentry_dsn(self) -> bool:
        return bool(self.sentry_dsn and self.sentry_dsn.strip())


def get_settings() -> EngineSettings:
    """Create a fresh settings snapshot reading current environment variables."""
    return EngineSettings()
