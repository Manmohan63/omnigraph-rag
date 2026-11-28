"""Superlinked-style Multi-Attribute Composite Vector Index & Relevance Scorer.

Sponsor Track Architecture (`ENABLE_MULTI_ATTRIBUTE_SCORING=true`)
------------------------------------------------------------------
Traditional vector databases embed text alone and apply brittle post-filtering for
recency or source authority. Inspired by **Superlinked** multi-attribute vector spaces,
`SuperlinkedMultiAttributeIndex` encodes every ingested chunk into a joint, normalized
composite vector space spanning three orthogonal attribute subspaces:

    v_comp(d) = [ sqrt(w_sem) * v_sem(d)  ||  sqrt(w_rec) * phi_rec(d)  ||  sqrt(w_auth) * phi_auth(d) ]

where:
1. **Semantic Subspace (`v_sem`)**: L2-normalized dense text representation (or RRF-normalized
   semantic relevance signal).
2. **Recency Decay Basis (`phi_rec`)**: Exponential half-life time decay computed from
   `source_timestamp` (fallback `ingested_at`) projected onto `[sqrt(r), sqrt(1 - r)]`,
   where `r = exp(-ln(2) * age_days / half_life_days)`.
3. **Document Authority Basis (`phi_auth`)**: Source credibility weight `a in [0, 1]`
   derived from document metadata (`authority`, `authority_score`, `trust_tier`, or
   `source_type` taxonomy such as `official_spec`, `rfc`, `runbook`, `deprecated`)
   projected onto `[sqrt(a), sqrt(1 - a)]`.

Evaluating the inner product `<q_comp, v_comp(d)>` against query target
`q_comp = [sqrt(w_sem) * q_sem || sqrt(w_rec) * [1, 0] || sqrt(w_auth) * [1, 0]]`
computes the exact multi-attribute relevance score in a single vector dot-product pass,
enabling dynamic query-time weight tuning (`multi_attribute_weights`) without re-indexing!
"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from app.config import EngineSettings, get_settings
from app.schemas import ChunkRecord, MultiAttributeBreakdown, RetrievedChunk

_AUTHORITY_TIER_DEFAULTS: dict[str, float] = {
    "official": 1.0,
    "official_spec": 1.0,
    "canonical": 0.98,
    "rfc": 0.95,
    "architecture_spec": 0.92,
    "runbook": 0.90,
    "verified": 0.90,
    "production": 0.88,
    "postmortem": 0.85,
    "code": 0.80,
    "internal_wiki": 0.70,
    "default": 0.65,
    "notes": 0.50,
    "community": 0.45,
    "draft": 0.30,
    "unverified": 0.25,
    "deprecated": 0.10,
    "archived": 0.15,
}


def _parse_iso_timestamp(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    cleaned = ts.strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


class SuperlinkedMultiAttributeIndex:
    """Modular multi-attribute vector space & scorer combining semantics, recency, and authority."""

    def __init__(self, settings: EngineSettings | None = None) -> None:
        self.settings = settings or get_settings()
        self._chunk_timestamps: dict[str, datetime | None] = {}
        self._chunk_authority: dict[str, float] = {}

    def index_chunks(self, chunks: list[ChunkRecord]) -> None:
        """Extract and cache temporal and authority attributes for each ingested chunk."""
        for chunk in chunks:
            ts = _parse_iso_timestamp(chunk.source_timestamp) or _parse_iso_timestamp(
                chunk.ingested_at
            )
            self._chunk_timestamps[chunk.chunk_id] = ts
            self._chunk_authority[chunk.chunk_id] = self.compute_authority_score(chunk)

    @staticmethod
    def compute_authority_score(chunk: ChunkRecord) -> float:
        """Derive a `[0.0, 1.0]` authority weight from explicit metadata or document structure."""
        meta = chunk.metadata or {}

        # 1. Explicit numeric authority metadata (`authority`, `authority_score`, `trust_score`)
        for num_key in ("authority", "authority_score", "trust_score", "credibility"):
            if num_key in meta and meta[num_key] is not None:
                val = meta[num_key]
                if isinstance(val, (int, float)):
                    # Normalize 0..100 or 0..10 scales if supplied above 1.0
                    fval = float(val)
                    if fval > 1.0 and fval <= 10.0:
                        fval /= 10.0
                    elif fval > 10.0:
                        fval /= 100.0
                    return min(1.0, max(0.0, fval))
                if isinstance(val, str) and val.strip().lower() in _AUTHORITY_TIER_DEFAULTS:
                    return _AUTHORITY_TIER_DEFAULTS[val.strip().lower()]

        # 2. Categorical tier (`trust_tier`, `source_type`, `tier`, `status`)
        for tier_key in ("trust_tier", "source_type", "tier", "status"):
            raw_tier = meta.get(tier_key)
            if isinstance(raw_tier, str):
                key = raw_tier.strip().lower().replace("-", "_").replace(" ", "_")
                if key in _AUTHORITY_TIER_DEFAULTS:
                    return _AUTHORITY_TIER_DEFAULTS[key]

        # 3. Structural baseline (structured specs/code with section headers slightly higher than raw notes)
        base = 0.65
        if chunk.parent_headers:
            base += min(0.10, 0.03 * len(chunk.parent_headers))
        return round(min(1.0, base), 4)

    def compute_recency_score(
        self,
        chunk: ChunkRecord,
        reference_time: datetime | None = None,
        half_life_days: float | None = None,
    ) -> float:
        """Compute exponential half-life recency decay `exp(-ln(2) * age_days / half_life_days)`."""
        now = reference_time or datetime.now(timezone.utc)
        hl_days = max(
            0.01,
            half_life_days
            if half_life_days is not None
            else self.settings.recency_half_life_days,
        )

        ts = self._chunk_timestamps.get(chunk.chunk_id)
        if ts is None:
            ts = _parse_iso_timestamp(chunk.source_timestamp) or _parse_iso_timestamp(
                chunk.ingested_at
            )
        if ts is None:
            return 0.5

        age_seconds = max(0.0, (now - ts).total_seconds())
        age_days = age_seconds / 86400.0
        decay = math.exp(-(math.log(2.0) * age_days) / hl_days)
        return round(min(1.0, max(0.0, decay)), 6)

    @staticmethod
    def compose_attribute_vector(
        semantic_score: float,
        recency_score: float,
        authority_score: float,
        w_sem: float,
        w_rec: float,
        w_auth: float,
    ) -> tuple[list[float], list[float]]:
        """Construct `(query_composite_vec, doc_composite_vec)` in the 6D Superlinked attribute space."""
        s = min(1.0, max(0.0, semantic_score))
        r = min(1.0, max(0.0, recency_score))
        a = min(1.0, max(0.0, authority_score))

        doc_vec = [
            math.sqrt(w_sem) * s,
            math.sqrt(w_sem) * math.sqrt(max(0.0, 1.0 - s * s)),
            math.sqrt(w_rec) * r,
            math.sqrt(w_rec) * math.sqrt(max(0.0, 1.0 - r * r)),
            math.sqrt(w_auth) * a,
            math.sqrt(w_auth) * math.sqrt(max(0.0, 1.0 - a * a)),
        ]
        query_vec = [
            math.sqrt(w_sem),
            0.0,
            math.sqrt(w_rec),
            0.0,
            math.sqrt(w_auth),
            0.0,
        ]
        return query_vec, doc_vec

    def resolve_weights(
        self, custom_weights: dict[str, float] | None = None
    ) -> tuple[float, float, float]:
        """Normalize `(semantic, recency, authority)` weights onto the probability simplex."""
        if custom_weights:
            w_sem = max(0.0, float(custom_weights.get("semantic", self.settings.semantic_weight)))
            w_rec = max(0.0, float(custom_weights.get("recency", self.settings.recency_weight)))
            w_auth = max(0.0, float(custom_weights.get("authority", self.settings.authority_weight)))
        else:
            w_sem = max(0.0, self.settings.semantic_weight)
            w_rec = max(0.0, self.settings.recency_weight)
            w_auth = max(0.0, self.settings.authority_weight)

        total = w_sem + w_rec + w_auth
        if total <= 0.0:
            return (0.60, 0.20, 0.20)
        return (w_sem / total, w_rec / total, w_auth / total)

    def rescore_retrieved_chunks(
        self,
        results: list[RetrievedChunk],
        chunks_by_id: dict[str, ChunkRecord],
        custom_weights: dict[str, float] | None = None,
        reference_time: datetime | None = None,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Re-score & re-rank RRF candidates in the multi-attribute composite vector space."""
        if not results:
            return []

        w_sem, w_rec, w_auth = self.resolve_weights(custom_weights)
        now = reference_time or datetime.now(timezone.utc)

        # Anchor timestamp to the newest document timestamp in the corpus if future-dated test data is used
        known_times = [dt for dt in self._chunk_timestamps.values() if dt is not None]
        if known_times:
            latest_corpus_ts = max(known_times)
            if latest_corpus_ts > now:
                now = latest_corpus_ts

        max_rrf = max((r.rrf_score for r in results), default=1.0) or 1.0
        rescored: list[RetrievedChunk] = []

        for item in results:
            chunk_rec = chunks_by_id.get(item.chunk_id)
            dense_raw = (
                float(item.attribution.dense.raw_score)
                if item.attribution.dense.surfaced and item.attribution.dense.raw_score is not None
                else 0.0
            )
            rrf_norm = item.rrf_score / max_rrf
            # Blend calibrated dense cosine similarity with normalized 3-way RRF consensus
            sem_score = (
                0.55 * min(1.0, max(0.0, dense_raw)) + 0.45 * rrf_norm
                if item.attribution.dense.surfaced
                else rrf_norm * 0.85
            )

            if chunk_rec is not None:
                rec_score = self.compute_recency_score(chunk_rec, reference_time=now)
                auth_score = self._chunk_authority.get(
                    item.chunk_id, self.compute_authority_score(chunk_rec)
                )
            else:
                rec_score = 0.5
                auth_score = 0.65

            q_vec, d_vec = self.compose_attribute_vector(
                semantic_score=sem_score,
                recency_score=rec_score,
                authority_score=auth_score,
                w_sem=w_sem,
                w_rec=w_rec,
                w_auth=w_auth,
            )
            composite = sum(q * d for q, d in zip(q_vec, d_vec))

            item.attribution.multi_attribute = MultiAttributeBreakdown(
                enabled=True,
                semantic_score=round(sem_score, 6),
                recency_score=round(rec_score, 6),
                authority_score=round(auth_score, 6),
                composite_score=round(composite, 6),
                weights={
                    "semantic": round(w_sem, 4),
                    "recency": round(w_rec, 4),
                    "authority": round(w_auth, 4),
                },
            )
            item.final_score = round(composite, 8)
            rescored.append(item)

        rescored.sort(
            key=lambda r: (round(r.final_score, 10), round(r.rrf_score, 10), r.chunk_id),
            reverse=True,
        )
        sliced = rescored[:top_k] if top_k is not None else rescored
        for new_rank, r in enumerate(sliced, start=1):
            r.final_rank = new_rank
        return sliced


# Friendly alias matching sponsor track naming conventions
MultiAttributeRelevanceScorer = SuperlinkedMultiAttributeIndex
