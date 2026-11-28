"""Citation-grounded answer generator with Gemini LLM and deterministic extractive fallback."""

from __future__ import annotations

import logging
import re
from typing import Any

from app.config import EngineSettings
from app.schemas import CitationSpan, RetrievedChunk

logger = logging.getLogger("omnigraph.generator")

try:
    from google import genai
    from google.genai import types as genai_types

    _HAS_GENAI = True
except Exception:  # pragma: no cover
    genai = None  # type: ignore[assignment]
    genai_types = None  # type: ignore[assignment]
    _HAS_GENAI = False

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


class GroundedGenerator:
    """Produces verifiable, chunk-cited answers from RRF-ranked hybrid retrieval results."""

    def __init__(self, settings: EngineSettings) -> None:
        self.settings = settings
        self._gemini_disabled = False

    @property
    def active_backend(self) -> str:
        if self.settings.has_gemini_key and _HAS_GENAI and not self._gemini_disabled:
            return f"gemini:{self.settings.gemini_generation_model}"
        return "local:extractive-grounded-synthesizer"

    def generate(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> tuple[str, str, list[CitationSpan]]:
        """Synthesize a grounded answer and return `(answer, backend_used, citations)`."""
        if not chunks:
            return (
                "No relevant evidence was found in the indexed corpus to answer this query.",
                self.active_backend,
                [],
            )

        citations = [
            CitationSpan(
                chunk_id=c.chunk_id,
                doc_id=c.doc_id,
                parent_headers=c.parent_headers,
                char_start=c.char_start,
                char_end=c.char_end,
                rrf_score=c.rrf_score,
                retrievers=list(c.attribution.retrievers),
                excerpt=self._make_excerpt(c.text, query),
            )
            for c in chunks
        ]

        if self.settings.has_gemini_key and _HAS_GENAI and not self._gemini_disabled:
            try:
                answer = self._generate_with_gemini(query, chunks)
                return answer, f"gemini:{self.settings.gemini_generation_model}", citations
            except Exception as exc:
                logger.warning(
                    "Gemini generation (%s) failed (%s); using extractive grounded fallback.",
                    self.settings.gemini_generation_model,
                    exc,
                )
                self._gemini_disabled = True

        answer = self._extractive_grounded_answer(query, chunks)
        return answer, "local:extractive-grounded-synthesizer", citations

    def _generate_with_gemini(self, query: str, chunks: list[RetrievedChunk]) -> str:
        assert genai is not None
        client = genai.Client(api_key=self.settings.gemini_api_key)

        evidence_blocks: list[str] = []
        for c in chunks:
            breadcrumb = " > ".join(c.parent_headers) if c.parent_headers else "Root"
            via = ", ".join(c.attribution.retrievers)
            evidence_blocks.append(
                f"Chunk ID: [{c.chunk_id}]\n"
                f"Document: {c.doc_id} | Section: {breadcrumb} | Offsets: {c.char_start}..{c.char_end} | Surfaced by: {via}\n"
                f"Content:\n{c.text}"
            )

        prompt = (
            "You are OmniGraphRAG, a verifiable technical question-answering engine.\n"
            "Answer the user's query STRICTLY using the provided evidence chunks.\n"
            "Rules:\n"
            "1. Cite supporting chunks inline using exact bracketed IDs like [doc::c0000-abcd1234].\n"
            "2. Do not invent facts, error codes, or configurations absent from the evidence.\n"
            "3. If multi-hop connections span multiple chunks, explain the chain clearly with citations.\n"
            "4. If the evidence does not answer the query, state clearly what is missing.\n\n"
            f"=== RETRIEVED EVIDENCE ===\n{chr(10).join(evidence_blocks)}\n\n"
            f"=== USER QUERY ===\n{query}"
        )

        kwargs: dict[str, Any] = {
            "model": self.settings.gemini_generation_model,
            "contents": prompt,
        }
        if genai_types is not None and hasattr(genai_types, "GenerateContentConfig"):
            kwargs["config"] = genai_types.GenerateContentConfig(temperature=0.1)

        resp = client.models.generate_content(**kwargs)
        text = (getattr(resp, "text", None) or "").strip()
        return text or self._extractive_grounded_answer(query, chunks)

    def _extractive_grounded_answer(
        self, query: str, chunks: list[RetrievedChunk]
    ) -> str:
        """Deterministic extractive synthesis citing exact chunk IDs across single- and multi-hop chunks."""
        q_terms = {
            tok.lower()
            for tok in re.findall(r"[A-Za-z0-9_./:-]{3,}", query)
            if tok.lower()
            not in {
                "what", "when", "where", "which", "why", "how",
                "the", "and", "for", "with", "does", "are", "without",
            }
        }

        synthesized_sentences: list[str] = []
        seen_Normalized: set[str] = set()

        for chunk in chunks[:4]:
            best_snippet = self._select_best_sentences(chunk.text, q_terms)
            norm_key = best_snippet.lower().strip(" .")
            if not norm_key or norm_key in seen_Normalized:
                continue
            seen_Normalized.add(norm_key)
            clean_sent = best_snippet.rstrip(".")
            synthesized_sentences.append(f"{clean_sent}. [{chunk.chunk_id}]")

        return "\n".join(synthesized_sentences)

    @staticmethod
    def _select_best_sentences(text: str, q_terms: set[str], max_len: int = 280) -> str:
        candidates = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
        if not candidates:
            compact = re.sub(r"\s+", " ", text).strip()
            return compact[:max_len]

        scored: list[tuple[int, int, str]] = []
        for idx, sent in enumerate(candidates):
            s_low = sent.lower()
            hits = sum(1 for t in q_terms if t in s_low)
            scored.append((hits, -idx, sent))

        scored.sort(reverse=True)
        chosen = re.sub(r"\s+", " ", scored[0][2]).strip()
        if len(chosen) < 90 and len(scored) > 1 and scored[1][0] > 0:
            second = re.sub(r"\s+", " ", scored[1][2]).strip()
            chosen = f"{chosen} {second}"
        if len(chosen) > max_len:
            return chosen[: max_len - 3].rstrip() + "..."
        return chosen

    @staticmethod
    def _make_excerpt(text: str, query: str, max_chars: int = 200) -> str:
        compact = re.sub(r"\s+", " ", text).strip()
        if len(compact) <= max_chars:
            return compact
        q_words = [w.lower() for w in re.findall(r"[A-Za-z0-9_./:-]{3,}", query)]
        low = compact.lower()
        for w in q_words:
            pos = low.find(w)
            if pos != -1:
                start = max(0, pos - 50)
                end = min(len(compact), start + max_chars)
                prefix = "..." if start > 0 else ""
                suffix = "..." if end < len(compact) else ""
                return f"{prefix}{compact[start:end].strip()}{suffix}"
        return compact[: max_chars - 3].rstrip() + "..."
