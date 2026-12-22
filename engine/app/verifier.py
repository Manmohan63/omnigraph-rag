"""Mathematical Claim-Level Grounding Verifier & Anti-Hallucination Engine.

Verification Pipeline
---------------------
1. **Atomic Claim Decomposition (`decompose_into_claims`)**:
   Splits the draft LLM/extractive answer into atomic factual statements (sentences and
   independent clauses), stripping non-factual section preambles and retriever metadata
   annotations while preserving technical identifiers, version numbers, and citations.

2. **Three-Tier Entailment Scoring (`VERIFIED`, `PARTIAL`, `UNSUPPORTED`)**:
   Each claim `c` is evaluated against every retrieved `RetrievedChunk` and the
   `GraphStore` property graph (`networkx.MultiDiGraph`):
   - **IDF-Weighted Lexical Entailment**: Fraction of claim content/identifier tokens
     attested in a single chunk, weighted by inverse corpus frequency.
   - **Sub-Span TF-IDF Cosine Alignment**: Locates the exact verbatim substring
     (`highlighted_span`) inside `chunk.text` with highest cosine + token overlap,
     guaranteeing `supporting_chunk.text.find(highlighted_span) != -1`.
   - **Strict Literal & Numeric Gate**: Any concrete error code (`ERR_*`, `0x*`),
     code symbol, or numeric threshold asserted by `c` that is completely absent from
     all retrieved chunks and graph nodes triggers an unattested-literal penalty,
     preventing subtle numeric/code hallucinations from passing via surrounding words.
   - **Multi-Hop Graph Path Verification (`PARTIAL`)**: When a claim bridges entities
     across multiple chunks/hops (`ServiceA` in chunk 1 and `AuthDB` in chunk 2),
     `GraphStore` shortest-path search verifies the connecting relational chain and
     emits `graph_path` formatted as `ServiceA -> DEPENDS_ON -> AuthDB`.

3. **Faithfulness Score & `strict_grounding=true` Enforcement**:
   - `faithfulness_score` (%) = `(100 / N) * sum(credit(claim_i))`, with `VERIFIED = 1.0`,
     `PARTIAL = 0.65`, and `UNSUPPORTED = 0.0`.
   - When `strict_grounding=True`, any `"UNSUPPORTED"` claim is automatically pruned or
     explicitly flagged so ungrounded hallucinations never reach downstream callers
     unmarked.
"""

from __future__ import annotations

import math
import re
from collections import deque
from typing import Any

import networkx as nx

from app.graph_store import GraphStore
from app.hybrid_retriever import tokenize_for_bm25
from app.knowledge_graph import canonicalize_entity_id
from app.schemas import ClaimStatus, ClaimVerification, RetrievedChunk, VerificationReport

# Citation & retriever telemetry cleanup patterns
_INLINE_CHUNK_CITE_RE = re.compile(r"\[([a-zA-Z0-9_.:-]+::c\d{4}-[0-9a-f]{6,12})\]")
_VIA_TELEMETRY_RE = re.compile(r"\(via\s+[a-z0-9+_]+,\s*RRF=[0-9.]+\)", re.I)
_GRAPH_TAG_RE = re.compile(r"\[graph\s+\d+-hop:[^\]]+\]", re.I)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")

# Sentence & clause splitters avoiding decimals (2.5), abbreviations, and trailing citations
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9`\"'])")
_TRAILING_BREADCRUMB_RE = re.compile(r"\s*\([^()\n]*>[^()\n]*\)\s*(?=\[|$)")
_CLAUSE_SPLIT_RE = re.compile(
    r";\s+|,\s+(?:whereas|while|although|but\s+(?=[A-Za-z0-9_`]{3,}\s+[a-z]{3,}))\s*"
)

# Strict factual literals: error codes, hex faults, and numbers/units
_STRICT_CODE_LITERAL_RE = re.compile(
    r"\b(?:ERR_[A-Z0-9_]{2,}|[A-Z]{2,8}[-_]\d{3,6}|0x[0-9A-Fa-f]{4,16}|CVE-\d{4}-\d{4,7})\b"
)
_PASCAL_OR_ENDPOINT_PREMISE_RE = re.compile(
    r"(?:/[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_{}.-]+)+|\b[A-Z][a-z0-9]+(?:[A-Z][a-zA-Z0-9]+)+\b)"
)
_NUMERIC_FACT_RE = re.compile(r"(?<![A-Za-z0-9_.-])\d+(?:\.\d+)?(?:\s*(?:ms|s|sec|seconds|m|min|minutes|h|hours|days|%|gb|mb|kb))?\b", re.I)

_STOP_CLAIM_TOKENS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "by", "can", "could",
    "did", "do", "does", "during", "each", "either", "for", "from", "had", "has", "have",
    "having", "how", "if", "in", "into", "is", "it", "its", "may", "might", "more", "most",
    "must", "not", "of", "on", "only", "or", "other", "over", "same", "should", "so", "some",
    "such", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this",
    "those", "through", "to", "under", "up", "upon", "very", "via", "was", "were", "what",
    "when", "whenever", "where", "which", "while", "who", "will", "with", "within", "without",
    "would", "indirectly", "directly", "across", "using", "used", "also", "therefore", "thus",
}

_META_PREAMBLE_PREFIXES = (
    "grounded synthesis across ",
    "based on the retrieved evidence",
    "here is the grounded answer",
    "according to the retrieved context",
)

_ABSTENTION_PHRASES = (
    "no relevant evidence was found",
    "retrieved evidence does not contain",
    "cannot answer this query from the provided",
    "insufficient evidence in the indexed corpus",
)


def _extract_content_tokens(text: str) -> list[str]:
    """Extract informative lexical & identifier tokens excluding stopwords."""
    raw_toks = tokenize_for_bm25(text)
    return [t for t in raw_toks if len(t) >= 2 and t not in _STOP_CLAIM_TOKENS]


def _extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric literals (`250`, `24`, `0.5`) outside identifiers."""
    # Mask identifiers/chunk_ids/hex codes first so `c0001` or `ERR_409` digits aren't double-counted as bare numbers
    masked = _INLINE_CHUNK_CITE_RE.sub(" ", text)
    masked = _STRICT_CODE_LITERAL_RE.sub(" ", masked)
    masked = re.sub(r"\b[A-Za-z_][A-Za-z0-9_.-]*\d+[A-Za-z0-9_.-]*\b", " ", masked)
    nums: set[str] = set()
    for m in re.finditer(r"\b(\d+(?:\.\d+)?)\b", masked):
        nums.add(m.group(1))
    return nums


class GroundingVerifier:
    """Decomposes generated answers into atomic claims and verifies each mathematically."""

    def decompose_into_claims(self, answer: str) -> list[str]:
        """Split a draft answer into clean, atomic factual claims (sentences/clauses)."""
        if not answer or not answer.strip():
            return []

        claims: list[str] = []
        for raw_line in re.split(r"\n+", answer.strip()):
            cleaned_line = _BULLET_PREFIX_RE.sub("", raw_line).strip()
            if not cleaned_line or cleaned_line.startswith("#"):
                continue
            low = cleaned_line.lower()
            if (
                any(low.startswith(pref) for pref in _META_PREAMBLE_PREFIXES)
                and cleaned_line.endswith(":")
            ):
                continue

            # Strip internal synthesizer telemetry suffixes while keeping factual text & [chunk_id]
            cleaned_line = _VIA_TELEMETRY_RE.sub("", cleaned_line)
            cleaned_line = _GRAPH_TAG_RE.sub("", cleaned_line)
            cleaned_line = _TRAILING_BREADCRUMB_RE.sub(" ", cleaned_line)
            cleaned_line = re.sub(r"\s+", " ", cleaned_line).strip()
            if not cleaned_line:
                continue

            # Extract any line-level [chunk_id] citation so each split sentence inherits it
            line_cites = _INLINE_CHUNK_CITE_RE.findall(cleaned_line)
            cite_suffix = f" [{line_cites[0]}]" if line_cites else ""

            for sent in _SENTENCE_BOUNDARY_RE.split(cleaned_line):
                for clause in _CLAUSE_SPLIT_RE.split(sent):
                    c_str = clause.strip().strip(" -•")
                    c_no_cite = _INLINE_CHUNK_CITE_RE.sub("", c_str).strip()
                    if len(_extract_content_tokens(c_no_cite)) >= 2:
                        if cite_suffix and not _INLINE_CHUNK_CITE_RE.search(c_str):
                            c_str = f"{c_str}{cite_suffix}"
                        claims.append(c_str)

        return claims

    def verify_and_enforce(
        self,
        draft_answer: str,
        chunks: list[RetrievedChunk],
        graph_store: GraphStore | None = None,
        strict_grounding: bool = False,
        query: str | None = None,
    ) -> tuple[str, VerificationReport]:
        """Verify `draft_answer` against `chunks` & `graph_store`, optionally rewriting if `strict_grounding=True`."""
        # Check for adversarial unanswerable premises (fabricated error codes, endpoints, or PascalCase services in query)
        if query and strict_grounding:
            corpus_blob = " ".join(
                f"{' '.join(c.parent_headers)} {c.text}" for c in chunks
            ).lower()
            if graph_store is not None:
                corpus_blob += " " + " ".join(
                    str(attrs.get("label", nid)).lower()
                    for nid, attrs in graph_store.graph.nodes(data=True)
                )
            missing_premises: list[str] = []
            for m in _STRICT_CODE_LITERAL_RE.finditer(query):
                lit = m.group(0)
                if lit.lower() not in corpus_blob:
                    missing_premises.append(lit)
            for m in _PASCAL_OR_ENDPOINT_PREMISE_RE.finditer(query):
                sym = m.group(0)
                if sym.lower() not in corpus_blob and sym not in missing_premises:
                    missing_premises.append(sym)

            if missing_premises:
                abstention = (
                    f"[STRICT GROUNDING] Unanswerable premise detected: queried entity/code "
                    f"{', '.join(missing_premises)} is not attested in the retrieved evidence."
                )
                flagged = ClaimVerification(
                    claim=f"Premise check for {', '.join(missing_premises)}",
                    status="UNSUPPORTED",
                    confidence=0.0,
                    supporting_chunk_id=None,
                    highlighted_span=None,
                    graph_path=None,
                    unattested_literals=missing_premises,
                )
                return abstention, VerificationReport(
                    faithfulness_score=100.0,
                    strict_grounding_applied=True,
                    was_rewritten=True,
                    verified_count=0,
                    partial_count=0,
                    unsupported_count=1,
                    claims=[flagged],
                    flagged_claims=[
                        f"Unattested query premise: {', '.join(missing_premises)}"
                    ],
                    draft_answer=draft_answer,
                )
        if not draft_answer or not draft_answer.strip():
            empty_report = VerificationReport(
                faithfulness_score=100.0,
                strict_grounding_applied=strict_grounding,
                was_rewritten=False,
                claims=[],
            )
            return draft_answer, empty_report

        low_draft = draft_answer.strip().lower()
        if not chunks and any(p in low_draft for p in _ABSTENTION_PHRASES):
            # Honest abstention when corpus has no matching evidence is 100% faithful
            abstain_report = VerificationReport(
                faithfulness_score=100.0,
                strict_grounding_applied=strict_grounding,
                was_rewritten=False,
                claims=[],
            )
            return draft_answer, abstain_report

        atomic_claims = self.decompose_into_claims(draft_answer)
        if not atomic_claims:
            fallback_report = VerificationReport(
                faithfulness_score=100.0 if not chunks else 0.0,
                strict_grounding_applied=strict_grounding,
                was_rewritten=False,
                claims=[],
            )
            return draft_answer, fallback_report

        # Precompute corpus-level token IDF and attested literals across all retrieved chunks + graph
        chunk_tokens_map: dict[str, set[str]] = {}
        union_tokens: set[str] = set()
        union_error_codes: set[str] = set()
        union_numbers: set[str] = set()
        df_counts: dict[str, int] = {}

        for ch in chunks:
            # Include both verbatim text and parent section headers as valid chunk context
            full_ctx = f"{' '.join(ch.parent_headers)} {ch.text}"
            toks = set(_extract_content_tokens(full_ctx))
            chunk_tokens_map[ch.chunk_id] = toks
            union_tokens.update(toks)
            for t in toks:
                df_counts[t] = df_counts.get(t, 0) + 1
            for em in _STRICT_CODE_LITERAL_RE.finditer(full_ctx):
                union_error_codes.add(em.group(0).lower())
            union_numbers.update(_extract_numbers(full_ctx))

        if graph_store is not None:
            for nid, attrs in graph_store.graph.nodes(data=True):
                lbl = str(attrs.get("label", nid))
                union_tokens.update(_extract_content_tokens(lbl))
                if str(attrs.get("entity_type", "")) == "ERROR_CODE":
                    union_error_codes.add(lbl.lower())

        n_chunks = max(1, len(chunks))
        token_weights = {
            t: 1.0 + math.log((n_chunks + 1.0) / (df_counts.get(t, 0) + 0.5))
            for t in union_tokens
        }

        verifications: list[ClaimVerification] = []
        for raw_claim in atomic_claims:
            verdict = self._verify_single_claim(
                raw_claim=raw_claim,
                chunks=chunks,
                chunk_tokens_map=chunk_tokens_map,
                union_tokens=union_tokens,
                union_error_codes=union_error_codes,
                union_numbers=union_numbers,
                token_weights=token_weights,
                graph_store=graph_store,
            )
            verifications.append(verdict)

        verified_cnt = sum(1 for v in verifications if v.status == "VERIFIED")
        partial_cnt = sum(1 for v in verifications if v.status == "PARTIAL")
        unsupported_cnt = sum(1 for v in verifications if v.status == "UNSUPPORTED")

        status_credit = {"VERIFIED": 1.0, "PARTIAL": 0.65, "UNSUPPORTED": 0.0}
        raw_faithfulness = (
            100.0 * sum(status_credit[v.status] for v in verifications) / len(verifications)
        )
        faithfulness_score = round(raw_faithfulness, 2)

        final_answer = draft_answer
        was_rewritten = False
        flagged_claims = [v.claim for v in verifications if v.status == "UNSUPPORTED"]

        if strict_grounding and unsupported_cnt > 0:
            was_rewritten = True
            final_answer = self._rewrite_strictly_grounded_answer(verifications)

        report = VerificationReport(
            faithfulness_score=faithfulness_score,
            strict_grounding_applied=strict_grounding,
            was_rewritten=was_rewritten,
            verified_count=verified_cnt,
            partial_count=partial_cnt,
            unsupported_count=unsupported_cnt,
            claims=verifications,
            flagged_claims=flagged_claims if strict_grounding else [],
            draft_answer=draft_answer if was_rewritten else None,
        )
        return final_answer, report

    def _verify_single_claim(
        self,
        raw_claim: str,
        chunks: list[RetrievedChunk],
        chunk_tokens_map: dict[str, set[str]],
        union_tokens: set[str],
        union_error_codes: set[str],
        union_numbers: set[str],
        token_weights: dict[str, float],
        graph_store: GraphStore | None,
    ) -> ClaimVerification:
        cited_ids = _INLINE_CHUNK_CITE_RE.findall(raw_claim)
        clean_claim = _INLINE_CHUNK_CITE_RE.sub("", raw_claim).strip(" .,;-")
        if not clean_claim:
            clean_claim = raw_claim

        claim_tokens = _extract_content_tokens(clean_claim)
        if not claim_tokens or not chunks:
            return ClaimVerification(
                claim=clean_claim,
                status="UNSUPPORTED",
                confidence=0.0,
                supporting_chunk_id=None,
                highlighted_span=None,
                graph_path=None,
            )

        # 1. Check strict factual literals (error codes & numeric quantities)
        unattested: list[str] = []
        for em in _STRICT_CODE_LITERAL_RE.finditer(clean_claim):
            code_lit = em.group(0)
            if code_lit.lower() not in union_error_codes and code_lit.lower() not in union_tokens:
                unattested.append(code_lit)

        claim_nums = _extract_numbers(clean_claim)
        for num in claim_nums:
            if num not in union_numbers:
                unattested.append(num)

        unique_claim_toks = list(dict.fromkeys(claim_tokens))
        total_w = sum(token_weights.get(t, 1.8) for t in unique_claim_toks) or 1.0

        # 2. Score each retrieved chunk for direct single-chunk entailment
        best_chunk: RetrievedChunk | None = None
        best_single_score = -1.0
        best_span: str | None = None

        for ch in chunks:
            ch_toks = chunk_tokens_map.get(ch.chunk_id, set())
            matched_w = sum(
                token_weights.get(t, 1.0) for t in unique_claim_toks if t in ch_toks
            )
            lex_coverage = matched_w / total_w

            span_text, span_cos = self._find_best_verbatim_span(ch.text, unique_claim_toks)
            cite_bonus = 0.06 if ch.chunk_id in cited_ids else 0.0
            combined = 0.68 * lex_coverage + 0.32 * span_cos + cite_bonus

            if combined > best_single_score:
                best_single_score = combined
                best_chunk = ch
                best_span = span_text

        # 3. Evaluate union coverage & Multi-hop Knowledge Graph connectivity
        union_matched_w = sum(
            token_weights.get(t, 1.0) for t in unique_claim_toks if t in union_tokens
        )
        union_coverage = union_matched_w / total_w
        graph_path_str, graph_hop_count = self._find_corroborating_graph_path(
            clean_claim, chunks, graph_store
        )

        # Check if multiple distinct chunks are needed to cover the claim's entities/tokens
        contributing_chunks = sum(
            1
            for ch in chunks
            if len(set(unique_claim_toks) & chunk_tokens_map.get(ch.chunk_id, set())) >= 2
        )

        # Check whether a single chunk contains all matched domain entities, or if the claim bridges multiple hops
        single_chunk_covers_all_entities = True
        if graph_store is not None and graph_store.node_count > 0:
            domain_eids = [
                nid
                for nid in graph_store.match_query_entities(clean_claim)
                if str(graph_store.graph.nodes[nid].get("entity_type", "")) != "SECTION"
            ]
            if len(domain_eids) >= 2:
                single_chunk_covers_all_entities = any(
                    all(
                        eid in ch.text.lower()
                        or str(graph_store.graph.nodes[eid].get("label", eid)).lower()
                        in ch.text.lower()
                        for eid in domain_eids
                    )
                    for ch in chunks
                )

        # 4. Hard gate on fabricated error codes or numbers
        if unattested:
            penalized_conf = round(max(0.05, min(0.35, best_single_score * 0.35)), 4)
            return ClaimVerification(
                claim=clean_claim,
                status="UNSUPPORTED",
                confidence=penalized_conf,
                supporting_chunk_id=None,
                highlighted_span=None,
                graph_path=None,
                unattested_literals=unattested,
            )

        # If claim is corroborated by a chunk that was surfaced via multi-hop graph traversal,
        # attach its discovery path when no intra-claim multi-entity path was already set
        if graph_path_str is None and best_chunk is not None and best_chunk.attribution.graph_paths:
            for gp in best_chunk.attribution.graph_paths:
                if gp.hop_distance >= 1 and len(gp.path) >= 2:
                    parts: list[str] = []
                    for idx_p, p_node in enumerate(gp.path):
                        parts.append(p_node)
                        if idx_p < len(gp.relations):
                            parts.append(gp.relations[idx_p])
                    graph_path_str = " -> ".join(parts)
                    graph_hop_count = gp.hop_distance
                    break

        # 5. Classify VERIFIED vs PARTIAL vs UNSUPPORTED
        if (
            best_chunk is not None
            and best_single_score >= 0.62
            and single_chunk_covers_all_entities
        ):
            conf = round(min(0.99, max(0.75, best_single_score)), 4)
            return ClaimVerification(
                claim=clean_claim,
                status="VERIFIED",
                confidence=conf,
                supporting_chunk_id=best_chunk.chunk_id,
                highlighted_span=best_span,
                graph_path=graph_path_str,
            )

        # Multi-hop / cross-chunk inference -> PARTIAL
        if (
            best_chunk is not None
            and (
                (graph_path_str is not None and union_coverage >= 0.45)
                or (contributing_chunks >= 2 and union_coverage >= 0.60)
                or (best_single_score >= 0.45 and union_coverage >= 0.58)
            )
        ):
            multi_score = max(
                best_single_score,
                0.55 * union_coverage + (0.22 if graph_path_str else 0.0),
            )
            conf = round(min(0.84, max(0.48, multi_score)), 4)
            return ClaimVerification(
                claim=clean_claim,
                status="PARTIAL",
                confidence=conf,
                supporting_chunk_id=best_chunk.chunk_id,
                highlighted_span=best_span,
                graph_path=graph_path_str,
            )

        low_conf = round(max(0.0, min(0.42, max(0.0, best_single_score))), 4)
        return ClaimVerification(
            claim=clean_claim,
            status="UNSUPPORTED",
            confidence=low_conf,
            supporting_chunk_id=None,
            highlighted_span=None,
            graph_path=None,
        )

    @staticmethod
    def _find_best_verbatim_span(
        chunk_text: str, claim_tokens: list[str]
    ) -> tuple[str, float]:
        """Return `(exact_substring_of_chunk_text, cosine_overlap)`."""
        if not chunk_text:
            return "", 0.0

        # Split chunk into candidate verbatim spans (sentences / lines) using exact regex match indices
        spans: list[tuple[int, int]] = []
        for m in re.finditer(r"[^\n.!?]+(?:[.!?]|$)", chunk_text):
            s, e = m.start(), m.end()
            while s < e and chunk_text[s].isspace():
                s += 1
            while e > s and chunk_text[e - 1].isspace():
                e -= 1
            if e - s >= 6:
                spans.append((s, e))

        if not spans:
            stripped = chunk_text.strip()
            pos = chunk_text.find(stripped)
            spans = [(pos, pos + len(stripped))] if pos != -1 else [(0, len(chunk_text))]

        claim_set = set(claim_tokens)
        best_slice = chunk_text[spans[0][0] : spans[0][1]]
        best_sim = 0.0

        # Evaluate single spans and adjacent 2-span windows (still exact substrings of chunk_text!)
        candidates: list[tuple[int, int]] = list(spans)
        for idx in range(len(spans) - 1):
            candidates.append((spans[idx][0], spans[idx + 1][1]))

        for s_idx, e_idx in candidates:
            sub = chunk_text[s_idx:e_idx]
            sub_toks = set(_extract_content_tokens(sub))
            if not sub_toks:
                continue
            inter = len(claim_set & sub_toks)
            if inter == 0:
                continue
            # Cosine similarity on binary bag-of-content-words + recall boost
            cos = inter / math.sqrt(len(claim_set) * len(sub_toks))
            recall = inter / len(claim_set)
            score = 0.55 * recall + 0.45 * cos
            if score > best_sim:
                best_sim = score
                best_slice = sub

        return best_slice, best_sim

    @staticmethod
    def _find_corroborating_graph_path(
        claim_text: str,
        chunks: list[RetrievedChunk],
        graph_store: GraphStore | None,
    ) -> tuple[str | None, int]:
        """Find a 1-hop or multi-hop relational path `A -> REL -> B` connecting entities in `claim_text`."""
        if graph_store is None or graph_store.node_count == 0:
            # Fallback to chunk attribution graph_paths if GraphStore wasn't passed
            low = claim_text.lower()
            for ch in chunks:
                for gp in ch.attribution.graph_paths:
                    if (
                        gp.hop_distance >= 1
                        and gp.seed_entity.lower() in low
                        and gp.target_entity.lower() in low
                    ):
                        parts: list[str] = []
                        for idx, node_name in enumerate(gp.path):
                            parts.append(node_name)
                            if idx < len(gp.relations):
                                parts.append(gp.relations[idx])
                        return " -> ".join(parts), gp.hop_distance
            return None, 0

        matched_nodes = graph_store.match_query_entities(claim_text)
        # Prefer non-SECTION domain entities ordered by appearance in the claim text
        claim_low = claim_text.lower()
        domain_nodes = [
            nid
            for nid in matched_nodes
            if str(graph_store.graph.nodes[nid].get("entity_type", "")) != "SECTION"
        ]
        candidates = domain_nodes if len(domain_nodes) >= 2 else matched_nodes
        if len(candidates) < 2:
            return None, 0

        def text_pos(nid: str) -> int:
            lbl = str(graph_store.graph.nodes[nid].get("label", nid)).lower()
            idx = claim_low.find(lbl)
            if idx != -1:
                return idx
            idx2 = claim_low.find(nid)
            return idx2 if idx2 != -1 else 9999

        candidates = sorted(candidates[:8], key=text_pos)
        candidate_labels_low = {
            str(graph_store.graph.nodes[nid].get("label", nid)).lower()
            for nid in candidates
        }

        def share_single_chunk(u: str, v: str) -> bool:
            u_lbl = str(graph_store.graph.nodes[u].get("label", u)).lower()
            v_lbl = str(graph_store.graph.nodes[v].get("label", v)).lower()
            return any(
                (u in ch.text.lower() or u_lbl in ch.text.lower())
                and (v in ch.text.lower() or v_lbl in ch.text.lower())
                for ch in chunks
            )

        best_choice: tuple[tuple[int, int, int], str, int] | None = None

        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                src, dst = candidates[i], candidates[j]
                path_str, hops = GroundingVerifier._shortest_relational_path(
                    graph_store.graph, src, dst, max_hops=3
                )
                if path_str is None:
                    continue
                cross_chunk = 1 if not share_single_chunk(src, dst) else 0
                p_low = path_str.lower()
                covered_entities = sum(1 for lbl in candidate_labels_low if lbl in p_low)
                # Rank by: (bridges distinct chunks, covers most claim entities, fewest hops)
                rank_key = (cross_chunk, covered_entities, -hops)
                if best_choice is None or rank_key > best_choice[0]:
                    best_choice = (rank_key, path_str, hops)

        if best_choice is not None:
            return best_choice[1], best_choice[2]
        return None, 0

    @staticmethod
    def _shortest_relational_path(
        graph: nx.MultiDiGraph, src: str, dst: str, max_hops: int = 3
    ) -> tuple[str | None, int]:
        """BFS over `MultiDiGraph` formatting path as `EntityA -> RELATION -> EntityB`."""
        if src == dst or not graph.has_node(src) or not graph.has_node(dst):
            return None, 0

        src_label = str(graph.nodes[src].get("label", src))
        queue: deque[tuple[str, int, list[str]]] = deque([(src, 0, [src_label])])
        visited = {src}

        while queue:
            curr, hops, chain = queue.popleft()
            if hops >= max_hops:
                continue

            # Prioritize directed outgoing edges with non-generic predicates over CO_OCCURS_WITH
            neighbors: list[tuple[int, str, str]] = []
            for nbr in graph.successors(curr):
                for key, edata in graph[curr][nbr].items():
                    rel = str(edata.get("relation", key))
                    prio = 0 if rel not in ("CO_OCCURS_WITH", "DEFINED_IN_SECTION") else 1
                    neighbors.append((prio, nbr, rel))
            for pred in graph.predecessors(curr):
                for key, edata in graph[pred][curr].items():
                    rel = str(edata.get("relation", key))
                    prio = 2 if rel not in ("CO_OCCURS_WITH", "DEFINED_IN_SECTION") else 3
                    neighbors.append((prio, pred, rel))

            neighbors.sort(key=lambda item: item[0])

            for _, nbr, rel in neighbors[:18]:
                nbr_label = str(graph.nodes[nbr].get("label", nbr))
                next_chain = [*chain, rel, nbr_label]
                if nbr == dst:
                    return " -> ".join(next_chain), hops + 1
                if (
                    nbr not in visited
                    and str(graph.nodes[nbr].get("entity_type", "")) != "SECTION"
                ):
                    visited.add(nbr)
                    queue.append((nbr, hops + 1, next_chain))

        return None, 0

    @staticmethod
    def _rewrite_strictly_grounded_answer(verifications: list[ClaimVerification]) -> str:
        """Rewrite response retaining only VERIFIED/PARTIAL claims and flagging pruned hallucinations."""
        kept_lines: list[str] = []
        removed_count = 0

        for v in verifications:
            if v.status in ("VERIFIED", "PARTIAL"):
                cite = f" [{v.supporting_chunk_id}]" if v.supporting_chunk_id else ""
                path_suffix = (
                    f" (inferred via {v.graph_path})"
                    if v.status == "PARTIAL" and v.graph_path
                    else ""
                )
                sentence = v.claim.rstrip(".") + "."
                kept_lines.append(f"{sentence}{path_suffix}{cite}")
            else:
                removed_count += 1

        if not kept_lines:
            return (
                "[STRICT GROUNDING] All generated claims were flagged as UNSUPPORTED against "
                "the retrieved evidence and withheld to prevent hallucination."
            )

        body = " ".join(kept_lines)
        return (
            f"{body}\n\n"
            f"[STRICT GROUNDING: {removed_count} unsupported claim(s) removed during verification.]"
        )
