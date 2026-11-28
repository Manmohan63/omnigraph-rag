"""Structure-aware document chunker for Markdown, plain text, JSON, and source code.

Architectural Overview & Chunk Overlap Trade-offs
-------------------------------------------------
Naive fixed-character sliding windows split mid-token, sever code blocks or JSON
objects, and detach leaf paragraphs from the section headers that scope their meaning
(e.g., a paragraph saying "Set timeout to 30s" loses whether it belongs to `## Redis`
or `## PostgreSQL`).

`StructureAwareChunker` resolves this with two invariants:
1. **Structural Hierarchy Preservation (`parent_headers`)**:
   - **Markdown**: Tracks ATX (`#`..`######`) and Setext (`===` / `---`) heading stacks
     while treating fenced code blocks (``` / ~~~) as atomic regions so `# comments`
     inside code blocks are never misparsed as Markdown headers.
   - **JSON**: Performs a single-pass lexical scan over raw JSON text (respecting string
     escapes) to track exact object key/array paths (e.g., `["services", "auth", "limits"]`)
     while slicing at top-level/nested structural boundaries (`{`, `[`, `,`).
   - **Code**: Recognizes module/class/function/method declarations across Python,
     TypeScript/JavaScript, Go, Rust, and Java, maintaining scope breadcrumbs such as
     `["class HybridRetriever", "def retrieve"]`.
   - **Plain Text**: Detects numbered sections (`1.2 Architecture`) and ALL-CAPS headers,
     falling back to paragraph/sentence boundaries.
2. **Exact Character Offset Verifiability (`char_start`, `char_end`)**:
   Every emitted `ChunkRecord` guarantees `raw_content[chunk.char_start:chunk.char_end] == chunk.text`.
   Structural context (`parent_headers`) is stored alongside the verbatim slice and
   injected via `ChunkRecord.contextualized_text` at indexing time rather than mutating
   the raw text, preserving byte/character-exact citation highlighting.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Any

from app.schemas import ChunkRecord, DocumentInput, DocumentType

# File extensions mapped to DocumentType
_MARKDOWN_EXTS = {".md", ".markdown", ".mdx", ".rst"}
_JSON_EXTS = {".json", ".jsonl", ".ndjson"}
_CODE_EXTS = {
    ".py",
    ".pyi",
    ".ts",
    ".tsx",
    ".js",
    ".jsx",
    ".mjs",
    ".go",
    ".rs",
    ".java",
    ".kt",
    ".c",
    ".cc",
    ".cpp",
    ".h",
    ".hpp",
    ".cs",
    ".rb",
    ".php",
    ".swift",
    ".scala",
    ".sql",
    ".sh",
    ".yaml",
    ".yml",
    ".toml",
}

_ATX_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
_SETEXT_H1_RE = re.compile(r"^={3,}\s*$")
_SETEXT_H2_RE = re.compile(r"^-{3,}\s*$")

# Plain-text structural heading patterns
_NUMBERED_HEADING_RE = re.compile(
    r"^(?:section\s+)?(\d+(?:\.\d+){0,3})[.)\s]+([A-Z][^\n]{2,78})$", re.IGNORECASE
)
_ALLCAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z0-9 _/\-:]{3,70}$")

# Source-code structural symbol patterns (indent, kind, symbol_name)
_CODE_DECL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"^([ \t]*)(?:async\s+)?def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("),
        "def",
    ),
    (
        re.compile(r"^([ \t]*)class\s+([A-Za-z_][A-Za-z0-9_]*)\b"),
        "class",
    ),
    (
        re.compile(
            r"^([ \t]*)(?:export\s+)?(?:default\s+)?(?:abstract\s+)?(?:class|interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)"
        ),
        "type",
    ),
    (
        re.compile(
            r"^([ \t]*)(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*[(<]"
        ),
        "function",
    ),
    (
        re.compile(
            r"^([ \t]*)func\s+(?:\([^)]+\)\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*[([]"
        ),
        "func",
    ),
    (
        re.compile(
            r"^([ \t]*)(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:fn|struct|enum|trait|impl)\s+([A-Za-z_][A-Za-z0-9_]*)"
        ),
        "rust",
    ),
]


@dataclass(slots=True)
class _SectionSpan:
    """Internal structural span `[start, end)` paired with its enclosing header stack."""

    start: int
    end: int
    headers: list[str]
    atomic: bool = False


@dataclass(slots=True)
class _LineSpan:
    """Single line with exact `[start, end)` offsets in the raw document."""

    start: int
    end: int
    raw: str
    stripped: str


def _split_lines_with_offsets(text: str) -> list[_LineSpan]:
    """Split text into lines while tracking exact character offsets."""
    lines: list[_LineSpan] = []
    pos = 0
    n = len(text)
    while pos < n:
        nl = text.find("\n", pos)
        if nl == -1:
            raw = text[pos:n]
            lines.append(_LineSpan(start=pos, end=n, raw=raw, stripped=raw.rstrip("\r\n")))
            break
        end = nl + 1
        raw = text[pos:end]
        lines.append(_LineSpan(start=pos, end=end, raw=raw, stripped=raw.rstrip("\r\n")))
        pos = end
    return lines


def detect_document_type(content: str, filename: str | None = None) -> DocumentType:
    """Infer `DocumentType` from filename extension or structural heuristics."""
    if filename:
        ext = PurePosixPath(filename.replace("\\", "/")).suffix.lower()
        if ext in _MARKDOWN_EXTS:
            return DocumentType.MARKDOWN
        if ext in _JSON_EXTS:
            return DocumentType.JSON
        if ext in _CODE_EXTS:
            return DocumentType.CODE
        if ext == ".txt":
            return DocumentType.TEXT

    stripped = content.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            json.loads(stripped)
            return DocumentType.JSON
        except ValueError:
            # Check JSONL (multiple JSON objects per line)
            non_empty = [ln.strip() for ln in stripped.splitlines()[:5] if ln.strip()]
            if len(non_empty) >= 2 and all(ln.startswith("{") and ln.endswith("}") for ln in non_empty):
                try:
                    for ln in non_empty:
                        json.loads(ln)
                    return DocumentType.JSON
                except ValueError:
                    pass

    sample_lines = content.splitlines()[:60]
    md_score = 0
    code_score = 0
    for ln in sample_lines:
        if _ATX_HEADER_RE.match(ln) or _FENCE_RE.match(ln):
            md_score += 2
        if re.match(r"^\s*[-*+]\s+\S", ln) or re.search(r"\[[^\]]+\]\([^)]+\)", ln):
            md_score += 1
        for pat, _ in _CODE_DECL_PATTERNS:
            if pat.match(ln):
                code_score += 2
                break
        if re.match(r"^\s*(?:import|from\s+\S+\s+import|package|using|#include)\s+", ln):
            code_score += 2

    if md_score >= 2 and md_score >= code_score:
        return DocumentType.MARKDOWN
    if code_score >= 2:
        return DocumentType.CODE
    return DocumentType.TEXT


class StructureAwareChunker:
    """Ingests Markdown, plain text, JSON, and source code into offset-exact chunks."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_size < 32:
            raise ValueError("chunk_size must be at least 32 characters.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(
        self,
        doc: DocumentInput,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> tuple[str, DocumentType, list[ChunkRecord]]:
        """Chunk a `DocumentInput` and return `(doc_id, resolved_doc_type, chunks)`."""
        max_chars = chunk_size if chunk_size is not None else self.chunk_size
        overlap = chunk_overlap if chunk_overlap is not None else self.chunk_overlap
        if overlap >= max_chars:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")

        content = doc.content
        doc_id = doc.doc_id or self._derive_doc_id(content, doc.title, doc.filename)
        resolved_type = (
            detect_document_type(content, doc.filename)
            if doc.doc_type == DocumentType.AUTO
            else doc.doc_type
        )

        root_headers: list[str] = [doc.title.strip()] if doc.title and doc.title.strip() else []

        if resolved_type == DocumentType.MARKDOWN:
            sections = self._parse_markdown_sections(content, root_headers)
        elif resolved_type == DocumentType.JSON:
            sections = self._parse_json_sections(content, root_headers, max_chars)
        elif resolved_type == DocumentType.CODE:
            sections = self._parse_code_sections(content, root_headers)
        else:
            sections = self._parse_text_sections(content, root_headers)

        ingested_at = datetime.now(timezone.utc).isoformat()
        source_ts = (
            doc.timestamp
            or doc.metadata.get("timestamp")
            or doc.metadata.get("updated_at")
            or doc.metadata.get("created_at")
        )
        source_ts_str = str(source_ts) if source_ts is not None else None

        base_meta: dict[str, Any] = dict(doc.metadata)
        if doc.title:
            base_meta.setdefault("title", doc.title)
        if doc.filename:
            base_meta.setdefault("filename", doc.filename)

        raw_windows: list[tuple[int, int, list[str]]] = []
        prefer_lines = resolved_type in (DocumentType.CODE, DocumentType.JSON)

        for sec in sections:
            s_start, s_end = self._trim_whitespace_bounds(content, sec.start, sec.end)
            if s_start >= s_end:
                continue
            if (s_end - s_start) <= max_chars:
                raw_windows.append((s_start, s_end, sec.headers))
            else:
                sub_spans = self._split_span_with_overlap(
                    content=content,
                    start=s_start,
                    end=s_end,
                    max_chars=max_chars,
                    overlap=overlap,
                    prefer_line_breaks=prefer_lines,
                )
                for w_start, w_end in sub_spans:
                    raw_windows.append((w_start, w_end, sec.headers))

        # Guarantee at least one chunk if document contains non-whitespace characters
        if not raw_windows:
            t_start, t_end = self._trim_whitespace_bounds(content, 0, len(content))
            if t_start < t_end:
                raw_windows.append((t_start, t_end, root_headers))
            elif content:
                raw_windows.append((0, len(content), root_headers))

        chunks: list[ChunkRecord] = []
        for idx, (c_start, c_end, headers) in enumerate(raw_windows):
            slice_text = content[c_start:c_end]
            chunk_id = self._make_chunk_id(doc_id, idx, c_start, c_end, slice_text)
            chunk_meta = {
                **base_meta,
                "ingested_at": ingested_at,
                "char_length": c_end - c_start,
                "section_depth": len(headers),
            }
            if source_ts_str is not None:
                chunk_meta["source_timestamp"] = source_ts_str

            chunks.append(
                ChunkRecord(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    chunk_index=idx,
                    doc_type=resolved_type,
                    text=slice_text,
                    parent_headers=list(headers),
                    char_start=c_start,
                    char_end=c_end,
                    ingested_at=ingested_at,
                    source_timestamp=source_ts_str,
                    metadata=chunk_meta,
                )
            )

        return doc_id, resolved_type, chunks

    # ------------------------------------------------------------------
    # Format-Specific Structural Parsers
    # ------------------------------------------------------------------

    def _parse_markdown_sections(
        self, content: str, root_headers: list[str]
    ) -> list[_SectionSpan]:
        """Parse Markdown into header-scoped sections while keeping code fences intact."""
        lines = _split_lines_with_offsets(content)
        if not lines:
            return []

        sections: list[_SectionSpan] = []
        # Stack of (level, header_title); level 0 reserved for optional document title
        header_stack: list[tuple[int, str]] = [(0, h) for h in root_headers]

        in_fence = False
        fence_marker = ""
        cur_start: int | None = None
        cur_end: int = 0
        has_body = False

        def current_headers() -> list[str]:
            deduped: list[str] = []
            for _, title in header_stack:
                if not deduped or deduped[-1].lower() != title.lower():
                    deduped.append(title)
            return deduped

        def flush_section(up_to: int) -> None:
            nonlocal cur_start, has_body
            if cur_start is not None and cur_start < up_to:
                t_s, t_e = self._trim_whitespace_bounds(content, cur_start, up_to)
                if t_s < t_e:
                    sections.append(_SectionSpan(start=t_s, end=t_e, headers=current_headers()))
            cur_start = None
            has_body = False

        i = 0
        n_lines = len(lines)
        while i < n_lines:
            ln = lines[i]
            fence_match = _FENCE_RE.match(ln.stripped)
            if fence_match:
                marker = fence_match.group(1)
                if not in_fence:
                    in_fence = True
                    fence_marker = marker[0] * len(marker)
                elif ln.stripped.lstrip().startswith(fence_marker[0] * len(fence_marker)):
                    in_fence = False
                    fence_marker = ""
                if cur_start is None:
                    cur_start = ln.start
                cur_end = ln.end
                has_body = True
                i += 1
                continue

            if not in_fence:
                # Check ATX header: `# Heading`
                atx = _ATX_HEADER_RE.match(ln.stripped)
                if atx:
                    if has_body:
                        flush_section(ln.start)
                    level = len(atx.group(1))
                    title = atx.group(2).strip()
                    while header_stack and header_stack[-1][0] >= level:
                        header_stack.pop()
                    header_stack.append((level, title))
                    if cur_start is None:
                        cur_start = ln.start
                    cur_end = ln.end
                    i += 1
                    continue

                # Check Setext header (`Title\n===` or `Title\n---`)
                if (
                    i + 1 < n_lines
                    and ln.stripped.strip()
                    and not ln.stripped.lstrip().startswith(("-", "*", ">", "|"))
                ):
                    next_ln = lines[i + 1]
                    setext_level = 0
                    if _SETEXT_H1_RE.match(next_ln.stripped):
                        setext_level = 1
                    elif _SETEXT_H2_RE.match(next_ln.stripped):
                        setext_level = 2

                    if setext_level > 0:
                        if has_body:
                            flush_section(ln.start)
                        title = ln.stripped.strip()
                        while header_stack and header_stack[-1][0] >= setext_level:
                            header_stack.pop()
                        header_stack.append((setext_level, title))
                        if cur_start is None:
                            cur_start = ln.start
                        cur_end = next_ln.end
                        i += 2
                        continue

            if cur_start is None:
                cur_start = ln.start
            cur_end = ln.end
            if ln.stripped.strip():
                has_body = True
            i += 1

        flush_section(cur_end)
        return sections

    def _parse_json_sections(
        self, content: str, root_headers: list[str], max_chars: int
    ) -> list[_SectionSpan]:
        """Lexically scan JSON/JSONL to preserve key paths AND exact character offsets."""
        # Handle JSON Lines (NDJSON) first if multiple top-level lines
        lines = _split_lines_with_offsets(content)
        non_empty_lines = [ln for ln in lines if ln.stripped.strip()]
        if len(non_empty_lines) >= 2 and all(
            ln.stripped.strip().startswith("{") and ln.stripped.strip().endswith("}")
            for ln in non_empty_lines
        ):
            jsonl_sections: list[_SectionSpan] = []
            for idx, ln in enumerate(non_empty_lines):
                label = f"record[{idx}]"
                try:
                    obj = json.loads(ln.stripped)
                    if isinstance(obj, dict):
                        for id_key in ("id", "doc_id", "name", "code", "key", "type"):
                            if id_key in obj and isinstance(obj[id_key], (str, int)):
                                label = f"record[{idx}]:{obj[id_key]}"
                                break
                except ValueError:
                    pass
                jsonl_sections.append(
                    _SectionSpan(start=ln.start, end=ln.end, headers=[*root_headers, label])
                )
            return jsonl_sections

        # Single-document JSON: if compact enough, keep together with top-level keys noted
        t_start, t_end = self._trim_whitespace_bounds(content, 0, len(content))
        if (t_end - t_start) <= max_chars:
            return [_SectionSpan(start=t_start, end=t_end, headers=list(root_headers))]

        # Lexical structural scanner for nested JSON objects/arrays
        spans = self._scan_json_member_spans(content, root_headers, max_chars)
        if spans:
            return spans
        return [_SectionSpan(start=t_start, end=t_end, headers=list(root_headers))]

    def _scan_json_member_spans(
        self, content: str, parent_path: list[str], max_chars: int, base_offset: int = 0
    ) -> list[_SectionSpan]:
        """Extract exact character spans of top-level members in a JSON object or array."""
        t_start, t_end = self._trim_whitespace_bounds(content, 0, len(content))
        if t_start >= t_end:
            return []

        first_ch = content[t_start]
        last_ch = content[t_end - 1]
        if not ((first_ch == "{" and last_ch == "}") or (first_ch == "[" and last_ch == "]")):
            return [
                _SectionSpan(
                    start=base_offset + t_start,
                    end=base_offset + t_end,
                    headers=list(parent_path),
                )
            ]

        is_object = first_ch == "{"
        in_str = False
        escape = False
        depth = 0

        member_start: int | None = None
        current_key: str | None = None
        last_str_val: str | None = None
        str_buf: list[str] = []
        array_index = 0
        members: list[tuple[int, int, str, int]] = []  # (m_start, m_end, key_label, val_start)
        val_start_pos: int | None = None

        i = t_start
        while i < t_end:
            ch = content[i]
            if in_str:
                if escape:
                    str_buf.append(ch)
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                    last_str_val = "".join(str_buf)
                else:
                    str_buf.append(ch)
                i += 1
                continue

            if ch == '"':
                in_str = True
                str_buf = []
                if depth == 1 and member_start is None and not ch.isspace():
                    member_start = i
                i += 1
                continue

            if ch in "{[":
                depth += 1
                if depth == 2 and member_start is None:
                    member_start = i
                if depth == 2 and val_start_pos is None:
                    val_start_pos = i
            elif ch in "}]":
                if depth == 1 and member_start is not None:
                    m_s, m_e = self._trim_whitespace_bounds(content, member_start, i)
                    if m_s < m_e:
                        label = (
                            current_key
                            if (is_object and current_key is not None)
                            else f"[{array_index}]"
                        )
                        members.append((m_s, m_e, label, val_start_pos if val_start_pos is not None else m_s))
                    member_start = None
                    current_key = None
                    val_start_pos = None
                depth -= 1
            elif depth == 1:
                if ch == ":" and is_object and current_key is None:
                    current_key = last_str_val or "unknown"
                elif ch == ",":
                    if member_start is not None:
                        m_s, m_e = self._trim_whitespace_bounds(content, member_start, i)
                        if m_s < m_e:
                            label = (
                                current_key
                                if (is_object and current_key is not None)
                                else f"[{array_index}]"
                            )
                            members.append(
                                (m_s, m_e, label, val_start_pos if val_start_pos is not None else m_s)
                            )
                        array_index += 1
                    member_start = None
                    current_key = None
                    last_str_val = None
                    val_start_pos = None
                elif not ch.isspace():
                    if member_start is None:
                        member_start = i
                    if (not is_object or current_key is not None) and val_start_pos is None:
                        val_start_pos = i

            i += 1

        if not members:
            return [
                _SectionSpan(
                    start=base_offset + t_start,
                    end=base_offset + t_end,
                    headers=list(parent_path),
                )
            ]

        result_spans: list[_SectionSpan] = []
        for m_s, m_e, label, v_s in members:
            path = [*parent_path, label]
            if (m_e - m_s) > max_chars and v_s < m_e and content[v_s] in "{[":
                # Recurse into large nested JSON objects/arrays
                nested = self._scan_json_member_spans(
                    content[v_s:m_e], path, max_chars, base_offset=base_offset + v_s
                )
                if nested:
                    result_spans.extend(nested)
                    continue
            result_spans.append(
                _SectionSpan(start=base_offset + m_s, end=base_offset + m_e, headers=path)
            )
        return result_spans

    def _parse_code_sections(
        self, content: str, root_headers: list[str]
    ) -> list[_SectionSpan]:
        """Split source code along class/function/method scopes with indentation hierarchy."""
        lines = _split_lines_with_offsets(content)
        if not lines:
            return []

        sections: list[_SectionSpan] = []
        # Stack of (indent_width, symbol_header)
        scope_stack: list[tuple[int, str]] = [(-1, h) for h in root_headers]
        cur_start: int | None = None
        cur_end: int = 0

        def current_headers() -> list[str]:
            return [sym for _, sym in scope_stack]

        def flush(up_to: int) -> None:
            nonlocal cur_start
            if cur_start is not None and cur_start < up_to:
                t_s, t_e = self._trim_whitespace_bounds(content, cur_start, up_to)
                if t_s < t_e:
                    sections.append(_SectionSpan(start=t_s, end=t_e, headers=current_headers()))
            cur_start = None

        i = 0
        while i < len(lines):
            ln = lines[i]
            matched_decl: tuple[int, str] | None = None
            for pat, kind in _CODE_DECL_PATTERNS:
                m = pat.match(ln.stripped)
                if m:
                    indent_str, sym_name = m.group(1), m.group(2)
                    indent_width = len(indent_str.expandtabs(4))
                    matched_decl = (indent_width, f"{kind} {sym_name}")
                    break

            if matched_decl is not None:
                # Include immediately preceding decorator / attribute lines (`@app.post`, `#[derive]`)
                decl_start = ln.start
                j = i - 1
                while j >= 0 and lines[j].stripped.lstrip().startswith(("@", "#[")):
                    if cur_start is not None and lines[j].start < cur_start:
                        break
                    decl_start = lines[j].start
                    j -= 1

                flush(decl_start)
                indent_width, label = matched_decl
                while scope_stack and scope_stack[-1][0] >= indent_width:
                    scope_stack.pop()
                scope_stack.append((indent_width, label))
                cur_start = decl_start
                cur_end = ln.end
            else:
                if cur_start is None:
                    cur_start = ln.start
                cur_end = ln.end
            i += 1

        flush(cur_end)
        return sections

    def _parse_text_sections(
        self, content: str, root_headers: list[str]
    ) -> list[_SectionSpan]:
        """Parse plain text by detecting numbered or ALL-CAPS headings, else single section."""
        lines = _split_lines_with_offsets(content)
        if not lines:
            return []

        sections: list[_SectionSpan] = []
        header_stack: list[tuple[int, str]] = [(0, h) for h in root_headers]
        cur_start: int | None = None
        cur_end: int = 0

        def current_headers() -> list[str]:
            return [h for _, h in header_stack]

        def flush(up_to: int) -> None:
            nonlocal cur_start
            if cur_start is not None and cur_start < up_to:
                t_s, t_e = self._trim_whitespace_bounds(content, cur_start, up_to)
                if t_s < t_e:
                    sections.append(_SectionSpan(start=t_s, end=t_e, headers=current_headers()))
            cur_start = None

        for idx, ln in enumerate(lines):
            stripped = ln.stripped.strip()
            prev_blank = idx == 0 or not lines[idx - 1].stripped.strip()
            heading_found: tuple[int, str] | None = None

            if prev_blank and stripped:
                num_m = _NUMBERED_HEADING_RE.match(stripped)
                if num_m and not stripped.endswith("."):
                    depth = num_m.group(1).count(".") + 1
                    heading_found = (depth, f"{num_m.group(1)} {num_m.group(2).strip()}")
                elif (
                    _ALLCAPS_HEADING_RE.match(stripped)
                    and any(c.isalpha() for c in stripped)
                    and len(stripped.split()) <= 8
                ):
                    heading_found = (1, stripped.rstrip(":"))

            if heading_found is not None:
                flush(ln.start)
                level, title = heading_found
                while header_stack and header_stack[-1][0] >= level:
                    header_stack.pop()
                header_stack.append((level, title))
                cur_start = ln.start
                cur_end = ln.end
            else:
                if cur_start is None:
                    cur_start = ln.start
                cur_end = ln.end

        flush(cur_end)
        return sections

    # ------------------------------------------------------------------
    # Boundary-Aware Sliding Window Splitter with Exact Offsets
    # ------------------------------------------------------------------

    def _split_span_with_overlap(
        self,
        content: str,
        start: int,
        end: int,
        max_chars: int,
        overlap: int,
        prefer_line_breaks: bool = False,
    ) -> list[tuple[int, int]]:
        """Split `content[start:end]` into `(w_start, w_end)` windows respecting boundaries."""
        windows: list[tuple[int, int]] = []
        cursor = start

        while cursor < end:
            cursor, _ = self._trim_whitespace_bounds(content, cursor, end)
            if cursor >= end:
                break

            if end - cursor <= max_chars:
                t_s, t_e = self._trim_whitespace_bounds(content, cursor, end)
                if t_s < t_e:
                    windows.append((t_s, t_e))
                break

            hard_end = cursor + max_chars
            split_end = self._find_natural_break(
                content, cursor, hard_end, prefer_line_breaks=prefer_line_breaks
            )
            t_s, t_e = self._trim_whitespace_bounds(content, cursor, split_end)
            if t_s < t_e:
                windows.append((t_s, t_e))

            if split_end >= end:
                break

            if overlap <= 0:
                next_cursor = split_end
            else:
                raw_next = max(cursor + 1, split_end - overlap)
                next_cursor = self._align_overlap_start(content, raw_next, split_end)
                if next_cursor <= cursor:
                    next_cursor = split_end

            cursor = next_cursor

        return windows

    @staticmethod
    def _find_natural_break(
        content: str, start: int, hard_end: int, prefer_line_breaks: bool = False
    ) -> int:
        """Pick the cleanest break point inside `[start + 40% window, hard_end]`."""
        window_len = hard_end - start
        min_break = start + max(1, int(window_len * 0.45))
        segment = content[min_break:hard_end]

        # 1. Paragraph break (`\n\n`)
        para_idx = segment.rfind("\n\n")
        if para_idx != -1:
            return min_break + para_idx

        # 2. Line break (`\n`) — prioritized for code/JSON, and second choice for prose
        line_idx = segment.rfind("\n")
        if prefer_line_breaks and line_idx != -1:
            return min_break + line_idx

        # 3. Sentence boundary (`. `, `! `, `? `)
        for punct in (". ", "! ", "? ", ".\n", ";\n"):
            p_idx = segment.rfind(punct)
            if p_idx != -1:
                return min_break + p_idx + 1

        if line_idx != -1:
            return min_break + line_idx

        # 4. Word/whitespace boundary
        space_idx = segment.rfind(" ")
        if space_idx != -1:
            return min_break + space_idx

        return hard_end

    @staticmethod
    def _align_overlap_start(content: str, candidate: int, limit: int) -> int:
        """Advance `candidate` to the start of a line or word so overlap never cuts mid-word."""
        if candidate <= 0 or candidate >= limit:
            return candidate
        # Prefer a newline near candidate if within 40 chars
        nl = content.find("\n", candidate, min(limit, candidate + 40))
        if nl != -1 and nl + 1 < limit:
            return nl + 1
        if not content[candidate - 1].isspace() and not content[candidate].isspace():
            sp = content.find(" ", candidate, limit)
            if sp != -1 and sp + 1 < limit:
                return sp + 1
        return candidate

    @staticmethod
    def _trim_whitespace_bounds(content: str, start: int, end: int) -> tuple[int, int]:
        while start < end and content[start].isspace():
            start += 1
        while end > start and content[end - 1].isspace():
            end -= 1
        return start, end

    @staticmethod
    def _derive_doc_id(content: str, title: str | None, filename: str | None) -> str:
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:10]
        prefix_src = filename or title or "doc"
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", prefix_src).strip("-").lower()[:32] or "doc"
        return f"{slug}-{digest}"

    @staticmethod
    def _make_chunk_id(
        doc_id: str, chunk_index: int, char_start: int, char_end: int, text: str
    ) -> str:
        fingerprint = hashlib.sha1(
            f"{doc_id}:{char_start}:{char_end}:{text}".encode("utf-8")
        ).hexdigest()[:8]
        return f"{doc_id}::c{chunk_index:04d}-{fingerprint}"
