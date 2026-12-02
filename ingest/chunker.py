from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import List

from .parser import ParsedBlock, ParsedDocument

NAMESPACE_RAG = uuid.UUID("7a4e6b1a-9f88-4c52-8c0e-1f6f9b3a4d10")


@dataclass
class ChildChunk:
    """Indexable child chunk linked to a larger parent context window."""

    point_id: str
    parent_id: str
    doc_id: str
    doc_name: str
    chunk_index: int
    page_start: int
    page_end: int
    section_path: str
    child_text: str
    parent_text: str


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~4 chars per token)."""
    return max(1, (len(text) + 3) // 4)


def _split_oversized_text(text: str, max_chars: int, overlap_chars: int) -> List[str]:
    """Splits long prose on sentence/whitespace boundaries while preserving overlap."""
    if len(text) <= max_chars:
        return [text]

    parts: List[str] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(length, start + max_chars)
        if end < length:
            # Prefer breaking at newline or sentence boundary
            boundary = max(
                text.rfind("\n", start + max_chars // 2, end),
                text.rfind(". ", start + max_chars // 2, end),
                text.rfind(" ", start + max_chars // 2, end),
            )
            if boundary > start:
                end = boundary + 1

        piece = text[start:end].strip()
        if piece:
            parts.append(piece)

        if end >= length:
            break
        start = max(start + 1, end - overlap_chars)

    return parts


def build_parent_child_chunks(
    doc: ParsedDocument,
    doc_id: str,
    child_tokens: int = 300,
    child_overlap: int = 45,
    parent_tokens: int = 1200,
) -> List[ChildChunk]:
    """
    Implements 4-stage anti-hallucination chunking:
    1. Respects Docling layout blocks (keeping tables intact).
    2. Groups blocks into Parent chunks (~parent_tokens) aligned with section headings.
    3. Splits each Parent into focused Child chunks (~child_tokens with overlap).
    4. Prepends contextual metadata headers before embedding.
    """
    if not doc.blocks:
        return []

    parent_max_chars = parent_tokens * 4
    child_max_chars = child_tokens * 4
    overlap_chars = child_overlap * 4

    # Step 1: Group blocks into Parent windows
    parent_groups: List[List[ParsedBlock]] = []
    current_group: List[ParsedBlock] = []
    current_chars = 0
    current_top_section = doc.blocks[0].section_path.split(" > ")[0]

    for block in doc.blocks:
        block_len = len(block.text)
        top_section = block.section_path.split(" > ")[0]
        section_changed = top_section != current_top_section and current_chars > parent_max_chars // 3

        if current_group and (current_chars + block_len > parent_max_chars or section_changed):
            parent_groups.append(current_group)
            current_group = []
            current_chars = 0
            current_top_section = top_section

        current_group.append(block)
        current_chars += block_len + 2

    if current_group:
        parent_groups.append(current_group)

    # Step 2: Emit Child chunks linked to each Parent chunk
    all_children: List[ChildChunk] = []
    chunk_index = 0

    for p_idx, group in enumerate(parent_groups):
        parent_raw = "\n\n".join(b.text for b in group).strip()
        if not parent_raw:
            continue

        page_start = min(b.page_no for b in group)
        page_end = max(b.page_no for b in group)
        section_path = group[-1].section_path or group[0].section_path or "Document"
        parent_id = str(uuid.uuid5(NAMESPACE_RAG, f"{doc_id}:parent:{p_idx}"))

        page_label = (
            f"p.{page_start}" if page_start == page_end else f"pp.{page_start}-{page_end}"
        )
        header = (
            f"[Document: {doc.doc_name} | Section: {section_path} | Pages: {page_label}]"
        )
        contextual_parent = f"{header}\n{parent_raw}"

        # Build child segments keeping tables atomic
        child_segments: List[str] = []
        buf = ""

        for block in group:
            if block.is_table:
                if buf.strip():
                    child_segments.extend(
                        _split_oversized_text(buf.strip(), child_max_chars, overlap_chars)
                    )
                    buf = ""
                child_segments.append(block.text)
                continue

            if len(buf) + len(block.text) + 2 <= child_max_chars:
                buf = f"{buf}\n\n{block.text}" if buf else block.text
            else:
                if buf.strip():
                    child_segments.extend(
                        _split_oversized_text(buf.strip(), child_max_chars, overlap_chars)
                    )
                if len(block.text) > child_max_chars:
                    child_segments.extend(
                        _split_oversized_text(block.text, child_max_chars, overlap_chars)
                    )
                    buf = ""
                else:
                    buf = block.text

        if buf.strip():
            child_segments.extend(
                _split_oversized_text(buf.strip(), child_max_chars, overlap_chars)
            )

        for seg in child_segments:
            contextual_child = f"{header}\n{seg}"
            point_id = str(uuid.uuid5(NAMESPACE_RAG, f"{doc_id}:child:{chunk_index}"))
            all_children.append(
                ChildChunk(
                    point_id=point_id,
                    parent_id=parent_id,
                    doc_id=doc_id,
                    doc_name=doc.doc_name,
                    chunk_index=chunk_index,
                    page_start=page_start,
                    page_end=page_end,
                    section_path=section_path,
                    child_text=contextual_child,
                    parent_text=contextual_parent,
                )
            )
            chunk_index += 1

    return all_children
