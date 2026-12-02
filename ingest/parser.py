from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List


@dataclass
class ParsedBlock:
    """Atomic layout block extracted from a PDF (paragraph, heading, or intact table)."""

    text: str
    page_no: int
    section_path: str
    is_table: bool = False


@dataclass
class ParsedDocument:
    """Structured representation of a parsed PDF document."""

    doc_name: str
    blocks: List[ParsedBlock] = field(default_factory=list)


def parse_pdf_with_docling(pdf_path: Path) -> ParsedDocument:
    """
    Parses a PDF using IBM Docling, preserving reading order, section heading hierarchy,
    page provenance, and intact Markdown tables.
    """
    from docling.document_converter import DocumentConverter

    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    doc = result.document

    blocks: List[ParsedBlock] = []
    heading_stack: List[str] = []

    for item, level in doc.iterate_items():
        label = str(getattr(item, "label", "")).lower()
        prov = getattr(item, "prov", None) or []
        page_no = int(getattr(prov[0], "page_no", 1)) if prov else 1

        # Tables are exported cleanly as Markdown to keep rows/headers atomic
        if "table" in label and hasattr(item, "export_to_markdown"):
            table_md = item.export_to_markdown(doc=doc).strip()
            if table_md:
                section_path = " > ".join(heading_stack) if heading_stack else "Document"
                blocks.append(
                    ParsedBlock(
                        text=table_md,
                        page_no=page_no,
                        section_path=section_path,
                        is_table=True,
                    )
                )
            continue

        raw_text = (getattr(item, "text", None) or "").strip()
        if not raw_text:
            continue

        if "header" in label or "title" in label:
            depth = max(1, min(int(level) if isinstance(level, int) else 1, 4))
            heading_stack = heading_stack[: depth - 1]
            heading_stack.append(raw_text)
            section_path = " > ".join(heading_stack)
            blocks.append(
                ParsedBlock(
                    text=f"{'#' * depth} {raw_text}",
                    page_no=page_no,
                    section_path=section_path,
                    is_table=False,
                )
            )
            continue

        section_path = " > ".join(heading_stack) if heading_stack else "Document"
        blocks.append(
            ParsedBlock(
                text=raw_text,
                page_no=page_no,
                section_path=section_path,
                is_table=False,
            )
        )

    # Fallback: if iterate_items yielded nothing, export full markdown as a single block
    if not blocks:
        full_md = doc.export_to_markdown().strip()
        if full_md:
            blocks.append(
                ParsedBlock(
                    text=full_md,
                    page_no=1,
                    section_path="Document",
                    is_table=False,
                )
            )

    return ParsedDocument(doc_name=pdf_path.name, blocks=blocks)
