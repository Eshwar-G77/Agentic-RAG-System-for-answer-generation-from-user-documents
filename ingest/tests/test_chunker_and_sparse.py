from __future__ import annotations

import math

from ingest.chunker import build_parent_child_chunks
from ingest.embedder import compute_sparse_vector, fnv1a_32
from ingest.parser import ParsedBlock, ParsedDocument


def test_parent_child_chunker_keeps_tables_atomic_and_adds_context():
    table_md = "| Plan | Price |\n| --- | --- |\n| Free | $0 |\n| Pro | $20 |"
    doc = ParsedDocument(
        doc_name="pricing.pdf",
        blocks=[
            ParsedBlock(text="# Pricing", page_no=1, section_path="Pricing"),
            ParsedBlock(
                text="All tiers include hybrid vector retrieval.",
                page_no=1,
                section_path="Pricing",
            ),
            ParsedBlock(
                text=table_md,
                page_no=2,
                section_path="Pricing",
                is_table=True,
            ),
        ],
    )

    chunks = build_parent_child_chunks(
        doc,
        doc_id="abc123",
        child_tokens=20,
        child_overlap=5,
        parent_tokens=500,
    )

    assert len(chunks) >= 2
    assert any(table_md in c.child_text for c in chunks)
    assert all(c.child_text.startswith("[Document: pricing.pdf | Section: Pricing") for c in chunks)
    # Deterministic IDs
    chunks_again = build_parent_child_chunks(
        doc,
        doc_id="abc123",
        child_tokens=20,
        child_overlap=5,
        parent_tokens=500,
    )
    assert [c.point_id for c in chunks] == [c.point_id for c in chunks_again]


def test_sparse_vector_weights_and_sorting():
    indices, values = compute_sparse_vector("The policy for the sick leave policy")
    assert indices == sorted(indices)
    idx = fnv1a_32("policy")
    assert idx in indices
    pos = indices.index(idx)
    assert math.isclose(values[pos], 1.0 + math.log(2.0), rel_tol=1e-6)
