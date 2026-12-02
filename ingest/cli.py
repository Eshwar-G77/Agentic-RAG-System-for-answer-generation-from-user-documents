from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

from .config import load_config
from .indexer import QdrantIndexer


def collect_pdfs(target: Path) -> List[Path]:
    if target.is_file():
        if target.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: {target}")
        return [target]
    if target.is_dir():
        return sorted(p for p in target.rglob("*.pdf") if p.is_file())
    raise FileNotFoundError(f"Path not found: {target}")


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ingest.cli",
        description="Docling PDF ingestion CLI for Agentic RAG (Qdrant Hybrid Index)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="Parse and index a PDF file or directory of PDFs")
    p_index.add_argument("path", type=Path, help="Path to PDF file or directory")
    p_index.add_argument(
        "--force",
        action="store_true",
        help="Re-index even if SHA-256 hash already exists in Qdrant",
    )

    sub.add_parser("list", help="List indexed PDFs in Qdrant")

    p_del = sub.add_parser("delete", help="Delete an indexed PDF by doc_id")
    p_del.add_argument("doc_id", type=str, help="SHA-256 doc_id to remove")

    args = parser.parse_args()
    cfg = load_config()
    indexer = QdrantIndexer(cfg)

    if args.command == "index":
        pdfs = collect_pdfs(args.path)
        if not pdfs:
            print("No PDF files found.", file=sys.stderr)
            return 1
        results = []
        for pdf in pdfs:
            print(f"[ingest] Processing {pdf.name}...", flush=True)
            res = indexer.index_pdf(pdf, force=args.force)
            results.append(res)
            print(f"  -> {res['status']} ({res['chunks']} chunks)", flush=True)
        print(json.dumps(results, indent=2))
        return 0

    if args.command == "list":
        docs = indexer.list_documents()
        print(json.dumps(docs, indent=2))
        return 0

    if args.command == "delete":
        indexer.delete_document(args.doc_id)
        print(json.dumps({"deleted": True, "doc_id": args.doc_id}))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
