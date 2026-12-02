# Python Docling PDF Ingestion Worker

Decoupled ingestion CLI that parses PDFs with **IBM Docling** (preserving tables, reading order, headings, and page numbers), builds **Parent-Child Contextual Chunks**, computes **Dense (`BAAI/bge-m3`) + Sparse (`BM25-TF`)** vectors, and performs idempotent **Qdrant** upserts.

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
pip install -r ingest/requirements.txt
```

Ensure `.env.local` (or `.env`) in the project root has `QDRANT_URL` and `QDRANT_API_KEY` configured.

## Commands

```bash
# Index a single PDF
python -m ingest.cli index ./data/pdfs/handbook.pdf

# Index all PDFs in a folder (skips already-hashed duplicates)
python -m ingest.cli index ./data/pdfs

# Force re-index an updated PDF
python -m ingest.cli index ./data/pdfs/handbook.pdf --force

# List indexed PDFs
python -m ingest.cli list

# Delete a document by SHA-256 doc_id
python -m ingest.cli delete <doc_id>
```
