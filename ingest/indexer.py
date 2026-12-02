from __future__ import annotations

import hashlib
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    Modifier,
    PayloadSchemaType,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from .chunker import ChildChunk, build_parent_child_chunks
from .config import IngestConfig
from .embedder import DenseEmbedder, compute_sparse_vector
from .parser import parse_pdf_with_docling


def compute_file_sha256(file_path: Path) -> str:
    """Computes deterministic SHA-256 content hash for deduplication."""
    h = hashlib.sha256()
    with file_path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


class QdrantIndexer:
    """Idempotent Qdrant indexer with Hybrid (Dense + Sparse IDF) collection schema."""

    def __init__(self, cfg: IngestConfig) -> None:
        if not cfg.qdrant_url:
            raise ValueError("QDRANT_URL is required in .env or .env.local")
        self.cfg = cfg
        self.client = QdrantClient(
            url=cfg.qdrant_url,
            api_key=cfg.qdrant_api_key or None,
            timeout=30.0,
        )
        self.embedder = DenseEmbedder(cfg)

    def ensure_collection(self) -> None:
        """Creates the hybrid collection and doc_id payload index if missing."""
        name = self.cfg.qdrant_collection
        if not self.client.collection_exists(name):
            self.client.create_collection(
                collection_name=name,
                vectors_config={
                    "dense": VectorParams(
                        size=self.cfg.embedding_dim,
                        distance=Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "lexical": SparseVectorParams(
                        index=SparseIndexParams(on_disk=False),
                        modifier=Modifier.IDF,
                    )
                },
            )

        # Ensure keyword payload index on doc_id for fast filtering and deletion
        try:
            self.client.create_payload_index(
                collection_name=name,
                field_name="doc_id",
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass

    def doc_exists(self, doc_id: str) -> bool:
        count = self.client.count(
            collection_name=self.cfg.qdrant_collection,
            count_filter=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
            exact=True,
        ).count
        return count > 0

    def delete_document(self, doc_id: str) -> None:
        self.client.delete(
            collection_name=self.cfg.qdrant_collection,
            points_selector=Filter(
                must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))]
            ),
            wait=True,
        )

    def index_pdf(self, pdf_path: Path, force: bool = False) -> Dict[str, object]:
        """Parses, chunks, embeds, and idempotently indexes a single PDF file."""
        self.ensure_collection()
        doc_id = compute_file_sha256(pdf_path)

        if not force and self.doc_exists(doc_id):
            return {
                "doc_id": doc_id,
                "doc_name": pdf_path.name,
                "status": "skipped_duplicate",
                "chunks": 0,
            }

        if force:
            self.delete_document(doc_id)

        parsed = parse_pdf_with_docling(pdf_path)
        chunks: List[ChildChunk] = build_parent_child_chunks(
            parsed,
            doc_id=doc_id,
            child_tokens=self.cfg.child_tokens,
            child_overlap=self.cfg.child_overlap,
            parent_tokens=self.cfg.parent_tokens,
        )

        if not chunks:
            return {
                "doc_id": doc_id,
                "doc_name": pdf_path.name,
                "status": "empty_document",
                "chunks": 0,
            }

        texts = [c.child_text for c in chunks]
        dense_vectors = self.embedder.embed_batch(texts)
        indexed_at = datetime.now(timezone.utc).isoformat()

        points: List[PointStruct] = []
        for chunk, dense_vec in zip(chunks, dense_vectors):
            sparse_indices, sparse_values = compute_sparse_vector(chunk.child_text)
            points.append(
                PointStruct(
                    id=chunk.point_id,
                    vector={
                        "dense": dense_vec,
                        "lexical": SparseVector(
                            indices=sparse_indices,
                            values=sparse_values,
                        ),
                    },
                    payload={
                        "doc_id": chunk.doc_id,
                        "doc_name": chunk.doc_name,
                        "parent_id": chunk.parent_id,
                        "chunk_index": chunk.chunk_index,
                        "page_start": chunk.page_start,
                        "page_end": chunk.page_end,
                        "section_path": chunk.section_path,
                        "child_text": chunk.child_text,
                        "parent_text": chunk.parent_text,
                        "indexed_at": indexed_at,
                    },
                )
            )

        # Upsert in resilient batches with retry
        batch_size = 64
        for i in range(0, len(points), batch_size):
            batch = points[i : i + batch_size]
            self._upsert_with_retry(batch)

        return {
            "doc_id": doc_id,
            "doc_name": pdf_path.name,
            "status": "indexed",
            "chunks": len(points),
        }

    def _upsert_with_retry(self, batch: List[PointStruct], attempts: int = 3) -> None:
        last_err: Exception | None = None
        for attempt in range(attempts):
            try:
                self.client.upsert(
                    collection_name=self.cfg.qdrant_collection,
                    points=batch,
                    wait=True,
                )
                return
            except Exception as err:
                last_err = err
                if attempt < attempts - 1:
                    time.sleep(0.5 * (2**attempt))
        if last_err:
            raise last_err

    def list_documents(self) -> List[Dict[str, object]]:
        self.ensure_collection()
        docs: Dict[str, Dict[str, object]] = {}
        offset = None

        while True:
            points, next_offset = self.client.scroll(
                collection_name=self.cfg.qdrant_collection,
                limit=250,
                offset=offset,
                with_payload=["doc_id", "doc_name", "indexed_at"],
                with_vectors=False,
            )
            for pt in points:
                p = pt.payload or {}
                doc_id = p.get("doc_id")
                if not doc_id:
                    continue
                if doc_id in docs:
                    docs[doc_id]["chunks"] = int(docs[doc_id]["chunks"]) + 1
                else:
                    docs[doc_id] = {
                        "doc_id": doc_id,
                        "doc_name": p.get("doc_name", "unknown.pdf"),
                        "indexed_at": p.get("indexed_at", ""),
                        "chunks": 1,
                    }
            if next_offset is None:
                break
            offset = next_offset

        return list(docs.values())
