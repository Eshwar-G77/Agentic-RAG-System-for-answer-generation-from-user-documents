from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional outside venv
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False


@dataclass(frozen=True)
class IngestConfig:
    qdrant_url: str
    qdrant_api_key: str
    qdrant_collection: str
    embedding_backend: str
    embedding_model: str
    embedding_dim: int
    hf_api_token: str
    cloudflare_account_id: str
    cloudflare_api_token: str
    ollama_base_url: str
    child_tokens: int
    child_overlap: int
    parent_tokens: int


def load_config() -> IngestConfig:
    """Loads configuration from .env.local / .env with safe defaults."""
    root = Path(__file__).resolve().parent.parent
    load_dotenv(root / ".env.local", override=False)
    load_dotenv(root / ".env", override=False)

    return IngestConfig(
        qdrant_url=os.getenv("QDRANT_URL", "").strip(),
        qdrant_api_key=os.getenv("QDRANT_API_KEY", "").strip(),
        qdrant_collection=os.getenv("QDRANT_COLLECTION", "rag_documents").strip(),
        embedding_backend=os.getenv("INGEST_EMBEDDING_BACKEND", "cloudflare").strip().lower(),
        embedding_model=os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3").strip(),
        embedding_dim=int(os.getenv("EMBEDDING_DIM", "1024")),
        hf_api_token=os.getenv("HF_API_TOKEN", "").strip(),
        cloudflare_account_id=os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip(),
        cloudflare_api_token=os.getenv("CLOUDFLARE_API_TOKEN", "").strip(),
        ollama_base_url=os.getenv("OLLAMA_BASE_URL", "").strip(),
        child_tokens=int(os.getenv("INGEST_CHILD_TOKENS", "300")),
        child_overlap=int(os.getenv("INGEST_CHILD_OVERLAP", "45")),
        parent_tokens=int(os.getenv("INGEST_PARENT_TOKENS", "1200")),
    )
