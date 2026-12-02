from __future__ import annotations

import math
import re
from typing import Dict, List, Tuple

from .config import IngestConfig

SPARSE_MODULO = 1_048_576  # 2^20 deterministic hash space (matches src/lib/embeddings.ts)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
    "into", "is", "it", "no", "not", "of", "on", "or", "such", "that", "the",
    "their", "then", "there", "these", "they", "this", "to", "was", "will", "with",
}


def fnv1a_32(token: str) -> int:
    """FNV-1a 32-bit unsigned hash matching TypeScript src/lib/embeddings.ts."""
    h = 0x811C9DC5
    for ch in token:
        h ^= ord(ch)
        h = (h * 0x01000193) & 0xFFFFFFFF
    return h % SPARSE_MODULO


def compute_sparse_vector(text: str) -> Tuple[List[int], List[float]]:
    """Generates deterministic BM25-compatible TF sparse vector matching TypeScript."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    counts: Dict[int, int] = {}

    for token in tokens:
        if len(token) < 2 or token in STOPWORDS:
            continue
        idx = fnv1a_32(token)
        counts[idx] = counts.get(idx, 0) + 1

    sorted_entries = sorted(counts.items(), key=lambda x: x[0])
    indices = [idx for idx, _ in sorted_entries]
    values = [1.0 + math.log(tf) for _, tf in sorted_entries]
    return indices, values


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm == 0.0:
        return vec
    return [v / norm for v in vec]


class DenseEmbedder:
    """Produces normalized 1024-dim BAAI/bge-m3 embeddings locally or via free API."""

    def __init__(self, cfg: IngestConfig) -> None:
        self.cfg = cfg
        self._local_model = None

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        backend = self.cfg.embedding_backend
        if backend == "local":
            return self._embed_local(texts)
        if backend == "huggingface":
            return self._embed_huggingface(texts)
        if backend == "cloudflare":
            return self._embed_cloudflare(texts)
        if backend == "ollama":
            return self._embed_ollama(texts)
        raise ValueError(f"Unsupported INGEST_EMBEDDING_BACKEND: {backend}")

    def _embed_local(self, texts: List[str]) -> List[List[float]]:
        if self._local_model is None:
            from fastembed import TextEmbedding

            self._local_model = TextEmbedding(model_name=self.cfg.embedding_model)

        embeddings = list(self._local_model.embed(texts))
        return [_l2_normalize(list(map(float, vec))) for vec in embeddings]

    def _embed_huggingface(self, texts: List[str]) -> List[List[float]]:
        import httpx

        if not self.cfg.hf_api_token:
            raise ValueError("HF_API_TOKEN is required when INGEST_EMBEDDING_BACKEND=huggingface")
        url = f"https://router.huggingface.co/hf-inference/models/{self.cfg.embedding_model}/pipeline/feature-extraction"
        headers = {"Authorization": f"Bearer {self.cfg.hf_api_token}"}

        results: List[List[float]] = []
        with httpx.Client(timeout=30.0) as client:
            for i in range(0, len(texts), 16):
                batch = texts[i : i + 16]
                resp = client.post(url, headers=headers, json={"inputs": batch, "truncate": True})
                resp.raise_for_status()
                raw = resp.json()
                for vec in raw:
                    results.append(_l2_normalize([float(x) for x in vec]))
        return results

    def _embed_cloudflare(self, texts: List[str]) -> List[List[float]]:
        import httpx

        if not self.cfg.cloudflare_account_id or not self.cfg.cloudflare_api_token:
            raise ValueError("Cloudflare credentials required when INGEST_EMBEDDING_BACKEND=cloudflare")
        model = (
            self.cfg.embedding_model
            if self.cfg.embedding_model.startswith("@cf/")
            else "@cf/baai/bge-m3"
        )
        url = f"https://api.cloudflare.com/client/v4/accounts/{self.cfg.cloudflare_account_id}/ai/run/{model}"
        headers = {"Authorization": f"Bearer {self.cfg.cloudflare_api_token}"}

        results: List[List[float]] = []
        with httpx.Client(timeout=30.0) as client:
            for i in range(0, len(texts), 16):
                batch = texts[i : i + 16]
                resp = client.post(url, headers=headers, json={"text": batch})
                resp.raise_for_status()
                data = resp.json().get("result", {}).get("data", [])
                for vec in data:
                    results.append(_l2_normalize([float(x) for x in vec]))
        return results

    def _embed_ollama(self, texts: List[str]) -> List[List[float]]:
        import httpx

        if not self.cfg.ollama_base_url:
            raise ValueError("OLLAMA_BASE_URL required when INGEST_EMBEDDING_BACKEND=ollama")
        base = self.cfg.ollama_base_url.rstrip("/")
        results: List[List[float]] = []
        with httpx.Client(timeout=30.0) as client:
            for text in texts:
                resp = client.post(
                    f"{base}/api/embeddings",
                    json={"model": self.cfg.embedding_model, "prompt": text},
                )
                resp.raise_for_status()
                vec = resp.json()["embedding"]
                results.append(_l2_normalize([float(x) for x in vec]))
        return results
