import { getEnv } from "./env";

export interface SparseVector {
  indices: number[];
  values: number[];
}

export interface RerankCandidate {
  id: string;
  text: string;
  rrfScore: number;
}

export interface RerankResult {
  id: string;
  score: number;
}

const SPARSE_MODULO = 1_048_576; // 2^20 deterministic hash space (must match ingest/embedder.py)

const STOPWORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "if", "in",
  "into", "is", "it", "no", "not", "of", "on", "or", "such", "that", "the",
  "their", "then", "there", "these", "they", "this", "to", "was", "will", "with",
]);

/**
 * FNV-1a 32-bit unsigned hash (deterministic across TypeScript & Python).
 */
export function fnv1a32(token: string): number {
  let hash = 0x811c9dc5;
  for (let i = 0; i < token.length; i++) {
    hash ^= token.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash % SPARSE_MODULO;
}

/**
 * Generates a deterministic sparse lexical vector compatible with Qdrant IDF modifier.
 * Matches Python `ingest/embedder.py:compute_sparse_vector` 1-for-1.
 */
export function computeSparseVector(text: string): SparseVector {
  const matches = text.toLowerCase().match(/[a-z0-9]+/g) ?? [];
  const counts = new Map<number, number>();

  for (const token of matches) {
    if (token.length < 2 || STOPWORDS.has(token)) continue;
    const idx = fnv1a32(token);
    counts.set(idx, (counts.get(idx) ?? 0) + 1);
  }

  const entries = Array.from(counts.entries()).sort((a, b) => a[0] - b[0]);
  return {
    indices: entries.map(([idx]) => idx),
    values: entries.map(([, tf]) => 1 + Math.log(tf)),
  };
}

function l2Normalize(vec: number[]): number[] {
  let norm = 0;
  for (const v of vec) norm += v * v;
  const denom = Math.sqrt(norm);
  if (denom === 0) return vec;
  return vec.map((v) => v / denom);
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Computes a normalized dense embedding vector for a query using the configured open-source provider.
 */
export async function embedQueryDense(text: string): Promise<number[]> {
  const env = getEnv();
  const provider = env.EMBEDDING_PROVIDER;

  if (provider === "cloudflare") {
    if (!env.CLOUDFLARE_ACCOUNT_ID || !env.CLOUDFLARE_API_TOKEN) {
      throw new Error(
        "EMBEDDING_PROVIDER=cloudflare requires CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN."
      );
    }
    const cfModel = env.EMBEDDING_MODEL.startsWith("@cf/")
      ? env.EMBEDDING_MODEL
      : `@cf/baai/bge-m3`;
    const res = await fetchWithTimeout(
      `https://api.cloudflare.com/client/v4/accounts/${env.CLOUDFLARE_ACCOUNT_ID}/ai/run/${cfModel}`,
      {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${env.CLOUDFLARE_API_TOKEN}`,
        },
        body: JSON.stringify({ text: [text] }),
      },
      10_000
    );
    if (!res.ok) {
      throw new Error(`Cloudflare embedding error (${res.status}): ${await res.text()}`);
    }
    const json = (await res.json()) as { result?: { data?: number[][] } };
    const vec = json.result?.data?.[0];
    if (!vec?.length) throw new Error("Cloudflare returned empty embedding.");
    return l2Normalize(vec);
  }

  if (provider === "ollama") {
    if (!env.OLLAMA_BASE_URL) {
      throw new Error("EMBEDDING_PROVIDER=ollama requires OLLAMA_BASE_URL.");
    }
    const base = env.OLLAMA_BASE_URL.replace(/\/+$/, "");
    const res = await fetchWithTimeout(
      `${base}/api/embeddings`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ model: env.EMBEDDING_MODEL, prompt: text }),
      },
      10_000
    );
    if (!res.ok) {
      throw new Error(`Ollama embedding error (${res.status}): ${await res.text()}`);
    }
    const json = (await res.json()) as { embedding?: number[] };
    if (!json.embedding?.length) throw new Error("Ollama returned empty embedding.");
    return l2Normalize(json.embedding);
  }

  // Default: Hugging Face Inference Router
  if (!env.HF_API_TOKEN) {
    throw new Error(
      "EMBEDDING_PROVIDER=huggingface requires HF_API_TOKEN (free Hugging Face token)."
    );
  }
  const url = `https://router.huggingface.co/hf-inference/models/${env.EMBEDDING_MODEL}/pipeline/feature-extraction`;
  const res = await fetchWithTimeout(
    url,
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${env.HF_API_TOKEN}`,
      },
      body: JSON.stringify({ inputs: text, truncate: true }),
    },
    12_000
  );
  if (!res.ok) {
    throw new Error(`HF embedding error (${res.status}): ${await res.text()}`);
  }
  const raw = (await res.json()) as number[] | number[][];
  const vec = Array.isArray(raw[0]) ? (raw[0] as number[]) : (raw as number[]);
  if (!vec?.length) throw new Error("Hugging Face returned empty embedding.");
  return l2Normalize(vec);
}

/**
 * Reranks candidate chunks using Cloudflare Workers AI (@cf/baai/bge-reranker-base)
 * or Hugging Face Inference Router (BAAI/bge-reranker-v2-m3).
 * Falls back gracefully to normalized RRF scores if reranker is disabled or unavailable.
 */
export async function rerankCandidates(
  query: string,
  candidates: RerankCandidate[]
): Promise<{ results: RerankResult[]; degraded: boolean }> {
  if (candidates.length === 0) {
    return { results: [], degraded: false };
  }

  const env = getEnv();
  const subset = candidates.slice(0, 12);

  if (env.RERANKER_PROVIDER === "none") {
    return { results: fallbackScores(candidates), degraded: false };
  }

  if (env.RERANKER_PROVIDER === "cloudflare") {
    if (!env.CLOUDFLARE_ACCOUNT_ID || !env.CLOUDFLARE_API_TOKEN) {
      return { results: fallbackScores(candidates), degraded: true };
    }
    try {
      const cfModel = env.RERANKER_MODEL.startsWith("@cf/")
        ? env.RERANKER_MODEL
        : "@cf/baai/bge-reranker-base";
      const res = await fetchWithTimeout(
        `https://api.cloudflare.com/client/v4/accounts/${env.CLOUDFLARE_ACCOUNT_ID}/ai/run/${cfModel}`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${env.CLOUDFLARE_API_TOKEN}`,
          },
          body: JSON.stringify({
            query,
            contexts: subset.map((c) => ({ text: c.text.slice(0, 1500) })),
          }),
        },
        6_000
      );

      if (!res.ok) {
        throw new Error(`Cloudflare reranker HTTP ${res.status}`);
      }
      const json = (await res.json()) as {
        result?: { response?: Array<{ id?: number; score?: number }> };
      };
      const items = json.result?.response ?? [];
      if (items.length === 0) {
        throw new Error("Cloudflare reranker returned empty response");
      }

      const scored: RerankResult[] = items
        .filter(
          (item): item is { id: number; score: number } =>
            typeof item.id === "number" &&
            typeof item.score === "number" &&
            item.id >= 0 &&
            item.id < subset.length
        )
        .map((item) => ({ id: subset[item.id].id, score: item.score }))
        .sort((a, b) => b.score - a.score);

      return { results: scored, degraded: false };
    } catch {
      return { results: fallbackScores(candidates), degraded: true };
    }
  }

  if (!env.HF_API_TOKEN) {
    return { results: fallbackScores(candidates), degraded: true };
  }

  try {
    const url = `https://router.huggingface.co/hf-inference/models/${env.RERANKER_MODEL}`;
    const scored = await Promise.all(
      subset.map(async (c): Promise<RerankResult> => {
        const res = await fetchWithTimeout(
          url,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              Authorization: `Bearer ${env.HF_API_TOKEN}`,
            },
            body: JSON.stringify({
              inputs: {
                text: query,
                text_pair: c.text.slice(0, 1500),
              },
            }),
          },
          4_000
        );

        if (!res.ok) {
          throw new Error(`Reranker HTTP ${res.status}`);
        }
        const json = (await res.json()) as
          | Array<{ label?: string; score?: number }>
          | Array<Array<{ label?: string; score?: number }>>;
        const flat = Array.isArray(json[0])
          ? (json[0] as Array<{ label?: string; score?: number }>)
          : (json as Array<{ label?: string; score?: number }>);
        const topScore = flat[0]?.score ?? 0;
        return { id: c.id, score: topScore };
      })
    );

    scored.sort((a, b) => b.score - a.score);
    return { results: scored, degraded: false };
  } catch {
    return {
      results: fallbackScores(candidates),
      degraded: true,
    };
  }
}

function fallbackScores(candidates: RerankCandidate[]): RerankResult[] {
  const maxRrf = Math.max(...candidates.map((c) => c.rrfScore), 0.0001);
  return candidates
    .map((c) => ({
      id: c.id,
      score: Math.min(1, c.rrfScore / maxRrf),
    }))
    .sort((a, b) => b.score - a.score);
}
