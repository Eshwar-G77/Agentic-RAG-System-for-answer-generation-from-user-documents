import { QdrantClient } from "@qdrant/js-client-rest";
import { getEnv } from "./env";
import {
  computeSparseVector,
  embedQueryDense,
  rerankCandidates,
} from "./embeddings";

export interface ChunkPayload {
  doc_id: string;
  doc_name: string;
  parent_id: string;
  chunk_index: number;
  page_start: number;
  page_end: number;
  section_path: string;
  child_text: string;
  parent_text: string;
  indexed_at: string;
}

export interface RetrievedContext {
  pointId: string;
  parentId: string;
  docId: string;
  docName: string;
  sectionPath: string;
  pageStart: number;
  pageEnd: number;
  childText: string;
  parentText: string;
  rrfScore: number;
  rerankScore: number;
}

export interface DocumentSummary {
  docId: string;
  docName: string;
  chunkCount: number;
  indexedAt: string;
}

let cachedClient: QdrantClient | null = null;

export function getQdrantClient(): QdrantClient {
  if (cachedClient) return cachedClient;
  const env = getEnv();
  if (!env.QDRANT_URL) {
    throw new Error("QDRANT_URL is not configured.");
  }
  cachedClient = new QdrantClient({
    url: env.QDRANT_URL,
    apiKey: env.QDRANT_API_KEY || undefined,
  });
  return cachedClient;
}

/**
 * Executes Dense + Sparse Hybrid Search with RRF fusion, Cross-Encoder Reranking,
 * and Parent-Child deduplication.
 */
export async function hybridRetrieve(
  query: string,
  options?: { docIds?: string[]; topK?: number }
): Promise<{
  contexts: RetrievedContext[];
  rerankDegraded: boolean;
}> {
  const env = getEnv();
  const client = getQdrantClient();

  const existsRes = await client.collectionExists(env.QDRANT_COLLECTION);
  if (!existsRes.exists) {
    return { contexts: [], rerankDegraded: false };
  }

  const [denseVector, sparseVector] = await Promise.all([
    embedQueryDense(query),
    Promise.resolve(computeSparseVector(query)),
  ]);

  const filter =
    options?.docIds && options.docIds.length > 0
      ? {
          must: [
            {
              key: "doc_id",
              match: { any: options.docIds },
            },
          ],
        }
      : undefined;

  const prefetchLimit = env.RAG_TOP_K_PREFETCH;
  const hasSparse = sparseVector.indices.length > 0;

  const response = await client.query(env.QDRANT_COLLECTION, {
    prefetch: hasSparse
      ? [
          {
            query: denseVector,
            using: "dense",
            limit: prefetchLimit,
            filter,
          },
          {
            query: {
              indices: sparseVector.indices,
              values: sparseVector.values,
            },
            using: "lexical",
            limit: prefetchLimit,
            filter,
          },
        ]
      : [
          {
            query: denseVector,
            using: "dense",
            limit: prefetchLimit,
            filter,
          },
        ],
    query: { fusion: "rrf" },
    limit: prefetchLimit,
    with_payload: true,
  });

  const rawPoints = response.points ?? [];
  if (rawPoints.length === 0) {
    return { contexts: [], rerankDegraded: false };
  }

  const parsedMap = new Map<
    string,
    { payload: ChunkPayload; rrfScore: number }
  >();
  for (const pt of rawPoints) {
    const id = String(pt.id);
    const payload = pt.payload as unknown as ChunkPayload | undefined;
    if (!payload?.parent_text || !payload?.child_text) continue;
    parsedMap.set(id, { payload, rrfScore: pt.score ?? 0 });
  }

  const candidates = Array.from(parsedMap.entries()).map(([id, data]) => ({
    id,
    text: data.payload.child_text,
    rrfScore: data.rrfScore,
  }));

  const { results: reranked, degraded } = await rerankCandidates(
    query,
    candidates
  );

  // Deduplicate by parent_id so the LLM receives rich, non-redundant parent sections
  const seenParents = new Set<string>();
  const finalContexts: RetrievedContext[] = [];
  const limit = options?.topK ?? env.RAG_TOP_K_FINAL;
  const threshold = degraded ? 0.25 : env.RERANKER_THRESHOLD;

  for (const item of reranked) {
    if (item.score < threshold) continue;
    const entry = parsedMap.get(item.id);
    if (!entry) continue;
    const { payload, rrfScore } = entry;
    if (seenParents.has(payload.parent_id)) continue;

    seenParents.add(payload.parent_id);
    finalContexts.push({
      pointId: item.id,
      parentId: payload.parent_id,
      docId: payload.doc_id,
      docName: payload.doc_name,
      sectionPath: payload.section_path || "Document",
      pageStart: payload.page_start ?? 1,
      pageEnd: payload.page_end ?? payload.page_start ?? 1,
      childText: payload.child_text,
      parentText: payload.parent_text,
      rrfScore,
      rerankScore: item.score,
    });

    if (finalContexts.length >= limit) break;
  }

  return { contexts: finalContexts, rerankDegraded: degraded };
}

/**
 * Lists indexed PDF documents by scanning Qdrant point metadata.
 */
export async function listIndexedDocuments(): Promise<DocumentSummary[]> {
  const env = getEnv();
  const client = getQdrantClient();
  const existsRes = await client.collectionExists(env.QDRANT_COLLECTION);
  if (!existsRes.exists) {
    return [];
  }
  const docs = new Map<string, DocumentSummary>();
  let offset: string | number | Record<string, unknown> | undefined = undefined;

  for (let page = 0; page < 20; page++) {
    const res = await client.scroll(env.QDRANT_COLLECTION, {
      limit: 250,
      offset,
      with_payload: ["doc_id", "doc_name", "indexed_at"],
      with_vector: false,
    });

    for (const pt of res.points) {
      const p = pt.payload as
        | { doc_id?: string; doc_name?: string; indexed_at?: string }
        | undefined;
      if (!p?.doc_id) continue;
      const existing = docs.get(p.doc_id);
      if (existing) {
        existing.chunkCount += 1;
      } else {
        docs.set(p.doc_id, {
          docId: p.doc_id,
          docName: p.doc_name ?? "unknown.pdf",
          chunkCount: 1,
          indexedAt: p.indexed_at ?? "",
        });
      }
    }

    if (!res.next_page_offset) break;
    offset = res.next_page_offset as string | number | Record<string, unknown>;
  }

  return Array.from(docs.values()).sort((a, b) =>
    b.indexedAt.localeCompare(a.indexedAt)
  );
}

/**
 * Deletes all vector chunks belonging to a given doc_id.
 */
export async function deleteDocumentById(docId: string): Promise<void> {
  const env = getEnv();
  const client = getQdrantClient();
  await client.delete(env.QDRANT_COLLECTION, {
    wait: true,
    filter: {
      must: [{ key: "doc_id", match: { value: docId } }],
    },
  });
}

/**
 * Health check for Qdrant connectivity and collection status.
 */
export async function checkQdrantHealth(): Promise<{
  configured: boolean;
  healthy: boolean;
  collectionExists?: boolean;
  pointsCount?: number;
  error?: string;
}> {
  const env = getEnv();
  if (!env.QDRANT_URL) {
    return { configured: false, healthy: false };
  }
  try {
    const client = getQdrantClient();
    await client.getCollections();
    const existsRes = await client.collectionExists(env.QDRANT_COLLECTION);
    if (!existsRes.exists) {
      return {
        configured: true,
        healthy: true,
        collectionExists: false,
        pointsCount: 0,
      };
    }
    const info = await client.getCollection(env.QDRANT_COLLECTION);
    return {
      configured: true,
      healthy: true,
      collectionExists: true,
      pointsCount: info.points_count ?? 0,
    };
  } catch (err) {
    return {
      configured: true,
      healthy: false,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}
