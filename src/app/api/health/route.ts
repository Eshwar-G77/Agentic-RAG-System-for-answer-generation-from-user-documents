import { NextResponse } from "next/server";
import { checkRedisHealth } from "@/lib/circuit-breaker";
import { getEnv } from "@/lib/env";
import { getConfiguredProviders } from "@/lib/llm-router";
import { checkQdrantHealth } from "@/lib/qdrant";

export const dynamic = "force-dynamic";

export async function GET() {
  const env = getEnv();
  const [qdrant, redis] = await Promise.all([
    checkQdrantHealth(),
    checkRedisHealth(),
  ]);
  const llmProviders = getConfiguredProviders().map((p) => ({
    id: p.id,
    model: p.model,
  }));

  const healthy =
    qdrant.healthy && llmProviders.length > 0;

  return NextResponse.json(
    {
      status: healthy ? "ok" : "degraded",
      timestamp: new Date().toISOString(),
      components: {
        qdrant,
        redis,
        llmProviders,
        embeddings: {
          provider: env.EMBEDDING_PROVIDER,
          model: env.EMBEDDING_MODEL,
          configured:
            env.EMBEDDING_PROVIDER === "huggingface"
              ? Boolean(env.HF_API_TOKEN)
              : env.EMBEDDING_PROVIDER === "cloudflare"
                ? Boolean(env.CLOUDFLARE_ACCOUNT_ID && env.CLOUDFLARE_API_TOKEN)
                : Boolean(env.OLLAMA_BASE_URL),
        },
        reranker: {
          provider: env.RERANKER_PROVIDER,
          model: env.RERANKER_MODEL,
          threshold: env.RERANKER_THRESHOLD,
          configured:
            env.RERANKER_PROVIDER === "cloudflare"
              ? Boolean(env.CLOUDFLARE_ACCOUNT_ID && env.CLOUDFLARE_API_TOKEN)
              : env.RERANKER_PROVIDER === "huggingface"
                ? Boolean(env.HF_API_TOKEN)
                : true,
        },
      },
    },
    { status: 200 }
  );
}
