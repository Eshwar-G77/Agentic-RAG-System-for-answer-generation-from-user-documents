import { z } from "zod";

const EnvSchema = z.object({
  QDRANT_URL: z.string().url().optional().or(z.literal("")),
  QDRANT_API_KEY: z.string().optional().default(""),
  QDRANT_COLLECTION: z.string().min(1).default("rag_documents"),

  GROQ_API_KEY: z.string().optional().default(""),
  GROQ_MODEL: z.string().default("qwen/qwen3.8-27b"),

  OPENROUTER_API_KEY: z.string().optional().default(""),
  OPENROUTER_MODEL: z.string().default("openrouter/free"),

  CLOUDFLARE_ACCOUNT_ID: z.string().optional().default(""),
  CLOUDFLARE_API_TOKEN: z.string().optional().default(""),
  CLOUDFLARE_MODEL: z
    .string()
    .default("@cf/meta/llama-3.3-70b-instruct-fp8-fast"),

  OLLAMA_BASE_URL: z.string().optional().default(""),
  OLLAMA_MODEL: z.string().default("qwen2.5:7b"),

  EMBEDDING_PROVIDER: z
    .enum(["cloudflare", "huggingface", "ollama"])
    .default("cloudflare"),
  EMBEDDING_MODEL: z.string().default("BAAI/bge-m3"),
  EMBEDDING_DIM: z.coerce.number().int().positive().default(1024),

  HF_API_TOKEN: z.string().optional().default(""),

  RERANKER_PROVIDER: z
    .enum(["cloudflare", "huggingface", "none"])
    .default("cloudflare"),
  RERANKER_MODEL: z.string().default("@cf/baai/bge-reranker-base"),
  RERANKER_THRESHOLD: z.coerce.number().min(0).max(1).default(0.35),

  UPSTASH_REDIS_REST_URL: z.string().optional().default(""),
  UPSTASH_REDIS_REST_TOKEN: z.string().optional().default(""),

  RAG_MAX_RETRIES: z.coerce.number().int().min(0).max(3).default(1),
  RAG_TOP_K_PREFETCH: z.coerce.number().int().min(5).max(50).default(20),
  RAG_TOP_K_FINAL: z.coerce.number().int().min(1).max(15).default(5),
  RAG_LLM_TEMPERATURE: z.coerce.number().min(0).max(1).default(0.1),
  RAG_TIMEOUT_MS: z.coerce.number().int().min(3000).max(55000).default(25000),
});

export type AppEnv = z.infer<typeof EnvSchema>;

let cachedEnv: AppEnv | null = null;

/**
 * Parses and caches environment variables with safe defaults for Vercel serverless.
 */
export function getEnv(): AppEnv {
  if (cachedEnv) return cachedEnv;
  const parsed = EnvSchema.safeParse(process.env);
  if (!parsed.success) {
    const details = parsed.error.issues
      .map((i) => `${i.path.join(".")}: ${i.message}`)
      .join("; ");
    throw new Error(`Invalid environment configuration: ${details}`);
  }
  cachedEnv = parsed.data;
  return cachedEnv;
}

/**
 * Clears cached env (useful in unit tests).
 */
export function resetEnvCache(): void {
  cachedEnv = null;
}
