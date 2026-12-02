import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { resetEnvCache } from "@/lib/env";
import { rerankCandidates } from "@/lib/embeddings";

describe("Cloudflare Reranker", () => {
  const originalEnv = { ...process.env };

  beforeEach(() => {
    process.env = {
      ...originalEnv,
      RERANKER_PROVIDER: "cloudflare",
      RERANKER_MODEL: "@cf/baai/bge-reranker-base",
      CLOUDFLARE_ACCOUNT_ID: "test-acct",
      CLOUDFLARE_API_TOKEN: "test-token",
    };
    resetEnvCache();
  });

  afterEach(() => {
    process.env = originalEnv;
    resetEnvCache();
    vi.restoreAllMocks();
  });

  it("maps Cloudflare reranker scores back to candidate IDs sorted descending", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(
        JSON.stringify({
          success: true,
          result: {
            response: [
              { id: 1, score: 0.89 },
              { id: 0, score: 0.02 },
            ],
          },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      )
    );

    const out = await rerankCandidates("refund policy", [
      { id: "chunk-a", text: "Unrelated weather text", rrfScore: 0.9 },
      { id: "chunk-b", text: "30 day full refund policy", rrfScore: 0.7 },
    ]);

    expect(out.degraded).toBe(false);
    expect(out.results).toEqual([
      { id: "chunk-b", score: 0.89 },
      { id: "chunk-a", score: 0.02 },
    ]);
  });

  it("degrades gracefully to RRF scores if Cloudflare reranker fails", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response("Internal Error", { status: 500 })
    );

    const out = await rerankCandidates("refund policy", [
      { id: "chunk-a", text: "A", rrfScore: 0.8 },
      { id: "chunk-b", text: "B", rrfScore: 0.4 },
    ]);

    expect(out.degraded).toBe(true);
    expect(out.results[0].id).toBe("chunk-a");
  });
});
