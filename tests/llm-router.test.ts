import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { resetEnvCache } from "@/lib/env";
import { completeChat } from "@/lib/llm-router";

describe("LLM Provider Failover Router", () => {
  const originalEnv = { ...process.env };

  beforeEach(() => {
    process.env = {
      ...originalEnv,
      GROQ_API_KEY: "test-groq-key",
      OPENROUTER_API_KEY: "test-openrouter-key",
    };
    resetEnvCache();
  });

  afterEach(() => {
    process.env = originalEnv;
    resetEnvCache();
    vi.restoreAllMocks();
  });

  it("falls back to OpenRouter when Groq returns 503", async () => {
    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response("Service Unavailable", { status: 503 }))
      .mockResolvedValueOnce(new Response("Service Unavailable", { status: 503 }))
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            choices: [{ message: { content: "Fallback answer [S1]" } }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )
      );

    const res = await completeChat({
      messages: [{ role: "user", content: "Test question" }],
    });

    expect(res.provider).toBe("openrouter");
    expect(res.text).toBe("Fallback answer [S1]");
    expect(fetchMock).toHaveBeenCalledTimes(3);
  });
});
