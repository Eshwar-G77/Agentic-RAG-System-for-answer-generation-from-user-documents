import { z } from "zod";
import { getEnv } from "@/lib/env";
import { completeChat, streamChat } from "@/lib/llm-router";
import { hybridRetrieve, type RetrievedContext } from "@/lib/qdrant";
import { runInputGuardrail, verifyCitations } from "./guardrails";
import {
  ABSTENTION_MESSAGE,
  buildCragGraderPrompt,
  buildGroundedSystemPrompt,
  buildRouterPrompt,
  formatContextBlocks,
} from "./prompts";

export type AgentEvent =
  | { type: "status"; step: string; detail: string }
  | {
      type: "sources";
      sources: Array<{
        index: number;
        docName: string;
        sectionPath: string;
        pageStart: number;
        pageEnd: number;
        rerankScore: number;
        excerpt: string;
      }>;
      rerankDegraded: boolean;
    }
  | { type: "token"; token: string }
  | {
      type: "done";
      provider: string;
      model: string;
      abstained: boolean;
      citationCheck: {
        valid: boolean;
        citedIndices: number[];
        invalidIndices: number[];
      };
    }
  | { type: "error"; message: string };

const RouterOutputSchema = z.object({
  intent: z.enum(["document_qa", "greeting", "out_of_scope"]),
  queries: z.array(z.string()).default([]),
});

const GraderOutputSchema = z.object({
  relevant: z.boolean(),
  reason: z.string().default(""),
  rewrittenQuery: z.string().optional().default(""),
});

function safeParseJson<T>(raw: string, schema: z.ZodType<T>): T | null {
  try {
    const cleaned = raw
      .replace(/^```json\s*/i, "")
      .replace(/^```\s*/i, "")
      .replace(/```$/i, "")
      .trim();
    return schema.parse(JSON.parse(cleaned));
  } catch {
    return null;
  }
}

function mergeContexts(
  groups: RetrievedContext[][],
  topK: number
): RetrievedContext[] {
  const byParent = new Map<string, RetrievedContext>();
  for (const list of groups) {
    for (const ctx of list) {
      const existing = byParent.get(ctx.parentId);
      if (!existing || ctx.rerankScore > existing.rerankScore) {
        byParent.set(ctx.parentId, ctx);
      }
    }
  }
  return Array.from(byParent.values())
    .sort((a, b) => b.rerankScore - a.rerankScore)
    .slice(0, topK);
}

/**
 * Executes the fault-tolerant Agentic RAG pipeline as an async generator of SSE events.
 */
export async function* runAgenticRag(params: {
  query: string;
  docIds?: string[];
}): AsyncGenerator<AgentEvent> {
  const env = getEnv();

  // 1. Input Guardrail
  yield {
    type: "status",
    step: "guardrail_input",
    detail: "Validating query safety and bounds...",
  };
  const guard = runInputGuardrail(params.query);
  if (!guard.allowed) {
    yield { type: "token", token: guard.reason ?? "Request blocked by input guardrail." };
    yield {
      type: "done",
      provider: "guardrail",
      model: "rule-engine",
      abstained: true,
      citationCheck: { valid: true, citedIndices: [], invalidIndices: [] },
    };
    return;
  }

  const sanitizedQuery = guard.sanitizedQuery;

  // 2. Intent Router & Multi-Query Rewriter
  yield {
    type: "status",
    step: "route_query",
    detail: "Analyzing intent and optimizing search queries...",
  };

  let intent: "document_qa" | "greeting" | "out_of_scope" = "document_qa";
  let searchQueries = [sanitizedQuery];

  try {
    const routeRes = await completeChat({
      messages: [{ role: "user", content: buildRouterPrompt(sanitizedQuery) }],
      temperature: 0,
      maxTokens: 250,
      jsonMode: true,
      timeoutMs: 10_000,
    });
    const parsed = safeParseJson(routeRes.text, RouterOutputSchema);
    if (parsed) {
      intent = parsed.intent;
      const validQueries = parsed.queries
        .map((q) => q.trim())
        .filter((q) => q.length > 2)
        .slice(0, 2);
      if (validQueries.length > 0) {
        searchQueries = validQueries;
      }
    }
  } catch {
    // Graceful fallback: proceed directly as document_qa with original query
  }

  if (intent === "greeting") {
    yield {
      type: "token",
      token:
        "Hello! I am your dedicated Document QA Agent. Ask any question about your indexed PDF documents and I will answer strictly with verified citations.",
    };
    yield {
      type: "done",
      provider: "router",
      model: "intent-gate",
      abstained: false,
      citationCheck: { valid: true, citedIndices: [], invalidIndices: [] },
    };
    return;
  }

  if (intent === "out_of_scope") {
    yield {
      type: "token",
      token:
        "I am restricted to answering questions grounded in your uploaded PDF documents and cannot assist with unrelated general tasks.",
    };
    yield {
      type: "done",
      provider: "router",
      model: "intent-gate",
      abstained: true,
      citationCheck: { valid: true, citedIndices: [], invalidIndices: [] },
    };
    return;
  }

  // 3. Hybrid Search + Cross-Encoder Reranking (+ CRAG Retry Loop)
  let contexts: RetrievedContext[] = [];
  let rerankDegraded = false;
  const maxRetries = env.RAG_MAX_RETRIES;

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    yield {
      type: "status",
      step: "retrieve",
      detail:
        attempt === 0
          ? `Running hybrid dense+sparse search (${searchQueries.length} query variant${searchQueries.length > 1 ? "s" : ""})...`
          : `Retrying hybrid search with broadened query: "${searchQueries[0]}"...`,
    };

    const retrievalGroups = await Promise.all(
      searchQueries.map((q) =>
        hybridRetrieve(q, {
          docIds: params.docIds,
          topK: env.RAG_TOP_K_FINAL,
        })
      )
    );

    rerankDegraded = retrievalGroups.some((g) => g.rerankDegraded);
    contexts = mergeContexts(
      retrievalGroups.map((g) => g.contexts),
      env.RAG_TOP_K_FINAL
    );

    if (contexts.length === 0) {
      if (attempt < maxRetries) {
        searchQueries = [sanitizedQuery];
        continue;
      }
      break;
    }

    // 4. CRAG Relevance Grader
    yield {
      type: "status",
      step: "crag_grade",
      detail: `Grading ${contexts.length} retrieved parent section(s) for relevance...`,
    };

    try {
      const gradeRes = await completeChat({
        messages: [
          {
            role: "user",
            content: buildCragGraderPrompt(sanitizedQuery, contexts),
          },
        ],
        temperature: 0,
        maxTokens: 220,
        jsonMode: true,
        timeoutMs: 10_000,
      });
      const grade = safeParseJson(gradeRes.text, GraderOutputSchema);
      if (grade && !grade.relevant) {
        if (attempt < maxRetries && grade.rewrittenQuery?.trim()) {
          searchQueries = [grade.rewrittenQuery.trim()];
          contexts = [];
          continue;
        }
        contexts = [];
      }
    } catch {
      // If grader fails transiently, proceed with high-threshold reranked contexts
    }
    break;
  }

  // Abstain cleanly if no verified evidence exists
  if (contexts.length === 0) {
    yield {
      type: "sources",
      sources: [],
      rerankDegraded,
    };
    yield { type: "token", token: ABSTENTION_MESSAGE };
    yield {
      type: "done",
      provider: "crag-gate",
      model: "abstention",
      abstained: true,
      citationCheck: { valid: true, citedIndices: [], invalidIndices: [] },
    };
    return;
  }

  // Emit verified sources before streaming tokens
  yield {
    type: "sources",
    rerankDegraded,
    sources: contexts.map((c, idx) => ({
      index: idx + 1,
      docName: c.docName,
      sectionPath: c.sectionPath,
      pageStart: c.pageStart,
      pageEnd: c.pageEnd,
      rerankScore: Number(c.rerankScore.toFixed(3)),
      excerpt: c.parentText.slice(0, 420),
    })),
  };

  // 5. Grounded Answer Streaming
  yield {
    type: "status",
    step: "generate",
    detail: "Generating grounded response with inline citations...",
  };

  const contextXml = formatContextBlocks(contexts);
  const { provider, model, stream } = await streamChat({
    messages: [
      { role: "system", content: buildGroundedSystemPrompt() },
      {
        role: "user",
        content: `Verified Document Context:\n${contextXml}\n\nQuestion: ${sanitizedQuery}`,
      },
    ],
    temperature: env.RAG_LLM_TEMPERATURE,
    maxTokens: 1500,
  });

  let fullAnswer = "";
  for await (const token of stream) {
    fullAnswer += token;
    yield { type: "token", token };
  }

  // 6. Post-Generation Citation Verification
  const abstained = fullAnswer.includes("could not find reliable supporting evidence");
  const citationCheck = verifyCitations(fullAnswer, contexts);

  if (!abstained && !citationCheck.hasAnyCitation) {
    const notice =
      "\n\n> ⚠️ **Grounding Notice:** The model did not attach explicit inline `[S#]` citations; please inspect the retrieved source excerpts below to verify this answer.";
    yield { type: "token", token: notice };
  } else if (citationCheck.invalidIndices.length > 0) {
    const notice = `\n\n> ⚠️ **Citation Guardrail:** Ignored non-existent source reference(s): ${citationCheck.invalidIndices.map((i) => `[S${i}]`).join(", ")}.`;
    yield { type: "token", token: notice };
  }

  yield {
    type: "done",
    provider,
    model,
    abstained,
    citationCheck: {
      valid: abstained ? true : citationCheck.valid,
      citedIndices: citationCheck.citedIndices,
      invalidIndices: citationCheck.invalidIndices,
    },
  };
}
