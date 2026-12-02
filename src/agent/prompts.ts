import type { RetrievedContext } from "@/lib/qdrant";

export const ABSTENTION_MESSAGE =
  "I could not find reliable supporting evidence in your indexed PDF documents to answer this question accurately.";

export function buildRouterPrompt(query: string): string {
  return `You are a query routing and search-reformulation agent for a document Q&A system.
Classify the user's message and produce optimized search queries.

Rules:
- "greeting": simple greetings or "who are you / how do you work" meta questions.
- "out_of_scope": clearly unrelated requests (e.g., write a poem, live weather/stock prices, coding tasks unrelated to uploaded documents).
- "document_qa": any factual, analytical, summary, or lookup question that should be answered from the user's PDF documents.
- For "document_qa", output 1 to 2 concise search queries (preserve exact technical terms, numbers, acronyms, and expand synonyms if helpful).

Return ONLY valid JSON matching:
{
  "intent": "document_qa" | "greeting" | "out_of_scope",
  "queries": ["..."]
}

User message: """${query}"""`;
}

export function buildCragGraderPrompt(
  query: string,
  contexts: RetrievedContext[]
): string {
  const snippets = contexts
    .map(
      (c, i) =>
        `[S${i + 1}] (${c.docName}, p.${c.pageStart}, section: ${c.sectionPath})\n${c.childText.slice(0, 500)}`
    )
    .join("\n\n---\n\n");

  return `You are a strict Corrective RAG (CRAG) relevance grader.
Determine whether the retrieved document excerpts contain enough relevant evidence to answer the user's question WITHOUT guessing.

Return ONLY valid JSON matching:
{
  "relevant": true | false,
  "reason": "short explanation",
  "rewrittenQuery": "better search query if relevant is false, otherwise empty string"
}

User Question: """${query}"""

Retrieved Excerpts:
${snippets}`;
}

export function buildGroundedSystemPrompt(): string {
  return `You are a dedicated Document QA Agent. You must answer ONLY using the verified <context> blocks provided below.

Strict Anti-Hallucination Rules:
1. Closed-World Assumption: NEVER use prior or outside knowledge. If the <context> blocks do not contain the answer, respond with: "${ABSTENTION_MESSAGE}"
2. Mandatory Inline Citations: Every factual statement MUST include an inline source tag like [S1] or [S2] matching the <context id="S..."> block you used.
3. Exact Precision: Preserve numbers, dates, tables, and caveats verbatim from the source. Do not extrapolate or fill in missing details.
4. Formatting: Use clear, concise Markdown. If multiple documents conflict, state both perspectives with their respective citations.`;
}

export function formatContextBlocks(contexts: RetrievedContext[]): string {
  return contexts
    .map((c, idx) => {
      const id = `S${idx + 1}`;
      const pages =
        c.pageStart === c.pageEnd
          ? `p.${c.pageStart}`
          : `pp.${c.pageStart}-${c.pageEnd}`;
      return `<context id="${id}" doc="${c.docName}" section="${c.sectionPath}" pages="${pages}">\n${c.parentText}\n</context>`;
    })
    .join("\n\n");
}
