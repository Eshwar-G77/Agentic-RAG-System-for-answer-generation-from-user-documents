"use client";

import { useEffect, useRef, useState } from "react";
import {
  Activity,
  Bot,
  CheckCircle2,
  FileText,
  Send,
  ShieldCheck,
  Sparkles,
  Trash2,
  User,
  AlertTriangle,
  RefreshCw,
} from "lucide-react";

interface SourceItem {
  index: number;
  docName: string;
  sectionPath: string;
  pageStart: number;
  pageEnd: number;
  rerankScore: number;
  excerpt: string;
}

interface ChatMessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  sources?: SourceItem[];
  rerankDegraded?: boolean;
  provider?: string;
  model?: string;
  abstained?: boolean;
}

interface DocSummary {
  docId: string;
  docName: string;
  chunkCount: number;
  indexedAt: string;
}

interface HealthData {
  status: string;
  components?: {
    qdrant?: { configured: boolean; healthy: boolean; pointsCount?: number };
    redis?: { configured: boolean; healthy: boolean };
    llmProviders?: Array<{ id: string; model: string }>;
    embeddings?: { provider: string; model: string; configured: boolean };
  };
}

export default function HomePage() {
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [statusStep, setStatusStep] = useState<string>("");
  const [docs, setDocs] = useState<DocSummary[]>([]);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [health, setHealth] = useState<HealthData | null>(null);
  const [docsError, setDocsError] = useState<string>("");
  const bottomRef = useRef<HTMLDivElement | null>(null);

  async function refreshSidebar() {
    try {
      const [hRes, dRes] = await Promise.all([
        fetch("/api/health"),
        fetch("/api/documents"),
      ]);
      if (hRes.ok) {
        setHealth(await hRes.json());
      }
      if (dRes.ok) {
        const dJson = await dRes.json();
        setDocs(dJson.documents ?? []);
        setDocsError("");
      } else {
        const errJson = await dRes.json().catch(() => ({}));
        setDocsError(errJson.error || "Unable to fetch Qdrant documents.");
      }
    } catch {
      setDocsError("Backend unreachable.");
    }
  }

  useEffect(() => {
    refreshSidebar();
  }, []);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, statusStep]);

  function toggleDoc(docId: string) {
    setSelectedDocIds((prev) =>
      prev.includes(docId) ? prev.filter((id) => id !== docId) : [...prev, docId]
    );
  }

  async function handleDeleteDoc(docId: string) {
    await fetch(`/api/documents?docId=${encodeURIComponent(docId)}`, {
      method: "DELETE",
    });
    setSelectedDocIds((prev) => prev.filter((id) => id !== docId));
    await refreshSidebar();
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const query = input.trim();
    if (!query || loading) return;

    const userMsg: ChatMessageItem = {
      id: crypto.randomUUID(),
      role: "user",
      content: query,
    };
    const assistantId = crypto.randomUUID();

    setMessages((prev) => [
      ...prev,
      userMsg,
      { id: assistantId, role: "assistant", content: "" },
    ]);
    setInput("");
    setLoading(true);
    setStatusStep("Starting agent pipeline...");

    try {
      const res = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          docIds: selectedDocIds.length > 0 ? selectedDocIds : undefined,
        }),
      });

      if (!res.ok || !res.body) {
        const err = await res.json().catch(() => ({ error: "Request failed" }));
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantId
              ? { ...m, content: `Error: ${err.error ?? res.statusText}`, abstained: true }
              : m
          )
        );
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split(/\r?\n/);
        buffer = lines.pop() ?? "";

        for (const line of lines) {
          if (!line.startsWith("data:")) continue;
          const raw = line.slice(5).trim();
          if (!raw || raw === "[DONE]") continue;

          try {
            const ev = JSON.parse(raw);
            if (ev.type === "status") {
              setStatusStep(ev.detail);
            } else if (ev.type === "sources") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? {
                        ...m,
                        sources: ev.sources,
                        rerankDegraded: ev.rerankDegraded,
                      }
                    : m
                )
              );
            } else if (ev.type === "token") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? { ...m, content: m.content + ev.token }
                    : m
                )
              );
            } else if (ev.type === "done") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? {
                        ...m,
                        provider: ev.provider,
                        model: ev.model,
                        abstained: ev.abstained,
                      }
                    : m
                )
              );
            } else if (ev.type === "error") {
              setMessages((prev) =>
                prev.map((m) =>
                  m.id === assistantId
                    ? { ...m, content: `Error: ${ev.message}`, abstained: true }
                    : m
                )
              );
            }
          } catch {
            // Ignore malformed SSE lines
          }
        }
      }
    } finally {
      setLoading(false);
      setStatusStep("");
    }
  }

  return (
    <div className="flex h-screen bg-zinc-950 text-zinc-100">
      {/* Sidebar */}
      <aside className="hidden w-80 flex-col border-r border-zinc-800 bg-zinc-900/50 p-4 md:flex">
        <div className="mb-4 flex items-center justify-between">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-5 w-5 text-emerald-400" />
            <h1 className="text-sm font-semibold tracking-wide">
              Agentic RAG Studio
            </h1>
          </div>
          <button
            onClick={refreshSidebar}
            title="Refresh status & documents"
            className="rounded-md p-1.5 text-zinc-400 hover:bg-zinc-800 hover:text-zinc-100"
          >
            <RefreshCw className="h-4 w-4" />
          </button>
        </div>

        {/* System Health */}
        <div className="mb-4 rounded-lg border border-zinc-800 bg-zinc-950/70 p-3 text-xs">
          <div className="mb-2 flex items-center justify-between">
            <span className="flex items-center gap-1.5 font-medium text-zinc-300">
              <Activity className="h-3.5 w-3.5 text-sky-400" />
              System Health
            </span>
            <span
              className={`rounded-full px-2 py-0.5 text-[10px] font-medium ${
                health?.status === "ok"
                  ? "bg-emerald-500/15 text-emerald-400"
                  : "bg-amber-500/15 text-amber-400"
              }`}
            >
              {health?.status ?? "checking"}
            </span>
          </div>
          <div className="space-y-1 text-zinc-400">
            <div className="flex justify-between">
              <span>Qdrant Vectors:</span>
              <span className="text-zinc-200">
                {health?.components?.qdrant?.healthy
                  ? `${health.components.qdrant.pointsCount ?? 0} pts`
                  : "Not connected"}
              </span>
            </div>
            <div className="flex justify-between">
              <span>LLM Failover Chain:</span>
              <span className="text-zinc-200">
                {health?.components?.llmProviders?.length ?? 0} active
              </span>
            </div>
            <div className="flex justify-between">
              <span>Embeddings:</span>
              <span className="text-zinc-200">
                {health?.components?.embeddings?.configured
                  ? health.components.embeddings.provider
                  : "Unconfigured"}
              </span>
            </div>
          </div>
        </div>

        {/* Indexed PDFs */}
        <div className="flex items-center justify-between text-xs font-medium text-zinc-400">
          <span>Indexed PDFs ({docs.length})</span>
          {selectedDocIds.length > 0 && (
            <button
              onClick={() => setSelectedDocIds([])}
              className="text-sky-400 hover:underline"
            >
              Clear filter
            </button>
          )}
        </div>

        <div className="mt-2 flex-1 space-y-2 overflow-y-auto pr-1">
          {docsError ? (
            <div className="rounded-md border border-amber-500/30 bg-amber-500/10 p-2.5 text-xs text-amber-300">
              {docsError}
            </div>
          ) : docs.length === 0 ? (
            <div className="rounded-md border border-dashed border-zinc-800 p-3 text-xs text-zinc-400">
              No PDFs indexed yet. Run the Python Docling CLI:
              <code className="mt-2 block rounded bg-zinc-950 p-2 text-[11px] text-emerald-400">
                python -m ingest.cli index ./data/pdfs
              </code>
            </div>
          ) : (
            docs.map((doc) => {
              const checked = selectedDocIds.includes(doc.docId);
              return (
                <div
                  key={doc.docId}
                  className={`group flex items-start justify-between rounded-lg border p-2.5 text-xs transition ${
                    checked
                      ? "border-sky-500/50 bg-sky-500/10"
                      : "border-zinc-800 bg-zinc-950/60 hover:border-zinc-700"
                  }`}
                >
                  <label className="flex cursor-pointer items-start gap-2">
                    <input
                      type="checkbox"
                      checked={checked}
                      onChange={() => toggleDoc(doc.docId)}
                      className="mt-0.5 accent-sky-500"
                    />
                    <div>
                      <div className="flex items-center gap-1 font-medium text-zinc-200">
                        <FileText className="h-3.5 w-3.5 shrink-0 text-sky-400" />
                        <span className="line-clamp-1">{doc.docName}</span>
                      </div>
                      <div className="mt-0.5 text-[11px] text-zinc-500">
                        {doc.chunkCount} child chunks
                      </div>
                    </div>
                  </label>
                  <button
                    onClick={() => handleDeleteDoc(doc.docId)}
                    title="Delete document from Qdrant"
                    className="rounded p-1 text-zinc-500 opacity-0 hover:bg-red-500/15 hover:text-red-400 group-hover:opacity-100"
                  >
                    <Trash2 className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })
          )}
        </div>
      </aside>

      {/* Main Chat Area */}
      <main className="flex flex-1 flex-col">
        <header className="flex items-center justify-between border-b border-zinc-800 px-6 py-3">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-sky-400" />
            <span className="text-sm font-medium">
              Grounded PDF QA (Hybrid Search + Rerank + CRAG)
            </span>
          </div>
          <span className="text-xs text-zinc-400">
            {selectedDocIds.length > 0
              ? `Filtered to ${selectedDocIds.length} PDF(s)`
              : "Searching all indexed PDFs"}
          </span>
        </header>

        <div className="flex-1 space-y-6 overflow-y-auto px-4 py-6 md:px-10">
          {messages.length === 0 ? (
            <div className="mx-auto mt-16 max-w-xl rounded-xl border border-zinc-800 bg-zinc-900/40 p-6 text-center">
              <Bot className="mx-auto mb-3 h-8 w-8 text-sky-400" />
              <h2 className="text-base font-semibold">
                Ask Your Documents Anything
              </h2>
              <p className="mt-2 text-xs leading-relaxed text-zinc-400">
                Every query passes through an Input Guardrail, Multi-Query
                Router, Qdrant Dense+Sparse Hybrid Search, Cross-Encoder
                Reranker, and Corrective RAG grader before generating a
                citation-backed answer.
              </p>
            </div>
          ) : (
            messages.map((msg) => (
              <div
                key={msg.id}
                className={`mx-auto flex max-w-3xl gap-3 ${
                  msg.role === "user" ? "justify-end" : "justify-start"
                }`}
              >
                {msg.role === "assistant" && (
                  <div className="mt-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-sky-500/15 text-sky-400">
                    <Bot className="h-4 w-4" />
                  </div>
                )}

                <div
                  className={`max-w-[85%] rounded-xl px-4 py-3 text-sm leading-relaxed ${
                    msg.role === "user"
                      ? "bg-sky-600 text-white"
                      : "border border-zinc-800 bg-zinc-900/70 text-zinc-100"
                  }`}
                >
                  <div className="whitespace-pre-wrap">{msg.content || "..."}</div>

                  {msg.role === "assistant" && msg.provider && (
                    <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-zinc-800 pt-2 text-[11px] text-zinc-400">
                      {msg.abstained ? (
                        <span className="flex items-center gap-1 text-amber-400">
                          <AlertTriangle className="h-3.5 w-3.5" />
                          Abstained / Guardrail Gate
                        </span>
                      ) : (
                        <span className="flex items-center gap-1 text-emerald-400">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          Verified Grounded
                        </span>
                      )}
                      <span>•</span>
                      <span>
                        {msg.provider} / {msg.model}
                      </span>
                      {msg.rerankDegraded && (
                        <>
                          <span>•</span>
                          <span className="text-amber-400">
                            Reranker fallback (RRF)
                          </span>
                        </>
                      )}
                    </div>
                  )}

                  {msg.sources && msg.sources.length > 0 && (
                    <div className="mt-3 space-y-2 border-t border-zinc-800 pt-3">
                      <div className="text-[11px] font-semibold uppercase tracking-wider text-zinc-400">
                        Verified Sources
                      </div>
                      {msg.sources.map((src) => (
                        <details
                          key={src.index}
                          className="rounded-lg border border-zinc-800 bg-zinc-950/70 p-2 text-xs"
                        >
                          <summary className="flex cursor-pointer items-center justify-between font-medium text-zinc-200">
                            <span>
                              [S{src.index}] {src.docName} — {src.sectionPath} (
                              {src.pageStart === src.pageEnd
                                ? `p.${src.pageStart}`
                                : `pp.${src.pageStart}-${src.pageEnd}`}
                              )
                            </span>
                            <span className="ml-2 text-[11px] text-sky-400">
                              score {src.rerankScore}
                            </span>
                          </summary>
                          <p className="mt-2 whitespace-pre-wrap text-[11px] text-zinc-400">
                            {src.excerpt}...
                          </p>
                        </details>
                      ))}
                    </div>
                  )}
                </div>

                {msg.role === "user" && (
                  <div className="mt-1 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-zinc-800 text-zinc-300">
                    <User className="h-4 w-4" />
                  </div>
                )}
              </div>
            ))
          )}
          <div ref={bottomRef} />
        </div>

        {/* Live Agent Step Banner + Input */}
        <div className="border-t border-zinc-800 bg-zinc-950 px-4 py-3 md:px-10">
          {statusStep && (
            <div className="mx-auto mb-2 flex max-w-3xl items-center gap-2 text-xs text-sky-400">
              <span className="h-2 w-2 animate-pulse rounded-full bg-sky-400" />
              <span>{statusStep}</span>
            </div>
          )}

          <form
            onSubmit={handleSubmit}
            className="mx-auto flex max-w-3xl items-center gap-2"
          >
            <input
              type="text"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask a question grounded in your indexed PDFs..."
              disabled={loading}
              className="flex-1 rounded-lg border border-zinc-800 bg-zinc-900 px-4 py-2.5 text-sm text-zinc-100 placeholder-zinc-500 focus:border-sky-500 focus:outline-none disabled:opacity-50"
            />
            <button
              type="submit"
              disabled={loading || !input.trim()}
              className="flex items-center gap-1.5 rounded-lg bg-sky-600 px-4 py-2.5 text-sm font-medium text-white hover:bg-sky-500 disabled:opacity-40"
            >
              <Send className="h-4 w-4" />
              Ask
            </button>
          </form>
        </div>
      </main>
    </div>
  );
}
