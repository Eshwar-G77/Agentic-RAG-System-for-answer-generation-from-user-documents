# Project Context — Agentic RAG System

> **Last Updated:** 2026-12-02  
> **Current Phase:** Phase 1 — Scaffolding Next.js App & Python Docling Ingestion Worker  
> **Maintenance Rule:** Update this file after every architectural decision, dependency change, or feature milestone so it always reflects the live system state.

---

## 1. Project Goal
Build a **fault-tolerant, scalable, hallucination-resistant Agentic RAG (Retrieval-Augmented Generation) system** that answers questions strictly from user-provided documents using **free, open-source models and open-source infrastructure**, deployable on **Vercel**.

---

## 2. Current Technology Stack (Planned)

| Layer | Selected Tool / Model | License / Cost | Role in System |
| :--- | :--- | :--- | :--- |
| **Web & API Runtime** | Next.js (App Router, TypeScript) on **Vercel** + **Vercel AI SDK** | MIT / Free Hobby Tier | Frontend UI, streaming SSE API routes (`/api/chat`, `/api/ingest`), agent orchestration |
| **Agent Orchestration** | **LangGraph.js** (or Vercel AI SDK structured tool loop) | MIT / Open Source | Stateful Agentic RAG workflow (Router -> Retrieve -> Grade -> Generate -> Verify) |
| **Primary Open-Source LLM** | **Llama 3.3 70B Instruct** / **Qwen 2.5 72B Instruct** (via **Groq** free tier; fallback: **OpenRouter `:free`**, **Cloudflare Workers AI**, or local **Ollama**) | Open Weights / Free API Tiers | Query rewriting, relevance grading, grounded answer generation with citations |
| **Embedding Model** | **BAAI/bge-m3** (1024-dim dense + sparse, 8192-token context) or **nomic-embed-text-v1.5** | MIT / Apache 2.0 | Semantic dense embeddings + sparse lexical representations |
| **Reranker Model** | **BAAI/bge-reranker-v2-m3** (Cross-Encoder) | Apache 2.0 | Re-scores top-20 hybrid retrieval candidates down to top-5 precision chunks |
| **Vector Database** | **Qdrant** (Open-Source; 1GB Forever-Free Cloud or Docker self-hosted) | Apache 2.0 | Stores child chunk dense+sparse vectors & metadata payloads; HTTP REST client for Vercel serverless |
| **Relational / Doc Store** | **PostgreSQL (Supabase / Neon free tier)** or Qdrant payload + **Vercel Blob** | Open Source (Postgres) | Document registry, SHA-256 dedup hashes, parent chunk store, audit logs |
| **Cache & Rate Limiting** | **Upstash Redis** (HTTP-based, serverless-safe free tier) | Free Tier | Semantic/query cache, rate limiting, circuit-breaker state |
| **Document Parsing (Ingestion)** | **Docling** (IBM) / **PyMuPDF4LLM** (Python worker / CLI / GitHub Actions) | MIT / AGPL-optional | Layout-aware parsing of PDF, DOCX, MD, TXT preserving tables & section headings |
| **Observability & Eval** | **Langfuse** (Open Source) + **RAGAS** | MIT / Apache 2.0 | Step tracing, latency/error monitoring, automated Faithfulness & Context Recall evaluation |

---

## 3. High-Level Architecture

```
                         ┌──────────────────────────────┐
                         │   Ingestion Pipeline (Async)  │
                         │  Docling -> Parent-Child Split│
                         │  -> bge-m3 -> Qdrant Upsert   │
                         └──────────────┬───────────────┘
                                        │
                                        ▼
┌──────────┐    SSE     ┌───────────────────────────────────────────────────┐
│  Client  │◄──────────►│         Vercel Next.js API (/api/chat)            │
│ (Next.js)│            │                                                   │
└──────────┘            │  1. Input Guardrail (Injection / PII / Bounds)    │
                        │  2. Query Router & Multi-Query Rewriter           │
                        │  3. Hybrid Search (Qdrant Dense + Sparse RRF)     │
                        │  4. Cross-Encoder Rerank (bge-reranker-v2-m3)     │
                        │  5. CRAG Grader (Retry once or Abstain)           │
                        │  6. Grounded Generator (Temp 0.0-0.1 + Citations) │
                        │  7. Output Guardrail (Citation & Faithfulness)    │
                        └──────┬─────────────────────┬──────────────────────┘
                               │                     │
              ┌────────────────▼──────┐     ┌────────▼───────────────┐
              │  LLM Provider Chain   │     │   Qdrant + Postgres +  │
              │ Groq -> OpenRouter -> │     │   Upstash Redis        │
              │ CF Workers AI / Ollama│     │                        │
              └───────────────────────┘     └────────────────────────┘
```

---

## 4. Chunking, Embedding & Anti-Hallucination Design
- **Layout-Aware Parsing:** Extract Markdown structure (headings, lists, intact tables) before splitting.
- **Hierarchical Parent-Child Chunking:**
  - *Child chunks:* `250–350 tokens` (`~40 token` overlap) — embedded for high-precision retrieval.
  - *Parent chunks:* `1000–1500 tokens` (or full section) — returned to the LLM for complete context.
- **Contextual Header Injection:** Every chunk is prefixed with `[Doc: <filename> | Section: <H1 > H2> | Page: <n>]` prior to embedding.
- **Hybrid Search + Reranking:** Dense (`bge-m3`) + Sparse (`BM25/SPLADE`) merged via RRF -> Cross-Encoder Rerank (`bge-reranker-v2-m3`) -> Hard relevance threshold cutoff (`< 0.35` discarded).
- **Corrective RAG (CRAG) + Abstention:** If retrieved evidence fails the relevance check even after 1 query rewrite, the agent explicitly abstains instead of guessing.

---

## 5. Fault Tolerance & Guardrails Summary
- **Multi-Provider Failover & Circuit Breaker:** Automatic retry with exponential backoff + provider fallback (`Groq` -> `OpenRouter :free` -> `Cloudflare Workers AI`).
- **Idempotent Ingestion:** SHA-256 document hashing + deterministic chunk UUIDs prevent duplicate vectors on retry.
- **Serverless Timeout Safety:** Heavy parsing runs asynchronously (outside `/api/chat`); responses stream via SSE; per-step `AbortController` timeouts.
- **Guardrails:** Input prompt-injection & length filter, closed-world system prompt, strict inline `[Source, p.X]` citation enforcement, and post-generation claim verification.

---

## 6. Repository Structure (Current)
```text
D:\Eshwar\RAG_PROJECT\
└── Context.md          # Living architecture & project state document
```

---

## 7. Changelog
- **2026-12-02:** Initialized `Context.md` with planned Vercel-compatible, open-source Agentic RAG architecture, chunking/embedding strategy, fault-tolerance patterns, and guardrails.
