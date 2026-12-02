# Project Context — Agentic RAG System

> **Last Updated:** 2026-12-02  
> **Current Phase:** Core Application & Python Docling Ingestion Worker Implemented (Ready for API Keys, Python Venv Setup & Deployment Verification)  
> **Maintenance Rule:** Update this file after every architectural decision, dependency change, or feature milestone so it always reflects the live system state.

---

## 1. Project Goal
Build a **fault-tolerant, scalable, hallucination-resistant Agentic RAG (Retrieval-Augmented Generation) system** that answers questions strictly from user-provided **PDF documents** using **free, open-source models and open-source infrastructure**, deployable on **Vercel**.

---

## 2. Implemented Technology Stack

| Layer | Implemented Tool / Model | License / Cost | Role in System |
| :--- | :--- | :--- | :--- |
| **Web & API Runtime** | **Next.js 16 (App Router, TypeScript, Tailwind CSS v4)** on **Vercel** | MIT / Free Hobby Tier | Chat & Citation UI, SSE `/api/chat`, `/api/documents`, `/api/health` |
| **Agent Orchestration** | Custom TypeScript Stateful Agent (`src/agent/rag-graph.ts`) + **Zod** | MIT / Open Source | Lightweight serverless state machine: Input Guardrail -> Router -> Hybrid Retrieve -> Rerank -> CRAG Grader (1 retry / abstain) -> Grounded Streamer -> Citation Verifier |
| **Open-Source LLMs** | **Llama 3.3 70B** / **Qwen 2.5 72B** via **Groq** (primary) -> **OpenRouter `:free`** -> **Cloudflare Workers AI** -> **Ollama** (optional local) | Open Weights / Free Tiers | Intent routing, CRAG relevance grading, grounded answer streaming |
| **Embedding Model** | **BAAI/bge-m3** (1024-dim dense) + Deterministic **FNV-1a BM25/TF Sparse** (`1,048,576` hash space) | MIT / Apache 2.0 | Identical sparse hashing in `src/lib/embeddings.ts` & `ingest/embedder.py`; dense via `local` (`fastembed`), `huggingface`, `cloudflare`, or `ollama` |
| **Reranker Model** | **BAAI/bge-reranker-v2-m3** via Hugging Face Inference Router (`router.huggingface.co`) | Apache 2.0 | Re-scores top child chunks before parent deduplication; degrades gracefully to RRF scores on timeout/error |
| **Vector Database** | **Qdrant** (`@qdrant/js-client-rest` + `qdrant-client`) | Apache 2.0 / 1GB Free Cloud | Hybrid named vectors (`dense` Cosine + `lexical` Sparse with IDF modifier) + `doc_id` keyword payload index |
| **Cache & Circuit Breaker** | **Upstash Redis** (`@upstash/redis`, optional) + in-memory fallback | Free Tier | Distributed 60s circuit breaker cooldown on LLM `429`/`5xx` |
| **PDF Ingestion Worker** | Python **IBM Docling** CLI (`ingest/cli.py`) | MIT | Layout-aware PDF parsing (intact tables, heading hierarchy, page numbers), SHA-256 dedup, Parent-Child Contextual chunking |

---

## 3. High-Level Architecture

```
                         ┌─────────────────────────────────────┐
                         │  Python Docling CLI (ingest/cli.py) │
                         │  PDF -> Docling -> Parent-Child     │
                         │  -> bge-m3 + Sparse -> Qdrant       │
                         └──────────────────┬──────────────────┘
                                            │
                                            ▼
┌──────────┐    SSE     ┌───────────────────────────────────────────────────┐
│  Client  │◄──────────►│         Vercel Next.js API (/api/chat)            │
│ (Next.js)│            │                                                   │
└──────────┘            │  1. Input Guardrail (Injection, Length, PII Mask) │
                        │  2. Intent Router & Multi-Query Rewriter          │
                        │  3. Hybrid Search (Qdrant Dense + Sparse RRF)     │
                        │  4. Cross-Encoder Rerank (bge-reranker-v2-m3)     │
                        │  5. CRAG Relevance Grader (Retry once or Abstain) │
                        │  6. Grounded Streamer (Temp 0.1 + [S#] Citations) │
                        │  7. Output Citation Verification                  │
                        └──────┬─────────────────────┬──────────────────────┘
                               │                     │
              ┌────────────────▼──────┐     ┌────────▼───────────────┐
              │  LLM Provider Chain   │     │   Qdrant REST +        │
              │ Groq -> OpenRouter -> │     │   Upstash Redis (Opt)  │
              │ CF Workers AI / Ollama│     │                        │
              └───────────────────────┘     └────────────────────────┘
```

---

## 4. Repository Structure (Current)

```text
D:\Eshwar\RAG_PROJECT\
├── Context.md                              # Living architecture & project state document
├── .env.local                              # Local environment keys (git-ignored)
├── .gitignore
├── package.json
├── tsconfig.json
├── next.config.ts
├── postcss.config.mjs
├── vitest.config.ts
├── vercel.json                             # Vercel function maxDuration settings
├── src/
│   ├── app/
│   │   ├── globals.css
│   │   ├── layout.tsx
│   │   ├── page.tsx                        # Chat + Health + PDF Filter & Citation Viewer UI
│   │   └── api/
│   │       ├── chat/route.ts               # Streaming SSE Agentic RAG endpoint
│   │       ├── documents/route.ts          # List & delete indexed PDFs in Qdrant
│   │       └── health/route.ts             # Dependency readiness check
│   ├── lib/
│   │   ├── env.ts                          # Zod environment validation
│   │   ├── circuit-breaker.ts              # Upstash Redis + in-memory circuit breaker
│   │   ├── llm-router.ts                   # Multi-provider failover & SSE streaming router
│   │   ├── embeddings.ts                   # Sparse FNV-1a + Dense query embeddings + Reranker
│   │   └── qdrant.ts                       # Qdrant hybrid RRF search & parent deduplication
│   └── agent/
│       ├── guardrails.ts                   # Prompt-injection filter, PII redaction, citation check
│       ├── prompts.ts                      # Closed-world system prompt, router, CRAG grader
│       └── rag-graph.ts                    # End-to-end streaming Agentic RAG state machine
├── ingest/
│   ├── __init__.py
│   ├── config.py
│   ├── parser.py                           # IBM Docling PDF layout/table/page extractor
│   ├── chunker.py                          # Parent-Child + Contextual Header chunker
│   ├── embedder.py                         # Sparse FNV-1a + Dense (local/HF/CF/Ollama)
│   ├── indexer.py                          # SHA-256 deduplicated Qdrant hybrid upserts
│   ├── cli.py                              # CLI (`index`, `list`, `delete`)
│   ├── requirements.txt
│   ├── README.md
│   └── tests/
│       └── test_chunker_and_sparse.py
└── tests/
    ├── guardrails.test.ts
    ├── llm-router.test.ts
    └── sparse-parity.test.ts
```

---

## 5. Verification Status
- `npm run typecheck` (`tsc --noEmit`): **Passed** (0 errors).
- `npm test` (`vitest run`): **Passed** (3 test files, 7/7 tests passing).
- `npm run build`, Python `pytest`, and live end-to-end PDF indexing/querying: **Pending** (waiting for user API keys in `.env.local` and Python `.venv` setup).

---

## 6. Changelog
- **2026-12-02:** Initialized `Context.md` with Phase 0 planned architecture.
- **2026-12-02:** Implemented Next.js App Router frontend & SSE APIs, resilient multi-provider LLM router, Qdrant hybrid search + `bge-reranker-v2-m3` client, Agentic RAG guardrails/CRAG state machine, Python IBM Docling CLI worker (`ingest/`), and unit test suites. Verified `tsc --noEmit` and `vitest run` pass.
- **2026-12-02:** Created `.env.local` for local/Vercel credentials and removed `.env.example`.
