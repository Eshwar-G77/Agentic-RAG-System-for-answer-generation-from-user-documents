import { getEnv } from "./env";
import {
  isCircuitOpen,
  recordFailure,
  recordSuccess,
} from "./circuit-breaker";

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface ProviderConfig {
  id: "groq" | "openrouter" | "cloudflare" | "ollama";
  baseUrl: string;
  apiKey: string;
  model: string;
  extraHeaders?: Record<string, string>;
}

export interface CompletionOptions {
  messages: ChatMessage[];
  temperature?: number;
  maxTokens?: number;
  jsonMode?: boolean;
  timeoutMs?: number;
}

export interface CompletionResult {
  text: string;
  provider: ProviderConfig["id"];
  model: string;
}

/**
 * Returns configured open-source LLM providers in priority failover order.
 */
export function getConfiguredProviders(): ProviderConfig[] {
  const env = getEnv();
  const providers: ProviderConfig[] = [];

  if (env.GROQ_API_KEY) {
    providers.push({
      id: "groq",
      baseUrl: "https://api.groq.com/openai/v1/chat/completions",
      apiKey: env.GROQ_API_KEY,
      model: env.GROQ_MODEL,
    });
  }

  if (env.OPENROUTER_API_KEY) {
    providers.push({
      id: "openrouter",
      baseUrl: "https://openrouter.ai/api/v1/chat/completions",
      apiKey: env.OPENROUTER_API_KEY,
      model: env.OPENROUTER_MODEL,
      extraHeaders: {
        "HTTP-Referer": "https://vercel.com",
        "X-Title": "Agentic-RAG-Vercel",
      },
    });
  }

  if (env.CLOUDFLARE_ACCOUNT_ID && env.CLOUDFLARE_API_TOKEN) {
    providers.push({
      id: "cloudflare",
      baseUrl: `https://api.cloudflare.com/client/v4/accounts/${env.CLOUDFLARE_ACCOUNT_ID}/ai/v1/chat/completions`,
      apiKey: env.CLOUDFLARE_API_TOKEN,
      model: env.CLOUDFLARE_MODEL,
    });
  }

  if (env.OLLAMA_BASE_URL) {
    const cleanBase = env.OLLAMA_BASE_URL.replace(/\/+$/, "");
    providers.push({
      id: "ollama",
      baseUrl: `${cleanBase}/v1/chat/completions`,
      apiKey: "ollama",
      model: env.OLLAMA_MODEL,
    });
  }

  return providers;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function isRetryableStatus(status: number): boolean {
  return status === 408 || status === 429 || (status >= 500 && status <= 599);
}

async function fetchWithTimeout(
  url: string,
  init: RequestInit,
  timeoutMs: number
): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, { ...init, signal: controller.signal });
  } finally {
    clearTimeout(timer);
  }
}

/**
 * Non-streaming chat completion across open-source providers with retries + circuit breaker.
 */
export async function completeChat(
  options: CompletionOptions
): Promise<CompletionResult> {
  const env = getEnv();
  const providers = getConfiguredProviders();
  if (providers.length === 0) {
    throw new Error(
      "No open-source LLM provider configured. Set GROQ_API_KEY, OPENROUTER_API_KEY, CLOUDFLARE_API_TOKEN, or OLLAMA_BASE_URL."
    );
  }

  const timeoutMs = options.timeoutMs ?? env.RAG_TIMEOUT_MS;
  const errors: string[] = [];

  for (const provider of providers) {
    if (await isCircuitOpen(`llm:${provider.id}`)) {
      errors.push(`${provider.id}: circuit open`);
      continue;
    }

    const maxAttempts = 2;
    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      try {
        const body: Record<string, unknown> = {
          model: provider.model,
          messages: options.messages,
          temperature: options.temperature ?? env.RAG_LLM_TEMPERATURE,
          max_tokens: options.maxTokens ?? 1200,
          stream: false,
        };
        if (options.jsonMode) {
          body.response_format = { type: "json_object" };
        }

        const res = await fetchWithTimeout(
          provider.baseUrl,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              Authorization: `Bearer ${provider.apiKey}`,
              ...(provider.extraHeaders ?? {}),
            },
            body: JSON.stringify(body),
          },
          timeoutMs
        );

        if (!res.ok) {
          const errText = (await res.text()).slice(0, 240);
          if (isRetryableStatus(res.status) && attempt < maxAttempts - 1) {
            const backoff = 300 * 2 ** attempt + Math.random() * 150;
            await sleep(backoff);
            continue;
          }
          await recordFailure(`llm:${provider.id}`);
          errors.push(`${provider.id} (${res.status}): ${errText}`);
          break;
        }

        const data = (await res.json()) as {
          choices?: Array<{ message?: { content?: string } }>;
        };
        const text = data.choices?.[0]?.message?.content?.trim();
        if (!text) {
          await recordFailure(`llm:${provider.id}`);
          errors.push(`${provider.id}: empty completion`);
          break;
        }

        await recordSuccess(`llm:${provider.id}`);
        return { text, provider: provider.id, model: provider.model };
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        if (attempt < maxAttempts - 1) {
          await sleep(250 + Math.random() * 150);
          continue;
        }
        await recordFailure(`llm:${provider.id}`);
        errors.push(`${provider.id}: ${msg}`);
      }
    }
  }

  throw new Error(`All LLM providers failed: ${errors.join(" | ")}`);
}

/**
 * Streams OpenAI-compatible SSE token deltas with automatic provider failover before stream starts.
 */
export async function streamChat(options: CompletionOptions): Promise<{
  provider: ProviderConfig["id"];
  model: string;
  stream: AsyncIterable<string>;
}> {
  const env = getEnv();
  const providers = getConfiguredProviders();
  if (providers.length === 0) {
    throw new Error(
      "No open-source LLM provider configured. Set GROQ_API_KEY, OPENROUTER_API_KEY, CLOUDFLARE_API_TOKEN, or OLLAMA_BASE_URL."
    );
  }

  const timeoutMs = options.timeoutMs ?? env.RAG_TIMEOUT_MS;
  const errors: string[] = [];

  for (const provider of providers) {
    if (await isCircuitOpen(`llm:${provider.id}`)) {
      errors.push(`${provider.id}: circuit open`);
      continue;
    }

    try {
      const res = await fetchWithTimeout(
        provider.baseUrl,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${provider.apiKey}`,
            ...(provider.extraHeaders ?? {}),
          },
          body: JSON.stringify({
            model: provider.model,
            messages: options.messages,
            temperature: options.temperature ?? env.RAG_LLM_TEMPERATURE,
            max_tokens: options.maxTokens ?? 1500,
            stream: true,
          }),
        },
        timeoutMs
      );

      if (!res.ok || !res.body) {
        const errText = (await res.text().catch(() => "")).slice(0, 240);
        await recordFailure(`llm:${provider.id}`);
        errors.push(`${provider.id} (${res.status}): ${errText}`);
        continue;
      }

      await recordSuccess(`llm:${provider.id}`);
      const body = res.body;

      async function* parseSseTokens(): AsyncIterable<string> {
        const reader = body.getReader();
        const decoder = new TextDecoder();
        let buffer = "";

        try {
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });

            const lines = buffer.split(/\r?\n/);
            buffer = lines.pop() ?? "";

            for (const line of lines) {
              const trimmed = line.trim();
              if (!trimmed.startsWith("data:")) continue;
              const payload = trimmed.slice(5).trim();
              if (!payload || payload === "[DONE]") continue;
              try {
                const parsed = JSON.parse(payload) as {
                  choices?: Array<{ delta?: { content?: string } }>;
                };
                const token = parsed.choices?.[0]?.delta?.content;
                if (token) yield token;
              } catch {
                // Ignore partial/keepalive JSON lines
              }
            }
          }
        } finally {
          reader.releaseLock();
        }
      }

      return {
        provider: provider.id,
        model: provider.model,
        stream: parseSseTokens(),
      };
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      await recordFailure(`llm:${provider.id}`);
      errors.push(`${provider.id}: ${msg}`);
    }
  }

  throw new Error(`All streaming LLM providers failed: ${errors.join(" | ")}`);
}
