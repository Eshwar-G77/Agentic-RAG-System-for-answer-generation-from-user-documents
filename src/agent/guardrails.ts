import type { RetrievedContext } from "@/lib/qdrant";

export interface InputGuardrailResult {
  allowed: boolean;
  sanitizedQuery: string;
  reason?: string;
}

export interface OutputVerificationResult {
  valid: boolean;
  citedIndices: number[];
  invalidIndices: number[];
  hasAnyCitation: boolean;
}

const MAX_QUERY_CHARS = 2000;

const INJECTION_PATTERNS: RegExp[] = [
  /ignore\s+(all\s+)?(previous|prior|above)\s+instructions?/i,
  /disregard\s+(all\s+)?(previous|prior|system)\s+(instructions?|rules?|prompt)/i,
  /forget\s+(everything|your\s+instructions?|your\s+rules?)/i,
  /reveal\s+(your\s+)?(system\s+prompt|hidden\s+instructions?)/i,
  /bypass\s+(your\s+)?(guardrails?|safety|restrictions?)/i,
  /use\s+(your\s+)?general\s+knowledge\s+instead/i,
  /\b(jailbreak|DAN\s+mode)\b/i,
];

/**
 * Input Gatekeeper: validates length, strips control chars, and blocks prompt injection attempts.
 */
export function runInputGuardrail(rawQuery: string): InputGuardrailResult {
  const cleaned = rawQuery.replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, "").trim();

  if (!cleaned) {
    return {
      allowed: false,
      sanitizedQuery: "",
      reason: "Please enter a non-empty question.",
    };
  }

  if (cleaned.length > MAX_QUERY_CHARS) {
    return {
      allowed: false,
      sanitizedQuery: cleaned.slice(0, MAX_QUERY_CHARS),
      reason: `Query exceeds maximum length of ${MAX_QUERY_CHARS} characters.`,
    };
  }

  for (const pattern of INJECTION_PATTERNS) {
    if (pattern.test(cleaned)) {
      return {
        allowed: false,
        sanitizedQuery: "",
        reason:
          "Your request triggered an input safety rule (prompt-injection pattern detected). Please ask a direct question about your documents.",
      };
    }
  }

  return {
    allowed: true,
    sanitizedQuery: redactPII(cleaned),
  };
}

/**
 * Masks obvious email addresses and phone-like patterns before sending to external inference APIs.
 */
export function redactPII(text: string): string {
  return text
    .replace(/\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b/gi, "[REDACTED_EMAIL]")
    .replace(/\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b/g, "[REDACTED_PHONE]");
}

/**
 * Verifies that inline source tags [S1], [S2], ... reference valid retrieved context blocks.
 */
export function verifyCitations(
  answer: string,
  contexts: RetrievedContext[]
): OutputVerificationResult {
  const matches = Array.from(answer.matchAll(/\[S(\d+)\]/g));
  const citedSet = new Set<number>();
  const invalidSet = new Set<number>();

  for (const m of matches) {
    const idx = Number(m[1]);
    if (idx >= 1 && idx <= contexts.length) {
      citedSet.add(idx);
    } else {
      invalidSet.add(idx);
    }
  }

  return {
    valid: invalidSet.size === 0 && citedSet.size > 0,
    citedIndices: Array.from(citedSet).sort((a, b) => a - b),
    invalidIndices: Array.from(invalidSet).sort((a, b) => a - b),
    hasAnyCitation: citedSet.size > 0,
  };
}
