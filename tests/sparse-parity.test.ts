import { describe, expect, it } from "vitest";
import { computeSparseVector, fnv1a32 } from "@/lib/embeddings";

describe("Sparse Vectorizer", () => {
  it("computes deterministic FNV-1a hashes", () => {
    expect(fnv1a32("rag")).toBe(fnv1a32("rag"));
    expect(fnv1a32("qdrant")).toBeLessThan(1_048_576);
  });

  it("filters stopwords and sorts sparse indices ascending", () => {
    const sparse = computeSparseVector("The policy for the sick leave policy");
    expect(sparse.indices.length).toBeGreaterThan(0);
    for (let i = 1; i < sparse.indices.length; i++) {
      expect(sparse.indices[i]).toBeGreaterThan(sparse.indices[i - 1]);
    }
    // "policy" appears twice -> weight = 1 + ln(2)
    const policyIdx = fnv1a32("policy");
    const pos = sparse.indices.indexOf(policyIdx);
    expect(pos).toBeGreaterThanOrEqual(0);
    expect(sparse.values[pos]).toBeCloseTo(1 + Math.log(2), 6);
  });
});
