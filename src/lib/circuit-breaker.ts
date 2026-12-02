import { Redis } from "@upstash/redis";
import { getEnv } from "./env";

interface CircuitState {
  failures: number;
  openUntil: number;
}

const FAILURE_THRESHOLD = 3;
const COOLDOWN_MS = 60_000;

const memoryCircuits = new Map<string, CircuitState>();
let redisClient: Redis | null | undefined;

function getRedis(): Redis | null {
  if (redisClient !== undefined) return redisClient;
  const env = getEnv();
  if (env.UPSTASH_REDIS_REST_URL && env.UPSTASH_REDIS_REST_TOKEN) {
    redisClient = new Redis({
      url: env.UPSTASH_REDIS_REST_URL,
      token: env.UPSTASH_REDIS_REST_TOKEN,
    });
  } else {
    redisClient = null;
  }
  return redisClient;
}

/**
 * Checks whether a provider circuit is currently open (skipping calls during cooldown).
 * Falls back gracefully to in-memory state if Redis is unavailable.
 */
export async function isCircuitOpen(key: string): Promise<boolean> {
  const now = Date.now();
  const mem = memoryCircuits.get(key);
  if (mem && mem.openUntil > now) {
    return true;
  }

  const redis = getRedis();
  if (!redis) return false;

  try {
    const openUntil = await redis.get<number>(`cb:open:${key}`);
    if (typeof openUntil === "number" && openUntil > now) {
      memoryCircuits.set(key, { failures: FAILURE_THRESHOLD, openUntil });
      return true;
    }
  } catch {
    // Degrade gracefully if Redis is unreachable
  }
  return false;
}

/**
 * Records a provider failure and opens the circuit once FAILURE_THRESHOLD is reached.
 */
export async function recordFailure(key: string): Promise<void> {
  const now = Date.now();
  const current = memoryCircuits.get(key) ?? { failures: 0, openUntil: 0 };
  const failures = current.failures + 1;
  const openUntil = failures >= FAILURE_THRESHOLD ? now + COOLDOWN_MS : 0;
  memoryCircuits.set(key, { failures, openUntil });

  const redis = getRedis();
  if (!redis) return;

  try {
    const count = await redis.incr(`cb:fail:${key}`);
    await redis.expire(`cb:fail:${key}`, 120);
    if (count >= FAILURE_THRESHOLD) {
      await redis.set(`cb:open:${key}`, now + COOLDOWN_MS, {
        px: COOLDOWN_MS,
      });
    }
  } catch {
    // Graceful degradation
  }
}

/**
 * Resets failure counters after a successful provider response.
 */
export async function recordSuccess(key: string): Promise<void> {
  memoryCircuits.delete(key);
  const redis = getRedis();
  if (!redis) return;

  try {
    await redis.del(`cb:fail:${key}`, `cb:open:${key}`);
  } catch {
    // Graceful degradation
  }
}

/**
 * Returns whether Upstash Redis is configured and reachable.
 */
export async function checkRedisHealth(): Promise<{
  configured: boolean;
  healthy: boolean;
}> {
  const redis = getRedis();
  if (!redis) return { configured: false, healthy: false };
  try {
    await redis.ping();
    return { configured: true, healthy: true };
  } catch {
    return { configured: true, healthy: false };
  }
}
