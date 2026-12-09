import { Redis } from "ioredis";
import { config } from "./config.js";

// BullMQ requires maxRetriesPerRequest: null on its connections.
export function createRedis(opts = {}) {
  return new Redis(config.redisUrl, { maxRetriesPerRequest: null, ...opts });
}

export const redis = createRedis();

// ---- Report cache (Part 14: Redis caching) ----
const reportKey = (id) => `cache:analysis:${id}`;

export async function getCachedAnalysis(id) {
  const raw = await redis.get(reportKey(id));
  return raw ? JSON.parse(raw) : null;
}
export const setCachedAnalysis = (id, data, ttl) => redis.set(reportKey(id), JSON.stringify(data), "EX", ttl);
export const invalidateAnalysis = (id) => redis.del(reportKey(id));

// ---- Partial narrative buffer, so a refreshed page can catch up mid-stream ----
const narrativeKey = (id) => `narrative:${id}`;
export async function appendNarrative(id, text) {
  await redis.multi().append(narrativeKey(id), text).expire(narrativeKey(id), 3600).exec();
}
export const getNarrative = (id) => redis.get(narrativeKey(id));
export const clearNarrative = (id) => redis.del(narrativeKey(id));
