import { Redis } from "ioredis";
import { config } from "./config.js";
import { logger } from "./logger.js";

// BullMQ requires maxRetriesPerRequest: null on its connections.
// ioredis reconnects on its own; the handler keeps a Redis that is still starting from
// printing "Unhandled error event" stack traces.
export function createRedis(opts = {}) {
  const client = new Redis(config.redisUrl, { maxRetriesPerRequest: null, ...opts });
  let last = "";
  client.on("error", (err) => {
    const msg = err.code || err.message;
    if (msg !== last) logger.warn(`Redis: ${msg} (retrying)`);
    last = msg;
  });
  client.on("ready", () => (last = ""));
  return client;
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
