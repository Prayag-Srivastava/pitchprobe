import { Queue } from "bullmq";
import { createRedis } from "./redis.js";

export const QUEUE_NAME = "analysis";

let queue;
export function getQueue() {
  queue ??= new Queue(QUEUE_NAME, {
    connection: createRedis(),
    defaultJobOptions: {
      attempts: 1, // a graph run is not idempotent; failures are surfaced, not retried blindly
      removeOnComplete: { age: 24 * 3600, count: 1000 },
      removeOnFail: { age: 7 * 24 * 3600 },
    },
  });
  return queue;
}

export const enqueueStart = (analysisId, data) =>
  getQueue().add("start", { analysisId, ...data }, { jobId: `start-${analysisId}` });

export const enqueueResume = (analysisId, data) =>
  getQueue().add("resume", { analysisId, ...data }, { jobId: `resume-${analysisId}-${Date.now()}` });

export async function closeQueue() {
  if (!queue) return;
  const conn = queue.opts.connection;
  await queue.close();
  await conn.quit?.();
  queue = undefined;
}
