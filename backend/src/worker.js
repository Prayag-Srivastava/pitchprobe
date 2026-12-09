// BullMQ worker (Part 12): runs analysis jobs against the AI service and fans events out.
// Runs as its own process so long LLM runs never block the API server.
import { Emitter } from "@socket.io/redis-emitter";
import { Worker } from "bullmq";
import { AiServiceError, getThread, streamEvents } from "./aiClient.js";
import { config } from "./config.js";
import { pool } from "./db.js";
import { handleEvent, setStatus } from "./events.js";
import { describeError, statusForCompletion } from "./outcome.js";
import { logger } from "./logger.js";
import { migrate } from "./migrate.js";
import { QUEUE_NAME } from "./queue.js";
import { createRedis } from "./redis.js";

export async function processJob(job, emitter, deps = { streamEvents, getThread }) {
  const { analysisId } = job.data;
  const log = logger.child({ analysisId, job: job.name });
  let path, body;
  if (job.name === "start") {
    path = `/threads/${analysisId}/runs`;
    body = { startup_name: job.data.startupName, user_id: job.data.userId };
    await setStatus(emitter, analysisId, "running");
  } else if (job.name === "resume") {
    path = `/threads/${analysisId}/resume`;
    body = { action: job.data.action, instructions: job.data.instructions, edits: job.data.edits };
  } else {
    throw new Error(`unknown job ${job.name}`);
  }

  try {
    let outcome = null;
    for await (const event of deps.streamEvents(path, body)) {
      outcome = (await handleEvent(emitter, analysisId, event)) ?? outcome;
    }
    if (!outcome) throw new Error("AI service stream ended without a result");
    log.info({ outcome }, "job finished");
    return outcome;
  } catch (err) {
    // 409 = thread already ran (e.g. a stalled job was retried): sync our row from the checkpoint.
    if (err instanceof AiServiceError && err.status === 409) {
      const state = await deps.getThread(analysisId);
      if (state && state.status !== "running") {
        const status =
          state.status === "stalled" ? "failed"
          : state.status === "completed" ? statusForCompletion(state.status, state.health)
          : state.status;
        await setStatus(emitter, analysisId, status, {
          interrupt: state.interrupt ?? null,
          final_report: state.final_report ?? null,
          final_summary: state.final_summary ?? null,
          health: state.health ?? null,
        });
        return `synced:${status}`;
      }
    }
    log.error({ err }, "job failed");
    await setStatus(emitter, analysisId, "failed", { error: describeError(err.message) });
    throw err;
  }
}

async function main() {
  await migrate();
  const emitter = new Emitter(createRedis());
  const worker = new Worker(QUEUE_NAME, (job) => processJob(job, emitter), {
    connection: createRedis(),
    concurrency: config.workerConcurrency,
    lockDuration: 60_000,
  });
  worker.on("failed", (job, err) => logger.warn({ id: job?.id, err: err.message }, "job failed"));
  logger.info(`Worker listening on queue "${QUEUE_NAME}" (concurrency ${config.workerConcurrency})`);
  for (const sig of ["SIGTERM", "SIGINT"]) {
    process.on(sig, async () => {
      await worker.close();
      await pool.end();
      process.exit(0);
    });
  }
}

if (process.argv[1]?.endsWith("worker.js")) main().catch((err) => { logger.error(err); process.exit(1); });
