// Turns AI-service stream events into DB writes + Socket.io broadcasts.
// Used by the worker (analysis runs). `emitter` is anything with .to(room).emit(): io or a redis Emitter.
import { query } from "./db.js";
import { describeError, statusForCompletion, TERMINAL_STATUSES } from "./outcome.js";
import { appendNarrative, clearNarrative, invalidateAnalysis } from "./redis.js";

export const room = (analysisId) => `analysis:${analysisId}`;

// Tokens are high-volume: broadcast each one, but persist them in batches ("token_batch"
// rows, one per agent every ~1.5 s or 800 chars), so a reloaded page and a demo replay can
// show the agents' thoughts and the memo draft, not only the outcomes.
const EPHEMERAL = new Set(["agent_token", "narrative_token"]);
const BATCH_MAX_CHARS = 800;
const BATCH_MAX_MS = 1500;
const buffers = new Map(); // analysisId -> Map(key -> { node, narrative, text, count, since })

async function insertEvent(analysisId, type, node, payload) {
  await query("INSERT INTO agent_events(analysis_id, type, node, payload) VALUES ($1, $2, $3, $4)", [
    analysisId,
    type,
    node,
    JSON.stringify(payload),
  ]);
}

async function writeBatch(analysisId, b) {
  if (!b.text) return;
  const payload = { type: "token_batch", node: b.node, text: b.text, count: b.count };
  if (b.narrative) payload.narrative = true;
  await insertEvent(analysisId, "token_batch", b.node, payload);
}

/** Persist every buffered token batch of an analysis (before any other event, to keep order). */
export async function flushTokens(analysisId) {
  const byKey = buffers.get(analysisId);
  if (!byKey) return;
  buffers.delete(analysisId);
  for (const b of byKey.values()) await writeBatch(analysisId, b);
}

async function bufferToken(analysisId, event, now = Date.now()) {
  const narrative = event.type === "narrative_token";
  const node = narrative ? "synthesizer" : event.node ?? null;
  const key = `${narrative ? "n" : "a"}|${node}`;
  let byKey = buffers.get(analysisId);
  if (!byKey) buffers.set(analysisId, (byKey = new Map()));
  let b = byKey.get(key);
  if (!b) byKey.set(key, (b = { node, narrative, text: "", count: 0, since: now }));
  b.text += event.text ?? "";
  b.count += 1;
  if (b.text.length >= BATCH_MAX_CHARS || now - b.since >= BATCH_MAX_MS) {
    byKey.delete(key);
    await writeBatch(analysisId, b);
  }
}

export async function setStatus(emitter, analysisId, status, fields = {}) {
  const sets = ["status = $2", "updated_at = now()"];
  const params = [analysisId, status];
  for (const [col, val] of Object.entries(fields)) {
    params.push(["interrupt", "final_report", "health"].includes(col) ? JSON.stringify(val) : val);
    sets.push(`${col} = $${params.length}`);
  }
  if (TERMINAL_STATUSES.has(status)) sets.push("completed_at = now()");
  await query(`UPDATE analyses SET ${sets.join(", ")} WHERE id = $1`, params);
  await invalidateAnalysis(analysisId);
  emitter.to(room(analysisId)).emit("analysis:status", { analysisId, status, ...fields });
}

/** Handle one event. Returns "interrupt" | "completed" | "error" for terminal events, else null. */
export async function handleEvent(emitter, analysisId, event) {
  const { type } = event;
  if (type === "narrative_token") await appendNarrative(analysisId, event.text);
  if (EPHEMERAL.has(type)) {
    await bufferToken(analysisId, event);
  } else {
    await flushTokens(analysisId);
    await insertEvent(analysisId, type, event.node ?? event.agent ?? null, event);
  }
  emitter.to(room(analysisId)).emit("analysis:event", { analysisId, ...event });

  if (type === "interrupt") {
    await setStatus(emitter, analysisId, "awaiting_approval", { interrupt: event.payload ?? null });
    return "interrupt";
  }
  if (type === "completed") {
    const health = event.health ?? null;
    const status = statusForCompletion(event.status, health);
    await setStatus(emitter, analysisId, status, {
      interrupt: null,
      final_report: event.final_report ?? null,
      final_summary: event.final_summary ?? event.validation_message ?? null,
      health,
      error: status === "failed" ? health?.reason ?? null : null,
    });
    await clearNarrative(analysisId);
    return "completed";
  }
  if (type === "error") {
    await setStatus(emitter, analysisId, "failed", { error: describeError(event.message, event.rate_limited) });
    return "error";
  }
  return null;
}
