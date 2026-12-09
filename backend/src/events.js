// Turns AI-service stream events into DB writes + Socket.io broadcasts.
// Used by the worker (analysis runs). `emitter` is anything with .to(room).emit(): io or a redis Emitter.
import { query } from "./db.js";
import { describeError, statusForCompletion, TERMINAL_STATUSES } from "./outcome.js";
import { appendNarrative, clearNarrative, invalidateAnalysis } from "./redis.js";

export const room = (analysisId) => `analysis:${analysisId}`;

// Tokens are high-volume and ephemeral: broadcast, don't persist row-by-row.
const EPHEMERAL = new Set(["agent_token", "narrative_token"]);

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
  if (!EPHEMERAL.has(type)) {
    await query("INSERT INTO agent_events(analysis_id, type, node, payload) VALUES ($1, $2, $3, $4)", [
      analysisId,
      type,
      event.node ?? event.agent ?? null,
      JSON.stringify(event),
    ]);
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
