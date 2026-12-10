// Export a finished analysis as a self-contained JSON run: its stored events (with their
// timing) and the final result. The frontend's /demo page replays this file through the
// live war room UI, with no backend and no API calls.
import { query } from "./db.js";

export const RUN_FORMAT = "pitchprobe-run@1";

export function buildRunExport(analysis, rows) {
  const first = rows.length ? new Date(rows[0].created_at).getTime() : 0;
  return {
    format: RUN_FORMAT,
    exported_at: new Date().toISOString(),
    source: "recorded",
    analysis: {
      startup_name: analysis.startup_name,
      status: analysis.status,
      final_report: analysis.final_report ?? null,
      final_summary: analysis.final_summary ?? null,
      health: analysis.health ?? null,
      error: analysis.error ?? null,
      created_at: analysis.created_at,
      completed_at: analysis.completed_at ?? null,
    },
    events: rows.map((r) => ({ ...r.payload, t: new Date(r.created_at).getTime() - first })),
  };
}

export async function exportRun(analysis) {
  const { rows } = await query(
    "SELECT payload, created_at FROM agent_events WHERE analysis_id = $1 ORDER BY id",
    [analysis.id],
  );
  return buildRunExport(analysis, rows);
}
