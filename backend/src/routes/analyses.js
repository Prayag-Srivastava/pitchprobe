import { Router } from "express";
import rateLimit from "express-rate-limit";
import { z } from "zod";
import { AiServiceError, streamEvents } from "../aiClient.js";
import { requireAuth } from "../auth.js";
import { config } from "../config.js";
import { one, query } from "../db.js";
import { room } from "../events.js";
import { CHAT_STATUSES, TERMINAL_STATUSES } from "../outcome.js";
import { enqueueResume, enqueueStart } from "../queue.js";
import { exportRun } from "../runExport.js";
import { getCachedAnalysis, getNarrative, setCachedAnalysis } from "../redis.js";

const TERMINAL = TERMINAL_STATUSES;
const uuid = z.uuid();

const createBody = z.object({ startupName: z.string().trim().min(1).max(100) });
const resumeBody = z.object({
  action: z.enum(["approve", "instructions", "edit", "reject"]),
  instructions: z.string().trim().max(4000).optional(),
  edits: z.record(z.string(), z.record(z.string(), z.unknown())).optional(),
});
const chatBody = z.object({ message: z.string().trim().min(1).max(4000) });

export function analysesRouter(io) {
  const r = Router();
  r.use(requireAuth);

  // Load the analysis by :id, scoped to the caller. 404 for other users' analyses.
  r.param("id", async (req, res, next, id) => {
    if (!uuid.safeParse(id).success) return res.status(404).json({ error: "not found" });
    req.analysis = await one("SELECT * FROM analyses WHERE id = $1 AND user_id = $2", [id, req.user.id]);
    if (!req.analysis) return res.status(404).json({ error: "not found" });
    next();
  });

  r.get("/", async (req, res) => {
    const { rows } = await query(
      `SELECT id, startup_name, status, created_at, completed_at,
              final_report->>'investment_recommendation' AS recommendation,
              COALESCE(health->>'reason', error) AS reason
         FROM analyses WHERE user_id = $1 ORDER BY created_at DESC LIMIT 100`,
      [req.user.id],
    );
    res.json({ analyses: rows });
  });

  // Each new analysis costs several LLM + search calls: cap it per user.
  const createLimiter = rateLimit({
    windowMs: 60 * 60 * 1000,
    limit: Number(process.env.ANALYSES_PER_HOUR || 20),
    keyGenerator: (req) => req.user.id,
    standardHeaders: "draft-8",
    legacyHeaders: false,
  });

  r.post("/", createLimiter, async (req, res) => {
    const parsed = createBody.safeParse(req.body);
    if (!parsed.success) return res.status(400).json({ error: "startupName is required (max 100 chars)" });
    const analysis = await one(
      "INSERT INTO analyses(user_id, startup_name) VALUES ($1, $2) RETURNING *",
      [req.user.id, parsed.data.startupName],
    );
    await enqueueStart(analysis.id, { startupName: analysis.startup_name, userId: req.user.id });
    res.status(202).json({ analysis });
  });

  r.get("/:id", async (req, res) => {
    const a = req.analysis;
    if (TERMINAL.has(a.status)) {
      const cached = await getCachedAnalysis(a.id);
      if (cached) return res.json({ ...cached, cached: true });
    }
    const { rows: events } = await query(
      "SELECT id, type, node, payload, created_at FROM agent_events WHERE analysis_id = $1 ORDER BY id",
      [a.id],
    );
    const body = { analysis: a, events, narrative: TERMINAL.has(a.status) ? null : await getNarrative(a.id) };
    if (TERMINAL.has(a.status)) await setCachedAnalysis(a.id, body, config.reportCacheTtlSec);
    res.json(body);
  });

  // The run as JSON (events + result), for the demo replay: save it as frontend/public/demo/run.json.
  r.get("/:id/export", async (req, res) => {
    if (!TERMINAL.has(req.analysis.status)) return res.status(409).json({ error: "export is available when the run has finished" });
    res.json(await exportRun(req.analysis));
  });

  r.post("/:id/resume", async (req, res) => {
    const parsed = resumeBody.safeParse(req.body);
    if (!parsed.success) return res.status(400).json({ error: "invalid decision", issues: parsed.error.issues });
    const { action, instructions, edits } = parsed.data;
    if (action === "instructions" && !instructions) return res.status(400).json({ error: "instructions required" });
    // Conditional update = idempotent against double clicks / two tabs.
    const claimed = await one(
      "UPDATE analyses SET status = 'resuming', interrupt = NULL, updated_at = now() WHERE id = $1 AND status = 'awaiting_approval' RETURNING id",
      [req.analysis.id],
    );
    if (!claimed) return res.status(409).json({ error: `analysis is ${req.analysis.status}, not awaiting approval` });
    await query(
      "INSERT INTO approvals(analysis_id, user_id, action, instructions, edits) VALUES ($1, $2, $3, $4, $5)",
      [req.analysis.id, req.user.id, action, instructions ?? null, edits ? JSON.stringify(edits) : null],
    );
    io.to(room(req.analysis.id)).emit("analysis:status", { analysisId: req.analysis.id, status: "resuming" });
    await enqueueResume(req.analysis.id, { action, instructions, edits });
    res.status(202).json({ ok: true, status: "resuming" });
  });

  r.get("/:id/chat", async (req, res) => {
    const { rows } = await query(
      "SELECT id, role, content, created_at FROM chat_messages WHERE analysis_id = $1 ORDER BY id",
      [req.analysis.id],
    );
    res.json({ messages: rows });
  });

  // Chat is interactive, so it bypasses the queue: stream tokens over the socket, return the full answer.
  r.post("/:id/chat", async (req, res) => {
    const parsed = chatBody.safeParse(req.body);
    if (!parsed.success) return res.status(400).json({ error: "message required" });
    if (!CHAT_STATUSES.has(req.analysis.status)) return res.status(409).json({ error: "chat opens when the analysis completes" });
    const id = req.analysis.id;
    await query("INSERT INTO chat_messages(analysis_id, role, content) VALUES ($1, 'user', $2)", [id, parsed.data.message]);
    let answer = "";
    try {
      for await (const ev of streamEvents(`/threads/${id}/chat`, { message: parsed.data.message })) {
        if (ev.type === "chat_token") io.to(room(id)).emit("chat:token", { analysisId: id, text: ev.text });
        else if (ev.type === "chat_completed") answer = ev.answer;
        else if (ev.type === "error") throw new Error(ev.message);
      }
    } catch (err) {
      const status = err instanceof AiServiceError ? 502 : 500;
      return res.status(status).json({ error: `chat failed: ${err.message}` });
    }
    const msg = await one(
      "INSERT INTO chat_messages(analysis_id, role, content) VALUES ($1, 'assistant', $2) RETURNING id, role, content, created_at",
      [id, answer],
    );
    io.to(room(id)).emit("chat:done", { analysisId: id, message: msg });
    res.json({ message: msg });
  });

  r.delete("/:id", async (req, res) => {
    // NOTE: LangGraph checkpoints for this thread stay in the checkpoint tables (cheap, useful for audit).
    await query("DELETE FROM analyses WHERE id = $1", [req.analysis.id]);
    res.status(204).end();
  });

  return r;
}
