// End-to-end backend test against real Postgres + Redis and a fake AI service.
// Runs only when TEST_DATABASE_URL is set, e.g.:
//   TEST_DATABASE_URL=postgresql://postgres@localhost:5432/pitchprobe_test REDIS_URL=redis://localhost:6379/15 npm test
import assert from "node:assert/strict";
import http from "node:http";
import { after, before, test } from "node:test";

const enabled = !!process.env.TEST_DATABASE_URL;
let fake, app, request, pool, redis, processJob, getQueue, closeQueue, emitted;

function sse(res, events) {
  res.writeHead(200, { "Content-Type": "text/event-stream" });
  for (const e of events) res.write(`event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`);
  res.end();
}

before(async () => {
  if (!enabled) return;
  fake = http.createServer((req, res) => {
    let body = "";
    req.on("data", (c) => (body += c));
    req.on("end", () => {
      if (req.url.endsWith("/runs")) {
        return sse(res, [
          { type: "run_started" },
          { type: "node_started", node: "market_specialist" },
          { type: "agent_token", node: "market_specialist", text: "thinking" },
          { type: "tool_event", event: "web_search_started", agent: "market", tool: "search_web" },
          { type: "node_completed", node: "market_specialist", update: {} },
          { type: "interrupt", payload: { question: "Approve?", specialist_summaries: ["[MARKET] ok"] } },
        ]);
      }
      if (req.url.endsWith("/resume")) {
        const decision = JSON.parse(body);
        return sse(res, [
          { type: "narrative_token", text: "Great " },
          { type: "narrative_token", text: "team." },
          { type: "completed", status: "completed", final_report: { investment_recommendation: "neutral", decision }, final_summary: "Great team." },
        ]);
      }
      if (req.url.endsWith("/chat")) return sse(res, [{ type: "chat_token", text: "Neutral." }, { type: "chat_completed", answer: "Neutral." }]);
      res.writeHead(404).end();
    });
  });
  await new Promise((r) => fake.listen(0, r));
  Object.assign(process.env, {
    NODE_ENV: "test",
    DATABASE_URL: process.env.TEST_DATABASE_URL,
    AI_SERVICE_URL: `http://127.0.0.1:${fake.address().port}`,
    REDIS_URL: process.env.REDIS_URL || "redis://localhost:6379/15",
  });
  ({ pool } = await import("../src/db.js"));
  await pool.query("DROP SCHEMA public CASCADE; CREATE SCHEMA public;");
  await (await import("../src/migrate.js")).migrate();
  ({ redis } = await import("../src/redis.js"));
  await redis.flushdb();
  ({ processJob } = await import("../src/worker.js"));
  ({ getQueue, closeQueue } = await import("../src/queue.js"));
  emitted = [];
  const io = { to: (room) => ({ emit: (ev, data) => emitted.push({ room, ev, data }) }) };
  app = (await import("../src/app.js")).createApp(io);
  request = (await import("supertest")).default;
});

after(async () => {
  if (!enabled) return;
  await getQueue().obliterate({ force: true });
  await closeQueue();
  await redis.quit();
  await pool.end();
  fake.closeAllConnections();
  fake.close();
});

test("register -> analyze -> approve -> report -> chat", { skip: !enabled }, async () => {
  const reg = await request(app).post("/api/auth/register").send({ email: "Vc@Fund.com", password: "password123" });
  assert.equal(reg.status, 201);
  const auth = { Authorization: `Bearer ${reg.body.token}` };

  const created = await request(app).post("/api/analyses").set(auth).send({ startupName: "Airbnb" });
  assert.equal(created.status, 202);
  const id = created.body.analysis.id;
  const job = await getQueue().getJob(`start-${id}`);
  assert.equal(job.data.startupName, "Airbnb");

  // worker: start run -> pauses at approval
  assert.equal(await processJob(job, { to: () => ({ emit: () => {} }) }), "interrupt");
  let res = await request(app).get(`/api/analyses/${id}`).set(auth);
  assert.equal(res.body.analysis.status, "awaiting_approval");
  assert.equal(res.body.analysis.interrupt.question, "Approve?");
  assert.deepEqual(res.body.events.map((e) => e.type), ["run_started", "node_started", "token_batch", "tool_event", "node_completed", "interrupt"]);

  // chat is closed until completion; other users can't see it
  assert.equal((await request(app).post(`/api/analyses/${id}/chat`).set(auth).send({ message: "hi" })).status, 409);
  const other = await request(app).post("/api/auth/register").send({ email: "x@y.com", password: "password123" });
  assert.equal((await request(app).get(`/api/analyses/${id}`).set({ Authorization: `Bearer ${other.body.token}` })).status, 404);

  // approve with instructions
  res = await request(app).post(`/api/analyses/${id}/resume`).set(auth).send({ action: "instructions", instructions: "be skeptical" });
  assert.equal(res.status, 202);
  assert.equal((await request(app).post(`/api/analyses/${id}/resume`).set(auth).send({ action: "approve" })).status, 409);
  const resumeJob = (await getQueue().getJobs(["waiting"])).find((j) => j.name === "resume");
  assert.equal(await processJob(resumeJob, { to: () => ({ emit: () => {} }) }), "completed");

  res = await request(app).get(`/api/analyses/${id}`).set(auth);
  assert.equal(res.body.analysis.status, "completed");
  assert.equal(res.body.analysis.final_report.decision.instructions, "be skeptical");
  assert.equal(res.body.analysis.final_summary, "Great team.");
  res = await request(app).get(`/api/analyses/${id}`).set(auth);
  assert.equal(res.body.cached, true);
  // token batches keep the thoughts and the memo draft for reloads and replays
  const narrative = res.body.events.filter((e) => e.type === "token_batch" && e.payload.narrative);
  assert.equal(narrative.map((e) => e.payload.text).join(""), "Great team.");

  // export for the demo replay: every stored event with its offset, plus the result
  const exp = await request(app).get(`/api/analyses/${id}/export`).set(auth);
  assert.equal(exp.status, 200);
  assert.equal(exp.body.format, "pitchprobe-run@1");
  assert.equal(exp.body.analysis.final_summary, "Great team.");
  assert.equal(exp.body.events[0].type, "run_started");
  assert.equal(exp.body.events[0].t, 0);
  assert.ok(exp.body.events.every((e, i, all) => i === 0 || e.t >= all[i - 1].t));
  assert.equal(exp.body.events.at(-1).type, "completed");

  res = await request(app).post(`/api/analyses/${id}/chat`).set(auth).send({ message: "Verdict?" });
  assert.equal(res.status, 200);
  assert.equal(res.body.message.content, "Neutral.");
  assert.ok(emitted.some((e) => e.ev === "chat:token" && e.data.text === "Neutral."));
  res = await request(app).get(`/api/analyses/${id}/chat`).set(auth);
  assert.deepEqual(res.body.messages.map((m) => m.role), ["user", "assistant"]);

  res = await request(app).get("/api/analyses").set(auth);
  assert.equal(res.body.analyses[0].recommendation, "neutral");
});


test("a run where every agent hit the rate limit is FAILED, not COMPLETED", { skip: !enabled }, async () => {
  const reg = await request(app).post("/api/auth/register").send({ email: "rl@fund.com", password: "password123" });
  const auth = { Authorization: `Bearer ${reg.body.token}` };
  const id = (await request(app).post("/api/analyses").set(auth).send({ startupName: "Airbnb" })).body.analysis.id;
  const health = {
    outcome: "failed",
    reason: "Every specialist agent failed, so there is no evidence to base a memo on. The LLM provider's rate limit was hit: wait a minute and run it again.",
    failed_agents: ["market", "risk", "team"], succeeded_agents: [], errors: ["market: RateLimitError 429"], rate_limited: true,
  };
  async function* fakeStream() {
    yield { type: "run_started" };
    yield { type: "completed", status: "completed", final_report: null, final_summary: "[Synthesis failed]", health };
  }
  const job = await getQueue().getJob(`start-${id}`);
  await processJob(job, { to: () => ({ emit: () => {} }) }, { streamEvents: fakeStream });
  const res = await request(app).get(`/api/analyses/${id}`).set(auth);
  assert.equal(res.body.analysis.status, "failed");
  assert.equal(res.body.analysis.health.rate_limited, true);
  assert.match(res.body.analysis.error, /rate limit/);
  const list = await request(app).get("/api/analyses").set(auth);
  assert.match(list.body.analyses[0].reason, /rate limit/);
  assert.equal((await request(app).post(`/api/analyses/${id}/chat`).set(auth).send({ message: "hi" })).status, 409);
});
