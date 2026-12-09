import cors from "cors";
import express from "express";
import rateLimit from "express-rate-limit";
import helmet from "helmet";
import { pinoHttp } from "pino-http";
import { health as aiHealth } from "./aiClient.js";
import { authRouter } from "./auth.js";
import { config } from "./config.js";
import { pool } from "./db.js";
import { logger } from "./logger.js";
import { redis } from "./redis.js";
import { analysesRouter } from "./routes/analyses.js";
import { documentsRouter } from "./routes/documents.js";

export function createApp(io) {
  const app = express();
  app.set("trust proxy", 1); // behind Render/Railway proxies
  app.use(helmet());
  app.use(cors({ origin: config.corsOrigins, credentials: true }));
  app.use(express.json({ limit: "1mb" }));
  if (process.env.NODE_ENV !== "test") app.use(pinoHttp({ logger, autoLogging: { ignore: (req) => req.url === "/health" } }));

  app.get("/health", async (_req, res) => {
    const checks = {};
    await Promise.all([
      pool.query("SELECT 1").then(() => (checks.postgres = "ok"), (e) => (checks.postgres = e.message)),
      redis.ping().then(() => (checks.redis = "ok"), (e) => (checks.redis = e.message)),
      aiHealth().then(() => (checks.ai = "ok"), (e) => (checks.ai = e.message)),
    ]);
    const ok = checks.postgres === "ok" && checks.redis === "ok";
    res.status(ok ? 200 : 503).json({ ok, checks });
  });

  app.use("/api/auth", rateLimit({ windowMs: 15 * 60 * 1000, limit: 50 }), authRouter);
  app.use("/api/analyses", analysesRouter(io));
  app.use("/api/documents", documentsRouter);

  app.use((_req, res) => res.status(404).json({ error: "not found" }));
  // Express 5 forwards async errors here.
  app.use((err, req, res, _next) => {
    if (err.code === "LIMIT_FILE_SIZE") return res.status(413).json({ error: "file too large" });
    (req.log ?? logger).error({ err }, "unhandled error");
    res.status(500).json({ error: "internal error" });
  });
  return app;
}
