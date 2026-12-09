// Socket.io server (Part 12). Redis adapter lets the worker process broadcast into these rooms.
import { createAdapter } from "@socket.io/redis-adapter";
import { Server } from "socket.io";
import { verifyToken } from "./auth.js";
import { config } from "./config.js";
import { one } from "./db.js";
import { room } from "./events.js";
import { logger } from "./logger.js";
import { createRedis } from "./redis.js";

export function createSocketServer(httpServer) {
  const io = new Server(httpServer, { cors: { origin: config.corsOrigins, credentials: true } });
  const pub = createRedis();
  const sub = pub.duplicate();
  io.adapter(createAdapter(pub, sub));

  io.use((socket, next) => {
    try {
      socket.data.user = verifyToken(socket.handshake.auth?.token || "");
      next();
    } catch {
      next(new Error("unauthorized"));
    }
  });

  io.on("connection", (socket) => {
    socket.on("analysis:subscribe", async ({ analysisId } = {}, ack = () => {}) => {
      try {
        const owned = await one("SELECT 1 FROM analyses WHERE id = $1 AND user_id = $2", [analysisId, socket.data.user.id]);
        if (!owned) return ack({ ok: false, error: "not found" });
        await socket.join(room(analysisId));
        ack({ ok: true });
      } catch (err) {
        logger.warn({ err }, "subscribe failed");
        ack({ ok: false, error: "bad request" });
      }
    });
    socket.on("analysis:unsubscribe", ({ analysisId } = {}) => socket.leave(room(analysisId)));
  });

  return io;
}
