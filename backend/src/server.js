import http from "node:http";
import { createApp } from "./app.js";
import { config } from "./config.js";
import { pool } from "./db.js";
import { logger } from "./logger.js";
import { migrate } from "./migrate.js";
import { createSocketServer } from "./socket.js";

await migrate();

const server = http.createServer();
const io = createSocketServer(server);
server.on("request", createApp(io));
server.listen(config.port, () => logger.info(`PitchProbe API listening on :${config.port}`));

for (const sig of ["SIGTERM", "SIGINT"]) {
  process.on(sig, () => {
    logger.info(`${sig} received, shutting down`);
    io.close();
    server.close(() => pool.end().then(() => process.exit(0)));
    setTimeout(() => process.exit(1), 10_000).unref();
  });
}
