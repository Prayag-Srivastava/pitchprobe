import pg from "pg";
import { config } from "./config.js";

export const pool = new pg.Pool({
  connectionString: config.databaseUrl,
  max: 10,
  ssl: process.env.DATABASE_SSL === "true" ? { rejectUnauthorized: false } : undefined,
});

export const query = (text, params) => pool.query(text, params);

export async function one(text, params) {
  const { rows } = await pool.query(text, params);
  return rows[0] ?? null;
}

/**
 * Wait until Postgres accepts connections. In Docker the DB (or its DNS name) can lag behind
 * this container, so retry with backoff instead of crashing on the first ENOTFOUND/ECONNREFUSED.
 */
export async function waitForDb({ attempts = Number(process.env.DB_CONNECT_RETRIES || 30), log = console } = {}) {
  for (let i = 1; ; i++) {
    try {
      const client = await pool.connect();
      client.release();
      return;
    } catch (err) {
      if (i >= attempts) throw err;
      const delay = Math.min(1000 * i, 5000);
      log.warn?.(`Postgres not reachable (${err.code || err.message}); retry ${i}/${attempts} in ${delay} ms`);
      await new Promise((r) => setTimeout(r, delay));
    }
  }
}
