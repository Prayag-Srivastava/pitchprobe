#!/usr/bin/env node
// Save a finished analysis as the demo run the landing page's "Watch demo" button replays.
//
//   node scripts/export-run.js                 # latest finished analysis
//   node scripts/export-run.js <analysis-id>   # a specific one
//   node scripts/export-run.js <id> out.json   # somewhere else
//
// With Docker:  docker compose exec backend node scripts/export-run.js > frontend/public/demo/run.json
// (when the output path is "-" or stdout is not a terminal, the JSON goes to stdout).
import { mkdir, writeFile } from "node:fs/promises";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { one, pool } from "../src/db.js";
import { exportRun } from "../src/runExport.js";

const here = dirname(fileURLToPath(import.meta.url));
const [id, outArg] = process.argv.slice(2);
const toStdout = outArg === "-" || (!outArg && !process.stdout.isTTY);
const out = resolve(outArg && outArg !== "-" ? outArg : resolve(here, "../../frontend/public/demo/run.json"));

const FINISHED = "('completed', 'degraded', 'failed', 'rejected')";
const analysis = id && id !== "latest"
  ? await one("SELECT * FROM analyses WHERE id = $1", [id])
  : await one(`SELECT * FROM analyses WHERE status IN ${FINISHED} ORDER BY completed_at DESC NULLS LAST LIMIT 1`);

if (!analysis) {
  console.error(id ? `No analysis ${id}.` : "No finished analysis yet. Run one first.");
  process.exit(1);
}
const run = await exportRun(analysis);
const json = JSON.stringify(run, null, 1);
if (toStdout) {
  process.stdout.write(json + "\n");
} else {
  await mkdir(dirname(out), { recursive: true });
  await writeFile(out, json + "\n");
  console.error(`Saved ${run.events.length} events of "${analysis.startup_name}" (${analysis.status}) to ${out}`);
}
await pool.end();
