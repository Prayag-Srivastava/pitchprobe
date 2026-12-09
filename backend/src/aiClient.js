// HTTP client for the Python AI service (Part 12: inter-service communication).
import { config } from "./config.js";

export class AiServiceError extends Error {
  constructor(status, body) {
    super(`AI service ${status}: ${typeof body === "string" ? body : JSON.stringify(body)}`);
    this.status = status;
    this.body = body;
  }
}

function headers(extra = {}) {
  return config.aiServiceKey ? { "X-Internal-Key": config.aiServiceKey, ...extra } : extra;
}

async function check(res) {
  if (res.ok) return res;
  let body;
  try { body = await res.json(); } catch { body = await res.text().catch(() => ""); }
  throw new AiServiceError(res.status, body?.detail ?? body);
}

/** Incremental SSE parser: feed text chunks, get back parsed `data:` JSON payloads. */
export function createSseParser() {
  let buffer = "";
  return function feed(chunk) {
    buffer += chunk.replace(/\r\n/g, "\n");
    const out = [];
    let idx;
    while ((idx = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      const data = block
        .split("\n")
        .filter((l) => l.startsWith("data:"))
        .map((l) => l.slice(5).replace(/^ /, ""))
        .join("\n");
      if (data) {
        try { out.push(JSON.parse(data)); } catch { /* ignore malformed frame */ }
      }
    }
    return out;
  };
}

/** POST to an SSE endpoint and yield events as they arrive. */
export async function* streamEvents(path, body, { signal } = {}) {
  const res = await check(
    await fetch(`${config.aiServiceUrl}${path}`, {
      method: "POST",
      headers: headers({ "Content-Type": "application/json", Accept: "text/event-stream" }),
      body: JSON.stringify(body),
      signal,
    }),
  );
  const feed = createSseParser();
  const decoder = new TextDecoder();
  for await (const chunk of res.body) {
    for (const event of feed(decoder.decode(chunk, { stream: true }))) yield event;
  }
}

export async function getThread(threadId) {
  const res = await fetch(`${config.aiServiceUrl}/threads/${threadId}`, { headers: headers() });
  if (res.status === 404) return null;
  return (await check(res)).json();
}

export async function uploadDocument(buffer, filename, documentName) {
  const form = new FormData();
  form.append("file", new Blob([buffer], { type: "application/pdf" }), filename);
  form.append("document_name", documentName);
  const res = await fetch(`${config.aiServiceUrl}/documents`, { method: "POST", headers: headers(), body: form });
  return (await check(res)).json();
}

export async function health() {
  const res = await fetch(`${config.aiServiceUrl}/health`, { signal: AbortSignal.timeout(3000) });
  return (await check(res)).json();
}
