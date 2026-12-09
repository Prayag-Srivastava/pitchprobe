// Map the AI service's run outcome onto our analysis status.
export const TERMINAL_STATUSES = new Set(["completed", "degraded", "rejected", "invalid", "failed"]);
export const CHAT_STATUSES = new Set(["completed", "degraded"]);

const RATE_LIMIT = /rate[ _-]?limit|RateLimitError|\b429\b|\b413\b|too many requests|tokens per (minute|day)|\bTP[MD]\b|quota/i;

export function statusForCompletion(aiStatus, health) {
  if (aiStatus === "invalid") return "invalid";
  switch (health?.outcome) {
    case "failed": return "failed";
    case "degraded": return "degraded";
    case "rejected": return "rejected";
    default: return "completed";
  }
}

/** Human-readable error for a run that crashed outright (an `error` event). */
export function describeError(message, rateLimited) {
  const msg = String(message ?? "unknown error");
  if (rateLimited || RATE_LIMIT.test(msg)) {
    return `Rate limit reached at the LLM provider. Wait a minute and run it again, or raise your plan's limits. (${msg.slice(0, 500)})`;
  }
  return msg.slice(0, 2000);
}
