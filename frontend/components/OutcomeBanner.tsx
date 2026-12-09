import type { Analysis } from "@/lib/types";

/** Explains why a finished run is not a clean success: failed, partial (degraded) or rejected. */
export function OutcomeBanner({ analysis }: { analysis: Analysis }) {
  const h = analysis.health;
  const status = analysis.status;
  const title =
    status === "failed" ? "The analysis failed"
    : status === "degraded" ? "Partial analysis: some agents failed"
    : "Rejected at the approval gate";
  const reason = h?.reason || analysis.error || (status === "rejected" ? analysis.final_summary : null);
  const rateLimited = h?.rate_limited || /rate limit/i.test(analysis.error ?? "");

  return (
    <div className={`card stack outcome ${status === "failed" ? "" : "warn"}`}>
      <h2>{title}</h2>
      {reason && <p>{reason}</p>}
      {rateLimited && (
        <div className="hint">
          <strong>Rate limit reached.</strong> The LLM provider (Groq) refused requests because this
          account&apos;s tokens-per-minute or per-day limit was used up. Wait a minute and start a new
          analysis, or use a key with higher limits.
        </div>
      )}
      {h && h.failed_agents.length > 0 && (
        <p className="small">
          <span className="muted">Failed:</span> {h.failed_agents.join(", ")}
          {h.succeeded_agents.length > 0 && (
            <>
              {"  ·  "}<span className="muted">Succeeded:</span> {h.succeeded_agents.join(", ")}
            </>
          )}
        </p>
      )}
      {h && h.errors.length > 0 && (
        <details>
          <summary>Error details ({h.errors.length})</summary>
          <ul className="small">{h.errors.map((e, i) => <li key={i}>{e}</li>)}</ul>
        </details>
      )}
    </div>
  );
}
