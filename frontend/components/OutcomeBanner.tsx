import { AGENT_BY_ID, agentFor } from "@/lib/agents";
import type { Analysis } from "@/lib/types";
import { Icon } from "./Icon";

/** Explains why a finished run is not a clean success: failed, partial (degraded), rejected or invalid. */
export function OutcomeBanner({ analysis }: { analysis: Analysis }) {
  const h = analysis.health;
  const status = analysis.status;
  const title =
    status === "failed" ? "The analysis failed"
    : status === "degraded" ? "Partial analysis: some agents failed"
    : status === "invalid" ? "The request was not accepted"
    : "Rejected at the approval gate";
  const reason =
    h?.reason || analysis.error || (status === "rejected" || status === "invalid" ? analysis.final_summary : null);
  const rateLimited = h?.rate_limited || /rate limit/i.test(analysis.error ?? "");
  const tone = status === "failed" || status === "invalid" ? "bad" : "warn";

  const chip = (name: string, ok: boolean) => {
    const id = agentFor(name);
    return (
      <span key={name} className={`chip ${ok ? "chip-good" : "chip-bad"}`}>
        {ok ? "✓" : "✕"} {id ? AGENT_BY_ID[id].name : name}
      </span>
    );
  };

  return (
    <section className={`outcome outcome-${tone}`}>
      <div className="outcome-icon"><Icon name={status === "rejected" ? "hand" : "alert"} size={22} /></div>
      <div className="outcome-body">
        <h3>{title}</h3>
        {reason && <p>{reason}</p>}
        {rateLimited && (
          <div className="hint">
            <strong>Rate limit reached.</strong> The LLM provider refused requests because this account&apos;s
            tokens-per-minute or per-day limit was used up. Wait a minute and start a new analysis, or use a key with
            higher limits.
          </div>
        )}
        {h && (h.failed_agents.length > 0 || h.succeeded_agents.length > 0) && (
          <div className="chips">
            {h.failed_agents.map((n) => chip(n, false))}
            {h.succeeded_agents.map((n) => chip(n, true))}
          </div>
        )}
        {h && h.errors.length > 0 && (
          <details>
            <summary>Error details ({h.errors.length})</summary>
            <ul className="small mono">{h.errors.map((e, i) => <li key={i}>{e}</li>)}</ul>
          </details>
        )}
      </div>
    </section>
  );
}
