"use client";
import { useState } from "react";
import { AGENT_BY_ID, agentFor } from "@/lib/agents";
import type { InterruptPayload } from "@/lib/types";
import { AgentAvatar } from "./AgentAvatar";
import { Icon } from "./Icon";

export type Decision = {
  action: "approve" | "instructions" | "edit" | "reject";
  instructions?: string;
  edits?: Record<string, Record<string, unknown>>;
};

const SUGGESTIONS = [
  "Be skeptical of the market size claims",
  "Focus on unit economics and runway",
  "Weigh the team more heavily",
];

function pretty(v: unknown): string {
  if (Array.isArray(v)) return v.map((x) => (typeof x === "object" && x ? Object.values(x as object).slice(0, 2).join(", ") : String(x))).join(" · ");
  if (v && typeof v === "object") return JSON.stringify(v);
  return String(v);
}

function ReportCard({ name, report }: { name: string; report: unknown }) {
  const id = agentFor(name);
  const meta = id ? AGENT_BY_ID[id] : null;
  const failed = typeof report === "string";
  const entries = !failed && report && typeof report === "object"
    ? Object.entries(report as Record<string, unknown>).filter(([k, v]) => k !== "startup_name" && v !== null && v !== "" && !(Array.isArray(v) && v.length === 0))
    : [];
  return (
    <details className={`report-card ${failed ? "failed" : ""}`} style={meta ? { ["--c" as string]: meta.color } : undefined}>
      <summary>
        {id && <AgentAvatar id={id} size={26} status={failed ? "failed" : "done"} />}
        <strong>{meta?.name ?? name}</strong>
        <span className="muted small">{failed ? "failed" : `${entries.length} fields`}</span>
      </summary>
      {failed ? (
        <p className="error small">{String(report)}</p>
      ) : (
        <dl className="kv">
          {entries.map(([k, v]) => (
            <div key={k} className="kv-row">
              <dt>{k.replace(/_/g, " ")}</dt>
              <dd>{pretty(v)}</dd>
            </div>
          ))}
        </dl>
      )}
    </details>
  );
}

export function ApprovalPanel({ payload, onDecide }: { payload: InterruptPayload; onDecide: (d: Decision) => Promise<void> }) {
  const [instructions, setInstructions] = useState("");
  const [editsText, setEditsText] = useState("");
  const [showEdits, setShowEdits] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function decide(d: Decision) {
    setBusy(true);
    setError(null);
    try {
      await onDecide(d);
    } catch (err) {
      setError((err as Error).message);
      setBusy(false);
    }
  }

  function submitEdits() {
    try {
      const edits = JSON.parse(editsText);
      decide({ action: "edit", edits, instructions: instructions || undefined });
    } catch {
      setError('Edits must be JSON like {"market": {"market_size_usd": "$80B"}}');
    }
  }

  const review = payload.review;
  const reports = payload.reports && !Array.isArray(payload.reports) ? Object.entries(payload.reports) : [];

  return (
    <section className="approval">
      <div className="approval-glow" />
      <header className="approval-head">
        <AgentAvatar id="approval" status="waiting" size={46} />
        <div>
          <div className="eyebrow">Human in the loop</div>
          <h2>The agents are waiting for your call</h2>
          <p className="muted">{payload.question ?? "Review the findings before the memo is written."}</p>
        </div>
      </header>

      {review && (
        <div className="approval-stats">
          {review.fact_check && (
            <div className="stat">
              <div className="stat-label">Fact-check</div>
              <div className="stat-value">{review.fact_check.reliability}</div>
              <div className="stat-sub">{Object.entries(review.fact_check.counts).map(([k, v]) => `${v} ${k}`).join(" · ")}</div>
            </div>
          )}
          {review.critic && (
            <div className="stat">
              <div className="stat-label">Critic score</div>
              <div className="stat-value">{review.critic.quality}/10</div>
              <div className="stat-sub">{review.review_rounds ?? 0} revision round(s)</div>
            </div>
          )}
          {review.debates && review.debates.length > 0 && (
            <div className="stat">
              <div className="stat-label">Debates</div>
              <div className="stat-value">
                {review.debates.filter((d) => d.winner === "bull").length}<span className="good">▲</span>{" "}
                {review.debates.filter((d) => d.winner === "bear").length}<span className="bad">▼</span>
              </div>
              <div className="stat-sub">bull vs bear rulings</div>
            </div>
          )}
        </div>
      )}

      {review?.fact_check?.flagged && review.fact_check.flagged.length > 0 && (
        <ul className="flagged">
          {review.fact_check.flagged.map((f, i) => <li key={i}><Icon name="alert" size={13} /> {f}</li>)}
        </ul>
      )}
      {review?.errors && review.errors.length > 0 && (
        <ul className="flagged">{review.errors.map((e, i) => <li key={i} className="error"><Icon name="alert" size={13} /> {e}</li>)}</ul>
      )}

      {reports.length > 0 && (
        <div className="reports">
          {reports.map(([name, r]) => <ReportCard key={name} name={name} report={r} />)}
        </div>
      )}

      {payload.error && <p className="error">Your last answer was not accepted: {String(payload.error)}</p>}

      <div className="steer">
        <label htmlFor="instr">Steer the Writer (optional)</label>
        <textarea id="instr" placeholder="e.g. Focus on unit economics and be skeptical of the market size claims" value={instructions} onChange={(e) => setInstructions(e.target.value)} />
        <div className="suggestions">
          {SUGGESTIONS.map((s) => (
            <button key={s} type="button" className="chip chip-btn" onClick={() => setInstructions(s)}>{s}</button>
          ))}
        </div>
      </div>
      {showEdits && (
        <div className="steer">
          <label htmlFor="edits">Edit findings before they are used (JSON, per agent)</label>
          <textarea id="edits" className="mono" placeholder='{"market": {"market_size_usd": "$80B"}}' value={editsText} onChange={(e) => setEditsText(e.target.value)} />
        </div>
      )}
      {error && <p className="error">{error}</p>}
      <div className="approval-actions">
        {instructions.trim() ? (
          <button className="btn btn-good" disabled={busy} onClick={() => decide({ action: "instructions", instructions: instructions.trim() })}>
            <Icon name="check" size={16} /> Approve with instructions
          </button>
        ) : (
          <button className="btn btn-good" disabled={busy} onClick={() => decide({ action: "approve" })}>
            <Icon name="check" size={16} /> Approve and write the memo
          </button>
        )}
        {showEdits ? (
          <button className="btn" disabled={busy || !editsText.trim()} onClick={submitEdits}>Submit edits</button>
        ) : (
          <button className="btn btn-ghost" disabled={busy} onClick={() => setShowEdits(true)}>Edit findings…</button>
        )}
        <span className="spacer" />
        <button className="btn btn-bad" disabled={busy} onClick={() => decide({ action: "reject", instructions: instructions || undefined })}>
          <Icon name="x" size={16} /> Reject
        </button>
      </div>
    </section>
  );
}
