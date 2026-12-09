"use client";
import { useState } from "react";
import type { InterruptPayload } from "@/lib/types";

export type Decision = {
  action: "approve" | "instructions" | "edit" | "reject";
  instructions?: string;
  edits?: Record<string, Record<string, unknown>>;
};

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

  const options = Array.isArray(payload.options) ? payload.options.join(" ") : payload.options;
  return (
    <div className="card approval stack">
      <div className="row">
        <h2>The agents are waiting for you</h2>
      </div>
      <p>{payload.question ?? "Review the specialist findings before the final memo is written."}</p>
      {payload.specialist_summaries && payload.specialist_summaries.length > 0 && (
        <ul className="list small">
          {payload.specialist_summaries.map((s, i) => <li key={i}>{s}</li>)}
        </ul>
      )}
      {payload.reports && (
        <details>
          <summary>Full specialist reports</summary>
          <pre>{JSON.stringify(payload.reports, null, 2)}</pre>
        </details>
      )}
      {options && <p className="muted small">{options}</p>}
      <div>
        <label htmlFor="instr">Steer the synthesis (optional)</label>
        <textarea id="instr" placeholder="e.g. Focus on unit economics and be skeptical of the market size claims" value={instructions} onChange={(e) => setInstructions(e.target.value)} />
      </div>
      {showEdits && (
        <div>
          <label htmlFor="edits">Edit findings before they are used (JSON, per agent)</label>
          <textarea id="edits" placeholder='{"market": {"market_size_usd": "$80B"}}' value={editsText} onChange={(e) => setEditsText(e.target.value)} />
        </div>
      )}
      {error && <p className="error">{error}</p>}
      <div className="row">
        {instructions.trim() ? (
          <button className="btn-good" disabled={busy} onClick={() => decide({ action: "instructions", instructions: instructions.trim() })}>
            Approve with instructions
          </button>
        ) : (
          <button className="btn-good" disabled={busy} onClick={() => decide({ action: "approve" })}>Approve</button>
        )}
        {showEdits ? (
          <button disabled={busy || !editsText.trim()} onClick={submitEdits}>Submit edits</button>
        ) : (
          <button className="btn-ghost" disabled={busy} onClick={() => setShowEdits(true)}>Edit findings…</button>
        )}
        <span className="spacer" />
        <button className="btn-bad" disabled={busy} onClick={() => decide({ action: "reject", instructions: instructions || undefined })}>
          Reject
        </button>
      </div>
    </div>
  );
}
