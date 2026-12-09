"use client";
import { memo } from "react";
import { AGENT_BY_ID, agentFor } from "@/lib/agents";
import { countVerdicts, type Claim, type Critique } from "@/lib/warroom";
import { Icon } from "./Icon";

const VERDICT: Record<string, { label: string; cls: string; icon: string }> = {
  supported: { label: "Supported", cls: "v-good", icon: "✓" },
  contradicted: { label: "Contradicted", cls: "v-bad", icon: "✕" },
  unsupported: { label: "Unsupported", cls: "v-warn", icon: "!" },
  unverifiable: { label: "Unverifiable", cls: "v-muted", icon: "?" },
};

export function VerdictBar({ claims }: { claims: Claim[] }) {
  const counts = countVerdicts(claims);
  const total = claims.length || 1;
  return (
    <div className="vbar-wrap">
      <div className="vbar">
        {(["supported", "unverifiable", "unsupported", "contradicted"] as const).map((k) =>
          counts[k] ? <span key={k} className={VERDICT[k].cls} style={{ width: `${(counts[k] / total) * 100}%` }} /> : null,
        )}
      </div>
      <div className="vbar-legend">
        {(["supported", "unverifiable", "unsupported", "contradicted"] as const).map((k) => (
          <span key={k} className={VERDICT[k].cls}><i />{counts[k] ?? 0} {VERDICT[k].label.toLowerCase()}</span>
        ))}
      </div>
    </div>
  );
}

export function ClaimList({ claims }: { claims: Claim[] }) {
  return (
    <ul className="claims">
      {claims.map((c, i) => {
        const v = VERDICT[c.verdict] ?? VERDICT.unverifiable;
        const ag = agentFor(c.agent ?? null);
        return (
          <li key={i} className={`claim ${v.cls}`} style={{ animationDelay: `${i * 90}ms` }}>
            <span className="claim-icon">{v.icon}</span>
            <div>
              <div className="claim-text">{c.claim}</div>
              <div className="claim-meta">
                <span className={`verdict ${v.cls}`}>{v.label}</span>
                {ag && <span style={{ color: AGENT_BY_ID[ag].color }}>{AGENT_BY_ID[ag].name}</span>}
                {c.evidence && <span className="muted">{c.evidence}</span>}
                {c.source && /^https?:/.test(c.source) ? (
                  <a href={c.source} target="_blank" rel="noreferrer">source</a>
                ) : c.source ? <span className="muted">{c.source}</span> : null}
              </div>
            </div>
          </li>
        );
      })}
    </ul>
  );
}

function QualityRing({ value }: { value: number }) {
  const pct = Math.max(0, Math.min(10, value)) / 10;
  const c = 2 * Math.PI * 26;
  const color = value >= 8 ? "var(--good)" : value >= 5 ? "var(--warn)" : "var(--bad)";
  return (
    <svg width="72" height="72" viewBox="0 0 72 72" className="ring">
      <circle cx="36" cy="36" r="26" className="ring-bg" />
      <circle cx="36" cy="36" r="26" className="ring-fg" stroke={color} strokeDasharray={`${c * pct} ${c}`} transform="rotate(-90 36 36)" />
      <text x="36" y="41" textAnchor="middle" className="ring-text">{value}<tspan className="ring-sub">/10</tspan></text>
    </svg>
  );
}

function Board({ claims, reliability, critique, round }: { claims: Claim[] | null; reliability?: string; critique?: Critique; round: number }) {
  if (!claims && !critique) return null;
  return (
    <section className="panel review-board">
      <header className="panel-head">
        <h3><Icon name="check" size={16} /> Review committee</h3>
        {round > 0 && <span className="chip chip-warn">{round} revision round{round > 1 ? "s" : ""}</span>}
      </header>
      <div className="review-grid">
        {claims && (
          <div>
            <div className="sub-head">
              <span style={{ color: AGENT_BY_ID.fact_check.color }}>Fact-Checker</span>
              {reliability && <span className={`chip rel-${reliability}`}>{reliability} reliability</span>}
            </div>
            <VerdictBar claims={claims} />
            <ClaimList claims={claims} />
          </div>
        )}
        {critique && (
          <div className="critic-box">
            <div className="sub-head"><span style={{ color: AGENT_BY_ID.critic.color }}>Critic</span></div>
            <div className="critic-score">
              <QualityRing value={critique.quality} />
              <div>
                <div className="big">{critique.quality >= 8 ? "Strong research" : critique.quality >= 5 ? "Needs work" : "Weak research"}</div>
                <div className="muted small">
                  {critique.revise.length ? `Sent back: ${critique.revise.join(", ")}` : "No rework requested"}
                  {critique.contested.length ? ` · ${critique.contested.length} contested` : ""}
                </div>
              </div>
            </div>
            {critique.critiques.filter((c) => c.issues?.length).map((c) => {
              const ag = agentFor(c.agent);
              return (
                <div key={c.agent} className={`critique sev-${c.severity ?? "minor"}`}>
                  <div className="critique-head">
                    <strong style={ag ? { color: AGENT_BY_ID[ag].color } : undefined}>{ag ? AGENT_BY_ID[ag].name : c.agent}</strong>
                    {c.severity && <span className={`chip sev sev-${c.severity}`}>{c.severity}</span>}
                  </div>
                  <ul>{c.issues.slice(0, 3).map((x, i) => <li key={i}>{x}</li>)}</ul>
                  {c.revision_request && <div className="small muted">↩ {c.revision_request}</div>}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </section>
  );
}

export const ReviewBoard = memo(Board);
