"use client";
import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import type { FinalReport } from "@/lib/types";
import type { Claim, Debate } from "@/lib/warroom";
import { Icon } from "./Icon";
import { ClaimList, VerdictBar } from "./ReviewBoard";
import { recLabel } from "./StatusBadge";

const SCALE = [
  { key: "strong_pass", label: "Strong pass" },
  { key: "weak_pass", label: "Pass" },
  { key: "neutral", label: "Neutral" },
  { key: "invest_with_caution", label: "Invest w/ caution" },
  { key: "strong_invest", label: "Strong invest" },
];

export function RecommendationScale({ value }: { value?: string }) {
  const idx = SCALE.findIndex((s) => s.key === value);
  return (
    <div className="rec-scale">
      <div className="rec-track">
        {SCALE.map((s, i) => (
          <span key={s.key} className={`rec-step r${i} ${i === idx ? "on" : ""}`} />
        ))}
        {idx >= 0 && <span className="rec-marker" style={{ left: `${(idx + 0.5) * 20}%` }} />}
      </div>
      <div className="rec-labels">
        {SCALE.map((s, i) => <span key={s.key} className={i === idx ? "on" : ""}>{s.label}</span>)}
      </div>
    </div>
  );
}

function List({ title, items, tone }: { title: string; items?: string[]; tone: "good" | "warn" | "bad" | "info" }) {
  if (!items || items.length === 0) return null;
  return (
    <div className={`score-list tone-${tone}`}>
      <h4>{title}</h4>
      <ul>{items.map((s, i) => <li key={i}>{s}</li>)}</ul>
    </div>
  );
}

type Tab = "memo" | "scorecard" | "evidence";

export function MemoViewer({ report, memo, claims, debates, name }: {
  report: FinalReport | null;
  memo: string | null;
  claims: Claim[] | null;
  debates: Debate[];
  name: string;
}) {
  const [tab, setTab] = useState<Tab>(memo ? "memo" : "scorecard");
  const [copied, setCopied] = useState(false);
  const rec = report?.investment_recommendation;
  const headline = memo?.split("\n")[0]?.replace(/^#\s*/, "") ?? null;
  const body = memo ? memo.split("\n").slice(headline ? 1 : 0).join("\n") : "";

  function download() {
    const blob = new Blob([memo ?? JSON.stringify(report, null, 2)], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${name.replace(/[^\w-]+/g, "-").toLowerCase()}-investment-memo.md`;
    a.click();
    URL.revokeObjectURL(url);
  }

  return (
    <section className="memo">
      <div className="memo-hero">
        <div className="memo-kicker"><Icon name="doc" size={14} /> Investment memo</div>
        <h2 className="memo-title">{headline ?? report?.startup_name ?? name}</h2>
        {report?.executive_summary && <p className="memo-summary">{report.executive_summary}</p>}
        <div className="memo-verdict">
          <div className="memo-rec">
            <div className="label">Recommendation</div>
            <div className={`rec-big rec-${rec ?? "none"}`}>{rec ? recLabel(rec) : "n/a"}</div>
          </div>
          {report?.confidence_in_recommendation && (
            <div className="memo-rec">
              <div className="label">Confidence</div>
              <div className={`conf conf-${report.confidence_in_recommendation}`}>
                {[0, 1, 2].map((i) => (
                  <i key={i} className={i < ({ low: 1, medium: 2, high: 3 }[report.confidence_in_recommendation as "low"] ?? 0) ? "on" : ""} />
                ))}
                <span>{report.confidence_in_recommendation}</span>
              </div>
            </div>
          )}
          <div className="memo-actions">
            {memo && (
              <button className="btn btn-ghost sm" onClick={() => { navigator.clipboard?.writeText(memo); setCopied(true); setTimeout(() => setCopied(false), 1500); }}>
                <Icon name="copy" size={14} /> {copied ? "Copied" : "Copy"}
              </button>
            )}
            <button className="btn btn-ghost sm" onClick={download}><Icon name="download" size={14} /> Markdown</button>
          </div>
        </div>
        {rec && <RecommendationScale value={rec} />}
      </div>

      <nav className="tabs">
        {memo && <button className={tab === "memo" ? "on" : ""} onClick={() => setTab("memo")}>Memo</button>}
        {report && <button className={tab === "scorecard" ? "on" : ""} onClick={() => setTab("scorecard")}>Scorecard</button>}
        {(claims?.length || debates.length) ? <button className={tab === "evidence" ? "on" : ""} onClick={() => setTab("evidence")}>Evidence &amp; rulings</button> : null}
      </nav>

      <div className="memo-body">
        {tab === "memo" && memo && (
          <article className="prose">
            <ReactMarkdown remarkPlugins={[remarkGfm]} components={{ a: (p) => <a {...p} target="_blank" rel="noreferrer" /> }}>{body}</ReactMarkdown>
          </article>
        )}
        {tab === "scorecard" && report && (
          <div className="scorecard">
            <List title="Strengths" items={report.key_strengths} tone="good" />
            <List title="Concerns" items={report.key_concerns} tone="warn" />
            <List title="Red flags" items={report.red_flags} tone="bad" />
            <List title="Cross-cutting insights" items={report.cross_cutting_insights} tone="info" />
            <List title="Next due-diligence steps" items={report.due_diligence_next_steps} tone="info" />
            {report.overall_reasoning && (
              <div className="score-list tone-info wide">
                <h4>Reasoning</h4>
                <p>{report.overall_reasoning}</p>
              </div>
            )}
          </div>
        )}
        {tab === "evidence" && (
          <div className="evidence">
            {claims && claims.length > 0 && (
              <>
                <h4>Fact-check</h4>
                <VerdictBar claims={claims} />
                <ClaimList claims={claims} />
              </>
            )}
            {debates.length > 0 && (
              <>
                <h4>Debate rulings</h4>
                {debates.map((d) => (
                  <div key={d.topic} className="ruling">
                    <span className={`winner w-${d.winner}`}>{d.winner === "draw" ? "Draw" : `${String(d.winner).toUpperCase()} wins`}</span>
                    <div>
                      <strong>{d.topic}</strong>
                      <p className="muted">{d.verdict}</p>
                    </div>
                  </div>
                ))}
              </>
            )}
          </div>
        )}
      </div>
    </section>
  );
}
