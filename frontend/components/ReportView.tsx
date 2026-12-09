import { RecommendationBadge } from "./StatusBadge";
import type { FinalReport } from "@/lib/types";

function Section({ title, items }: { title: string; items?: string[] }) {
  if (!items || items.length === 0) return null;
  return (
    <div>
      <h3>{title}</h3>
      <ul>{items.map((s, i) => <li key={i}>{s}</li>)}</ul>
    </div>
  );
}

export function ReportView({ report, summary }: { report: FinalReport | null; summary: string | null }) {
  if (!report) return summary ? <pre>{summary}</pre> : null;
  return (
    <div className="card stack">
      <div className="row">
        <h2>Investment memo{report.startup_name ? `: ${report.startup_name}` : ""}</h2>
        <span className="spacer" />
        <RecommendationBadge value={report.investment_recommendation} />
        {report.confidence_in_recommendation && (
          <span className="badge muted">{report.confidence_in_recommendation} confidence</span>
        )}
      </div>
      {report.executive_summary && <p style={{ fontSize: "1.05rem" }}>{report.executive_summary}</p>}
      <div className="grid grid-2">
        <Section title="Strengths" items={report.key_strengths} />
        <Section title="Concerns" items={report.key_concerns} />
      </div>
      <Section title="🚩 Red flags" items={report.red_flags} />
      <Section title="Cross-cutting insights" items={report.cross_cutting_insights} />
      <Section title="Next due-diligence steps" items={report.due_diligence_next_steps} />
      {report.overall_reasoning && (
        <div>
          <h3>Reasoning</h3>
          <p>{report.overall_reasoning}</p>
        </div>
      )}
      {summary && (
        <details>
          <summary>Full text report</summary>
          <pre>{summary}</pre>
        </details>
      )}
    </div>
  );
}
