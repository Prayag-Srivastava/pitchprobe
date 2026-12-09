import type { AnalysisStatus } from "@/lib/types";

const LABELS: Record<AnalysisStatus, string> = {
  queued: "Queued",
  running: "Agents working",
  awaiting_approval: "Needs your approval",
  resuming: "Writing memo",
  completed: "Completed",
  degraded: "Partial",
  rejected: "Rejected",
  invalid: "Invalid",
  failed: "Failed",
};

const LIVE = new Set<AnalysisStatus>(["queued", "running", "resuming"]);

export function StatusBadge({ status }: { status: AnalysisStatus }) {
  return (
    <span className={`status s-${status}`}>
      {LIVE.has(status) ? <span className="dot-live" /> : <span className="dot" />}
      {LABELS[status] ?? status}
    </span>
  );
}

export function RecommendationBadge({ value }: { value?: string | null }) {
  if (!value) return null;
  return <span className={`rec-badge rec-${value}`}>{value.replace(/_/g, " ")}</span>;
}
