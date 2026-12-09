import type { AnalysisStatus } from "@/lib/types";

const LABELS: Record<AnalysisStatus, string> = {
  queued: "Queued",
  running: "Running",
  awaiting_approval: "Needs approval",
  resuming: "Resuming",
  completed: "Completed",
  degraded: "Partial",
  rejected: "Rejected",
  invalid: "Invalid",
  failed: "Failed",
};

export function StatusBadge({ status }: { status: AnalysisStatus }) {
  return <span className={`badge s-${status}`}>{LABELS[status] ?? status}</span>;
}

export function RecommendationBadge({ value }: { value?: string | null }) {
  if (!value) return null;
  return <span className={`badge rec-${value}`}>{value.replace(/_/g, " ")}</span>;
}
