export type AnalysisStatus =
  | "queued" | "running" | "awaiting_approval" | "resuming"
  | "completed" | "degraded" | "rejected" | "invalid" | "failed";

/** How usable a finished run is (computed by the AI service from the final graph state). */
export interface RunHealth {
  outcome: "ok" | "degraded" | "failed" | "rejected";
  reason: string;
  failed_agents: string[];
  succeeded_agents: string[];
  errors: string[];
  rate_limited: boolean;
}

export interface FinalReport {
  startup_name?: string;
  executive_summary?: string;
  investment_recommendation?: string;
  confidence_in_recommendation?: string;
  key_strengths?: string[];
  key_concerns?: string[];
  red_flags?: string[];
  cross_cutting_insights?: string[];
  due_diligence_next_steps?: string[];
  overall_reasoning?: string;
  [key: string]: unknown;
}

export interface InterruptPayload {
  type?: string;
  question?: string;
  startup_name?: string;
  specialist_summaries?: string[];
  options?: string | string[];
  reports?: Record<string, unknown> | unknown[];
  review?: {
    fact_check?: { reliability: string; counts: Record<string, number>; flagged?: string[] } | null;
    critic?: { quality: number; issues?: Record<string, string[]> } | null;
    review_rounds?: number;
    debates?: { topic: string; winner: string; verdict: string }[];
    errors?: string[];
  } | null;
  error?: string | null;
  [key: string]: unknown;
}

export interface Analysis {
  id: string;
  startup_name: string;
  status: AnalysisStatus;
  interrupt: InterruptPayload | null;
  final_report: FinalReport | null;
  final_summary: string | null;
  error: string | null;
  health?: RunHealth | null;
  created_at: string;
  completed_at: string | null;
}

export interface AnalysisListItem {
  id: string;
  startup_name: string;
  status: AnalysisStatus;
  created_at: string;
  recommendation: string | null;
  reason?: string | null;
}

export interface AgentEvent {
  type: string;
  node?: string | null;
  text?: string;
  [key: string]: unknown;
}

export interface StoredEvent {
  id: number;
  type: string;
  node: string | null;
  payload: AgentEvent;
  created_at: string;
}

export interface ChatMessage {
  id: number | string;
  role: "user" | "assistant";
  content: string;
}

export interface DocumentItem {
  id: string;
  document_name: string;
  size_bytes: number;
  pages: number | null;
  chunks: number | null;
  created_at: string;
}
