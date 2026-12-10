/** The cast of the PitchProbe pipeline: one entry per graph node the UI shows. */

export type AgentId =
  | "validate" | "supervisor" | "market" | "risk" | "team"
  | "fact_check" | "critic" | "debate" | "approval" | "writer" | "editor";

export type IconName =
  | "shield" | "compass" | "chart" | "alert" | "users" | "check" | "gavel"
  | "scale" | "hand" | "pen" | "sparkle";

export interface AgentMeta {
  id: AgentId;
  name: string;
  role: string;
  color: string;
  icon: IconName;
  /** Graph node names that belong to this agent. */
  nodes: string[];
  group: "intake" | "specialist" | "review" | "human" | "output";
}

export const AGENTS: AgentMeta[] = [
  { id: "validate", name: "Gatekeeper", role: "Checks the request", color: "#94a3b8", icon: "shield", nodes: ["validate"], group: "intake" },
  { id: "supervisor", name: "Supervisor", role: "Plans and dispatches the specialists", color: "#a78bfa", icon: "compass", nodes: ["supervisor"], group: "intake" },
  { id: "market", name: "Market Analyst", role: "Sizing, trends and competitors", color: "#38bdf8", icon: "chart", nodes: ["market_specialist", "market"], group: "specialist" },
  { id: "risk", name: "Risk Officer", role: "Regulatory, financial, operational risk", color: "#fb7185", icon: "alert", nodes: ["risk_specialist", "risk"], group: "specialist" },
  { id: "team", name: "Talent Scout", role: "Founders, executives and gaps", color: "#34d399", icon: "users", nodes: ["team_specialist", "team"], group: "specialist" },
  { id: "fact_check", name: "Fact-Checker", role: "Verifies every claim against sources", color: "#fbbf24", icon: "check", nodes: ["fact_check"], group: "review" },
  { id: "critic", name: "Critic", role: "Scores quality, sends weak work back", color: "#f97316", icon: "gavel", nodes: ["critic"], group: "review" },
  { id: "debate", name: "Debate Chamber", role: "Bull vs bear, with a judge", color: "#c084fc", icon: "scale", nodes: ["debate"], group: "review" },
  { id: "approval", name: "You", role: "Approve, steer or reject", color: "#e2e8f0", icon: "hand", nodes: ["approval_gate"], group: "human" },
  { id: "writer", name: "Writer", role: "Drafts the investment memo", color: "#60a5fa", icon: "pen", nodes: ["synthesizer", "writer"], group: "output" },
  { id: "editor", name: "Editor", role: "Tightens claims, final polish", color: "#2dd4bf", icon: "sparkle", nodes: ["editor"], group: "output" },
];

export const AGENT_BY_ID = Object.fromEntries(AGENTS.map((a) => [a.id, a])) as Record<AgentId, AgentMeta>;

const NODE_TO_AGENT: Record<string, AgentId> = {};
for (const a of AGENTS) for (const n of a.nodes) NODE_TO_AGENT[n] = a.id;

/** Map a graph node or tool-event agent name ("market", "market_specialist") to an agent id. */
export function agentFor(name: string | null | undefined): AgentId | null {
  if (!name) return null;
  if (NODE_TO_AGENT[name]) return NODE_TO_AGENT[name];
  const base = name.replace(/_specialist$|_agent$|_node$/, "");
  return NODE_TO_AGENT[base] ?? null;
}

/** Ordered phases, for the "phase N of M" header. */
export const PHASES: { label: string; agents: AgentId[] }[] = [
  { label: "Intake", agents: ["validate", "supervisor"] },
  { label: "Parallel research", agents: ["market", "risk", "team"] },
  { label: "Review committee", agents: ["fact_check", "critic"] },
  { label: "Debate", agents: ["debate"] },
  { label: "Your approval", agents: ["approval"] },
  { label: "Writing the memo", agents: ["writer", "editor"] },
];
