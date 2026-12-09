import type { AgentEvent } from "./types";

export interface NodeView {
  node: string;
  status: "running" | "done" | "paused" | "failed";
  tools: string[];
  thoughts: string;
  error?: string;
}

/** A node update that carries a failed specialist report (error string) or review errors. */
function nodeFailure(update: unknown): string | undefined {
  if (!update || typeof update !== "object") return undefined;
  const u = update as { specialist_reports?: { report?: unknown }[]; review_errors?: unknown[] };
  const bad = (u.specialist_reports ?? []).find((r) => typeof r?.report === "string");
  if (bad) return String(bad.report).replace(/^\[|\]$/g, "");
  if (u.review_errors && u.review_errors.length > 0) return String(u.review_errors[0]);
  return undefined;
}

const LABELS: Record<string, string> = {
  validate: "Validate input",
  supervisor: "Supervisor: plan the analysis",
  approval_gate: "Your approval",
  synthesizer: "Writer: investment recommendation",
  fact_check: "Fact-check agent",
  critic: "Critic agent",
  debate: "Debate: bull vs bear",
  editor: "Editor: final memo",
};

export const nodeLabel = (node: string) =>
  LABELS[node] ??
  node
    .replace(/_specialist$|_agent$|_node$/, "")
    .replace(/_/g, " ")
    .replace(/^\w/, (c) => c.toUpperCase()) + " agent";

function toolLine(e: AgentEvent): string {
  const tool = String(e.tool ?? e.event ?? "tool");
  const what = e.query ?? e.deck_name ?? e.url ?? "";
  const ev = String(e.event ?? "");
  const verb = ev.endsWith("_complete") ? "✓" : ev.endsWith("_started") ? "→" : "•";
  return `${verb} ${tool}${what ? `: ${String(what).slice(0, 90)}` : ""}`;
}

/** Fold the event stream into one row per graph node, in order of first appearance. */
export function buildTimeline(events: AgentEvent[]): NodeView[] {
  const order: string[] = [];
  const map = new Map<string, NodeView>();
  const get = (node: string) => {
    let v = map.get(node);
    if (!v) {
      v = { node, status: "running", tools: [], thoughts: "" };
      map.set(node, v);
      order.push(node);
    }
    return v;
  };
  // tool events carry agent names ("market"), graph nodes are "market_specialist"
  const nodeForAgent = (agent: string) => order.find((n) => n === agent || n.startsWith(`${agent}_`)) ?? agent;

  for (const e of events) {
    switch (e.type) {
      case "node_started":
        if (e.node) get(e.node).status = "running";
        break;
      case "node_completed":
        if (e.node) {
          const v = get(e.node);
          const err = nodeFailure(e.update);
          v.status = err ? "failed" : "done";
          v.error = err;
        }
        break;
      case "agent_token":
        if (e.node && e.text) get(e.node).thoughts += e.text;
        break;
      case "tool_event": {
        const agent = String(e.agent ?? e.node ?? "tools");
        get(nodeForAgent(agent)).tools.push(toolLine(e));
        break;
      }
      case "interrupt":
        get("approval_gate").status = "paused";
        break;
    }
  }
  return order.map((n) => map.get(n)!);
}
