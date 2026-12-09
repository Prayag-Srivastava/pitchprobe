"use client";
import { nodeLabel, type NodeView } from "@/lib/timeline";

export function AgentTimeline({ nodes, live }: { nodes: NodeView[]; live: boolean }) {
  if (nodes.length === 0) {
    return <p className="muted small">{live ? "Waiting for the agents to start…" : "No agent activity recorded."}</p>;
  }
  return (
    <ul className="timeline">
      {nodes.map((n) => (
        <li key={n.node} className={`tl-item tl-${n.status}`}>
          <span className="tl-dot" />
          <div className="tl-title">{nodeLabel(n.node)}</div>
          {n.error && <div className="tl-error">✕ {n.error.slice(0, 300)}</div>}
          {n.tools.slice(-6).map((t, i) => (
            <div key={i} className="tl-tool">{t}</div>
          ))}
          {n.thoughts && (
            <details open={n.status === "running"}>
              <summary className="small">Agent thoughts</summary>
              <div className="thoughts">{n.thoughts.slice(-2000)}</div>
            </details>
          )}
        </li>
      ))}
    </ul>
  );
}
