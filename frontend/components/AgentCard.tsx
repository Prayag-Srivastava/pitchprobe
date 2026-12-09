"use client";
import { memo, useEffect, useRef } from "react";
import { AGENT_BY_ID } from "@/lib/agents";
import { formatDuration } from "@/lib/useWarRoom";
import type { AgentState } from "@/lib/warroom";
import { AgentAvatar } from "./AgentAvatar";
import { Icon } from "./Icon";

const STATUS_LABEL: Record<AgentState["status"], string> = {
  idle: "Standing by",
  running: "Working",
  done: "Done",
  failed: "Failed",
  waiting: "Waiting on you",
};

function AgentCardImpl({ agent, now, ended, extra }: { agent: AgentState; now: number; ended: boolean; extra?: React.ReactNode }) {
  const meta = AGENT_BY_ID[agent.id];
  const thoughtsRef = useRef<HTMLDivElement>(null);
  const running = agent.status === "running";
  const skipped = ended && agent.status === "idle";

  useEffect(() => {
    const el = thoughtsRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [agent.thoughts]);

  const elapsed = agent.startedAt ? (agent.endedAt ?? (running ? now : agent.startedAt)) - agent.startedAt : 0;
  const activeTool = [...agent.tools].reverse().find((t) => t.status === "running");
  const lastTools = agent.tools.slice(-4);
  const doing = activeTool
    ? `${activeTool.label}${activeTool.detail ? `: ${activeTool.detail}` : ""}`
    : running
      ? agent.tokens > 0 ? "Thinking…" : "Spinning up…"
      : agent.status === "waiting" ? "Review the findings below" : null;

  return (
    <article className={`agent-card st-${skipped ? "skipped" : agent.status}`} style={{ ["--c" as string]: meta.color }}>
      <header className="agent-head">
        <AgentAvatar id={agent.id} status={agent.status} size={42} />
        <div className="agent-id">
          <div className="agent-name">
            {meta.name}
            {agent.runs > 1 && <span className="chip chip-warn">{meta.group === "specialist" ? `Revision ${agent.runs - 1}` : `Round ${agent.runs}`}</span>}
          </div>
          <div className="agent-role">{meta.role}</div>
        </div>
        <div className="agent-meta">
          <span className={`pill pill-${skipped ? "skipped" : agent.status}`}>
            {running && <span className="dot-live" />}
            {skipped ? "Not needed" : STATUS_LABEL[agent.status]}
          </span>
          {elapsed > 0 && <span className="agent-time"><Icon name="clock" size={12} /> {formatDuration(elapsed)}</span>}
        </div>
      </header>

      {doing && (
        <div className="agent-doing">
          {activeTool ? <span className="spinner" /> : running ? <span className="typing"><i /><i /><i /></span> : <Icon name="hand" size={14} />}
          <span className="truncate">{doing}</span>
        </div>
      )}

      {agent.thoughts && (
        <div className={`thoughts ${running ? "is-live" : ""}`} ref={thoughtsRef}>
          {agent.thoughts.slice(-1400)}
          {running && <span className="caret" />}
        </div>
      )}

      {lastTools.length > 0 && (
        <ul className="tool-list">
          {lastTools.map((t, i) => (
            <li key={`${t.key}-${i}`} className={`tool tool-${t.status}`}>
              {t.status === "running" ? <span className="spinner sm" /> : <Icon name="check" size={13} />}
              <span className="tool-name">{t.label}</span>
              <span className="tool-detail truncate">{t.detail}</span>
              {t.result && <span className="tool-result">{t.result}</span>}
            </li>
          ))}
        </ul>
      )}

      {agent.error && <div className="agent-error"><Icon name="alert" size={14} /> {agent.error.slice(0, 260)}</div>}

      {agent.highlights.length > 0 && (
        <div className="agent-highlights">
          {agent.highlights.map((h, i) => <span key={i} className="chip">{h}</span>)}
        </div>
      )}

      {extra}

      {(agent.tokens > 0 || agent.tools.length > 0) && (
        <footer className="agent-foot">
          <span>{agent.tokens.toLocaleString()} tokens streamed</span>
          <span>{agent.tools.length} tool call{agent.tools.length === 1 ? "" : "s"}</span>
        </footer>
      )}
      {running && <div className="scanline" />}
    </article>
  );
}

export const AgentCard = memo(AgentCardImpl, (a, b) => a.agent === b.agent && a.ended === b.ended && a.extra === b.extra && (a.agent.status !== "running" || a.now === b.now));
