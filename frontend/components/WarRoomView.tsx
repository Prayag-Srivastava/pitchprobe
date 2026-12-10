"use client";
import { useMemo } from "react";
import { AGENTS, AGENT_BY_ID, PHASES, agentFor, type AgentId } from "@/lib/agents";
import type { Analysis } from "@/lib/types";
import { formatDuration } from "@/lib/useWarRoom";
import { phaseStates, type WarRoom } from "@/lib/warroom";
import { AgentAvatar } from "./AgentAvatar";
import { AgentCard } from "./AgentCard";
import { ApprovalPanel, type Decision } from "./ApprovalPanel";
import { ChatPanel } from "./ChatPanel";
import { CommsFeed } from "./CommsFeed";
import { DebateArena } from "./DebateArena";
import { Icon } from "./Icon";
import { MemoViewer } from "./MemoViewer";
import { OutcomeBanner } from "./OutcomeBanner";
import { PipelineGraph } from "./PipelineGraph";
import { ReviewBoard } from "./ReviewBoard";
import { StatusBadge } from "./StatusBadge";

export const TERMINAL = new Set(["completed", "degraded", "rejected", "invalid", "failed"]);
const LIVE = new Set(["queued", "running", "resuming"]);

/**
 * The war room body: header, phases, outcome, memo, pipeline graph, agent cards and
 * comms feed. Used by the live analysis page and by the demo replay, so a replay
 * looks exactly like a real run.
 */
export function WarRoomView({
  analysis, room, now, onDecide, replay = false, actions, eyebrow,
}: {
  analysis: Analysis;
  room: WarRoom;
  now: number;
  onDecide?: (d: Decision) => Promise<void>;
  /** Demo replay: no approval buttons and no chat (both need a live backend). */
  replay?: boolean;
  actions?: React.ReactNode;
  eyebrow?: string;
}) {
  const status = analysis.status;
  const live = LIVE.has(status);
  const ended = TERMINAL.has(status);

  // Only hand the graph a new object when some agent's status or round changes.
  const statusKey = AGENTS.map((a) => `${room.agents[a.id].status}${room.agents[a.id].runs}`).join("|");
  const statuses = useMemo(
    () => Object.fromEntries(AGENTS.map((a) => [a.id, { status: room.agents[a.id].status, runs: room.agents[a.id].runs }])) as Record<AgentId, { status: typeof room.agents.market.status; runs: number }>,
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [statusKey],
  );

  const stats = useMemo(() => {
    const all = Object.values(room.agents);
    return {
      active: all.filter((a) => a.status === "running").length,
      tools: all.reduce((n, a) => n + a.tools.length, 0),
      tokens: all.reduce((n, a) => n + a.tokens, 0),
      claims: room.claims?.length ?? 0,
      handoffs: room.feed.filter((f) => f.kind === "handoff" || f.kind === "dispatch").length,
    };
  }, [room]);

  const phases = phaseStates(room, PHASES, ended);
  const started = room.startedAt ?? new Date(analysis.created_at).getTime();
  const finished = room.endedAt ?? (analysis.completed_at ? new Date(analysis.completed_at).getTime() : undefined);
  const elapsed = (ended ? finished ?? now : now) - started;
  const hasMemo = (status === "completed" || status === "degraded") && (analysis.final_report || analysis.final_summary);
  const showBanner = status === "failed" || status === "degraded" || status === "rejected" || status === "invalid";
  const fallbacks = Object.values(room.agents).filter((a) => a.fallback);
  const card = (aid: AgentId, extra?: React.ReactNode) => <AgentCard key={aid} agent={room.agents[aid]} now={now} ended={ended} extra={extra} />;

  const writerExtra = room.narrative ? (
    <div className={`narrative ${room.agents.writer.status === "running" || status === "resuming" ? "is-live" : ""}`}>
      {room.narrative.slice(-1600)}
      {status === "resuming" && room.agents.editor.status === "idle" && <span className="caret" />}
    </div>
  ) : undefined;

  return (
    <>
      <header className="wr-head">
        <div className="wr-title">
          <div className="eyebrow">{eyebrow ?? (ended ? "Analysis" : "Live war room")}</div>
          <h1>{analysis.startup_name}</h1>
          <div className="wr-sub">
            <StatusBadge status={status} />
            <span className="muted"><Icon name="clock" size={13} /> {formatDuration(elapsed)}{ended ? " total" : " elapsed"}</span>
            {room.round > 0 && <span className="chip chip-warn">Critic ordered {room.round} revision round{room.round > 1 ? "s" : ""}</span>}
            {fallbacks.length > 0 && (
              <span className="chip chip-warn" title={fallbacks.map((a) => `${AGENT_BY_ID[a.id].name}: ${a.fallback!.reason} on ${a.fallback!.from}`).join("\n")}>
                {fallbacks.length} agent{fallbacks.length > 1 ? "s" : ""} switched to {fallbacks[0].fallback!.to}
              </span>
            )}
            {actions}
          </div>
        </div>
        <div className="wr-stats">
          <div className="kpi"><b className={stats.active ? "pulse-text" : ""}>{stats.active}</b><span>agents active</span></div>
          <div className="kpi"><b>{stats.handoffs}</b><span>handoffs</span></div>
          <div className="kpi"><b>{stats.tools}</b><span>tool calls</span></div>
          <div className="kpi"><b>{stats.claims}</b><span>claims checked</span></div>
          <div className="kpi"><b>{stats.tokens.toLocaleString()}</b><span>tokens streamed</span></div>
        </div>
      </header>

      <ol className="phases">
        {PHASES.map((p, i) => {
          const state = phases[i];
          return (
            <li key={p.label} className={`phase ph-${state}`}>
              <span className="ph-dot">{state === "done" ? "✓" : state === "failed" ? "✕" : i + 1}</span>
              <span>{p.label}</span>
            </li>
          );
        })}
      </ol>

      {showBanner && <OutcomeBanner analysis={analysis} />}

      {status === "awaiting_approval" && analysis.interrupt && !replay && onDecide && (
        <ApprovalPanel payload={analysis.interrupt} onDecide={onDecide} />
      )}
      {status === "awaiting_approval" && replay && (
        <section className="panel briefing">
          <div className="briefing-head">
            <AgentAvatar id="approval" status="waiting" size={38} />
            <div>
              <div className="eyebrow">Human in the loop</div>
              <h3>The graph paused here for the reviewer&apos;s approval</h3>
            </div>
          </div>
        </section>
      )}

      {status === "resuming" && room.narrative && (
        <section className="panel briefing">
          <div className="briefing-head">
            <AgentAvatar id={room.agents.editor.status === "running" ? "editor" : "writer"} status="running" size={38} />
            <div>
              <div className="eyebrow">Live briefing</div>
              <h3>{room.agents.editor.status === "running" ? "The Editor is fact-proofing the memo" : "The Writer is drafting the memo"}</h3>
            </div>
          </div>
          <div className="briefing-text">{room.narrative}<span className="caret" /></div>
        </section>
      )}

      {hasMemo && (
        <div className={replay ? "" : "memo-grid"}>
          <MemoViewer report={analysis.final_report} memo={analysis.final_summary} claims={room.claims} debates={room.debates} name={analysis.startup_name} />
          {!replay && <ChatPanel analysisId={analysis.id} />}
        </div>
      )}

      {ended && <h2 className="section-title">How the agents got here</h2>}

      <section className="panel graph-panel">
        <header className="panel-head">
          <h3><Icon name="bolt" size={15} /> Agent pipeline</h3>
          <span className="muted small">LangGraph: parallel fan-out, review loop, human gate</span>
        </header>
        <PipelineGraph statuses={statuses} ended={ended} />
      </section>

      <div className="wr-grid">
        <div className="wr-main">
          <div className="lane">
            <div className="lane-head"><span>01</span> Specialists, working in parallel</div>
            <div className="cards cards-3">{card("market")}{card("risk")}{card("team")}</div>
          </div>
          <div className="lane">
            <div className="lane-head"><span>02</span> Review committee</div>
            <div className="cards cards-3">{card("fact_check")}{card("critic")}{card("debate")}</div>
          </div>
          <ReviewBoard claims={room.claims} reliability={room.reliability} critique={room.critique} round={room.round} />
          <DebateArena topics={room.debateTopics} debates={room.debates} live={room.debateLive} running={room.agents.debate.status === "running"} />
          <div className="lane">
            <div className="lane-head"><span>03</span> Memo</div>
            <div className="cards cards-2">{card("writer", writerExtra)}{card("editor")}</div>
          </div>
          <div className="lane">
            <div className="lane-head"><span>00</span> Intake</div>
            <div className="cards cards-2">{card("validate")}{card("supervisor")}</div>
          </div>
          {ended && <UsagePanel room={room} />}
        </div>
        <aside className="wr-side">
          <CommsFeed items={room.feed} live={live} startedAt={room.startedAt} />
        </aside>
      </div>
    </>
  );
}

/** Tokens per agent for the finished run (from the AI service's cost tracker). */
function UsagePanel({ room }: { room: WarRoom }) {
  const byAgent = room.usage?.by_agent;
  if (!byAgent || Object.keys(byAgent).length === 0) return null;
  const rows = Object.entries(byAgent);
  const total = rows.reduce((n, [, u]) => n + u.input + u.output, 0);
  return (
    <section className="panel">
      <header className="panel-head">
        <h3>Tokens per agent</h3>
        <span className="muted small">{total.toLocaleString()} tokens across {rows.reduce((n, [, u]) => n + u.calls, 0)} LLM calls</span>
      </header>
      <div className="pad">
        <table className="usage-table">
          <thead>
            <tr><th>Agent</th><th className="num">Calls</th><th className="num">Input</th><th className="num">Output</th><th>Models</th></tr>
          </thead>
          <tbody>
            {rows.map(([name, u]) => {
              const id = agentFor(name);
              return (
                <tr key={name}>
                  <td>{id ? AGENT_BY_ID[id].name : name}</td>
                  <td className="num">{u.calls}</td>
                  <td className="num">{u.input.toLocaleString()}</td>
                  <td className="num">{u.output.toLocaleString()}</td>
                  <td className="muted small">{(u.models ?? []).join(", ")}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </section>
  );
}
