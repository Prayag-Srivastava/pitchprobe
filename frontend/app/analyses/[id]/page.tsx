"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useMemo } from "react";
import { AgentAvatar } from "@/components/AgentAvatar";
import { AgentCard } from "@/components/AgentCard";
import { ApprovalPanel, type Decision } from "@/components/ApprovalPanel";
import { ChatPanel } from "@/components/ChatPanel";
import { CommsFeed } from "@/components/CommsFeed";
import { DebateArena } from "@/components/DebateArena";
import { Icon } from "@/components/Icon";
import { MemoViewer } from "@/components/MemoViewer";
import { OutcomeBanner } from "@/components/OutcomeBanner";
import { PipelineGraph } from "@/components/PipelineGraph";
import { ReviewBoard } from "@/components/ReviewBoard";
import { StatusBadge } from "@/components/StatusBadge";
import { AGENTS, PHASES, type AgentId } from "@/lib/agents";
import { api } from "@/lib/api";
import { useRequireAuth } from "@/lib/useRequireAuth";
import { formatDuration, LIVE_STATUSES, useNow, useWarRoom } from "@/lib/useWarRoom";
import { currentPhase } from "@/lib/warroom";

const TERMINAL = new Set(["completed", "degraded", "rejected", "invalid", "failed"]);

export default function WarRoomPage() {
  const ready = useRequireAuth();
  const { id } = useParams<{ id: string }>();
  const { analysis, setAnalysis, room, error } = useWarRoom(id, ready);

  const status = analysis?.status ?? "queued";
  const live = LIVE_STATUSES.has(status);
  const ended = TERMINAL.has(status);
  const now = useNow(live || status === "awaiting_approval");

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

  async function decide(d: Decision) {
    await api(`/api/analyses/${id}/resume`, { method: "POST", body: JSON.stringify(d) });
    setAnalysis((a) => (a ? { ...a, status: "resuming", interrupt: null } : a));
  }

  if (!ready) return null;
  if (error && !analysis) return <div className="page"><p className="error">{error}</p></div>;
  if (!analysis) return <div className="page"><div className="loading"><span className="spinner" /> Opening the war room…</div></div>;

  const phase = currentPhase(room);
  const started = room.startedAt ?? new Date(analysis.created_at).getTime();
  const finished = room.endedAt ?? (analysis.completed_at ? new Date(analysis.completed_at).getTime() : undefined);
  const elapsed = (ended ? finished ?? now : now) - started;
  const hasMemo = (status === "completed" || status === "degraded") && (analysis.final_report || analysis.final_summary);
  const showBanner = status === "failed" || status === "degraded" || status === "rejected" || status === "invalid";
  const card = (aid: AgentId, extra?: React.ReactNode) => <AgentCard key={aid} agent={room.agents[aid]} now={now} ended={ended} extra={extra} />;

  const writerExtra = room.narrative ? (
    <div className={`narrative ${room.agents.writer.status === "running" || status === "resuming" ? "is-live" : ""}`}>
      {room.narrative.slice(-1600)}
      {status === "resuming" && room.agents.editor.status === "idle" && <span className="caret" />}
    </div>
  ) : undefined;

  return (
    <div className="page warroom">
      <div className="wr-top">
        <Link href="/dashboard" className="back"><span>←</span> All analyses</Link>
      </div>

      <header className="wr-head">
        <div className="wr-title">
          <div className="eyebrow">{ended ? "Analysis" : "Live war room"}</div>
          <h1>{analysis.startup_name}</h1>
          <div className="wr-sub">
            <StatusBadge status={status} />
            <span className="muted"><Icon name="clock" size={13} /> {formatDuration(elapsed)}{ended ? " total" : " elapsed"}</span>
            {room.round > 0 && <span className="chip chip-warn">Critic ordered {room.round} revision round{room.round > 1 ? "s" : ""}</span>}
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
          const state = ended ? (i <= phase ? "done" : "skip") : i < phase ? "done" : i === phase ? "now" : "todo";
          return (
            <li key={p.label} className={`phase ph-${state}`}>
              <span className="ph-dot">{state === "done" ? "✓" : i + 1}</span>
              <span>{p.label}</span>
            </li>
          );
        })}
      </ol>

      {error && <p className="error">{error}</p>}
      {showBanner && <OutcomeBanner analysis={analysis} />}

      {status === "awaiting_approval" && analysis.interrupt && <ApprovalPanel payload={analysis.interrupt} onDecide={decide} />}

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
        <div className="memo-grid">
          <MemoViewer report={analysis.final_report} memo={analysis.final_summary} claims={room.claims} debates={room.debates} name={analysis.startup_name} />
          <ChatPanel analysisId={analysis.id} />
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
        </div>
        <aside className="wr-side">
          <CommsFeed items={room.feed} live={live} startedAt={room.startedAt} />
        </aside>
      </div>
    </div>
  );
}
