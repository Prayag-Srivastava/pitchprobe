"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useState } from "react";
import { AgentTimeline } from "@/components/AgentTimeline";
import { ApprovalPanel, type Decision } from "@/components/ApprovalPanel";
import { ChatPanel } from "@/components/ChatPanel";
import { OutcomeBanner } from "@/components/OutcomeBanner";
import { ReportView } from "@/components/ReportView";
import { StatusBadge } from "@/components/StatusBadge";
import { api } from "@/lib/api";
import { getSocket } from "@/lib/socket";
import { buildTimeline } from "@/lib/timeline";
import type { AgentEvent, Analysis, StoredEvent } from "@/lib/types";
import { useRequireAuth } from "@/lib/useRequireAuth";

const LIVE = new Set(["queued", "running", "resuming"]);

export default function AnalysisPage() {
  const ready = useRequireAuth();
  const { id } = useParams<{ id: string }>();
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [events, setEvents] = useState<AgentEvent[]>([]);
  const [narrative, setNarrative] = useState("");
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    const r = await api<{ analysis: Analysis; events: StoredEvent[]; narrative: string | null }>(`/api/analyses/${id}`);
    setAnalysis(r.analysis);
    setEvents(r.events.map((e) => e.payload));
    setNarrative(r.narrative ?? "");
  }, [id]);

  useEffect(() => {
    if (!ready) return;
    load().catch((e) => setError(e.message));
    const socket = getSocket();
    const subscribe = () => socket.emit("analysis:subscribe", { analysisId: id }, (ack: { ok: boolean; error?: string }) => {
      if (!ack?.ok) setError(ack?.error ?? "could not subscribe to live updates");
    });
    const onEvent = (e: AgentEvent & { analysisId: string }) => {
      if (e.analysisId !== id) return;
      if (e.type === "narrative_token") setNarrative((n) => n + (e.text ?? ""));
      else setEvents((prev) => [...prev, e]);
    };
    const onStatus = (s: { analysisId: string; status: Analysis["status"] }) => {
      if (s.analysisId !== id) return;
      setAnalysis((a) => (a ? { ...a, status: s.status } : a));
      // terminal / paused states carry big payloads: refetch the row instead of trusting the socket
      if (!LIVE.has(s.status)) load().catch(() => {});
    };
    subscribe();
    socket.on("connect", subscribe); // re-join the room after reconnects
    socket.on("analysis:event", onEvent);
    socket.on("analysis:status", onStatus);
    return () => {
      socket.emit("analysis:unsubscribe", { analysisId: id });
      socket.off("connect", subscribe);
      socket.off("analysis:event", onEvent);
      socket.off("analysis:status", onStatus);
    };
  }, [ready, id, load]);

  const nodes = useMemo(() => buildTimeline(events), [events]);

  async function decide(d: Decision) {
    await api(`/api/analyses/${id}/resume`, { method: "POST", body: JSON.stringify(d) });
    setAnalysis((a) => (a ? { ...a, status: "resuming", interrupt: null } : a));
    setNarrative("");
  }

  if (!ready) return null;
  if (error && !analysis) return <p className="error">{error}</p>;
  if (!analysis) return <p className="muted">Loading…</p>;

  const live = LIVE.has(analysis.status);
  return (
    <div className="stack">
      <div className="row">
        <Link href="/" className="small">← All analyses</Link>
      </div>
      <div className="row">
        <h1>{analysis.startup_name}</h1>
        <StatusBadge status={analysis.status} />
      </div>
      {error && <p className="error">{error}</p>}
      <div className="grid grid-main">
        <div className="card">
          <h2>Agents</h2>
          <AgentTimeline nodes={nodes} live={live} />
        </div>
        <div>
          {analysis.status === "awaiting_approval" && analysis.interrupt && (
            <ApprovalPanel payload={analysis.interrupt} onDecide={decide} />
          )}
          {narrative && live && (
            <div className="card">
              <h2>Live briefing</h2>
              <div className={`narrative ${live ? "cursor" : ""}`}>{narrative}</div>
            </div>
          )}
          {live && !narrative && (
            <div className="card">
              <p className="muted">
                {analysis.status === "resuming" ? "Writing the investment memo…" : "Agents are researching. This usually takes 1 to 3 minutes."}
              </p>
            </div>
          )}
          {(analysis.status === "failed" || analysis.status === "degraded" || analysis.status === "rejected") && (
            <OutcomeBanner analysis={analysis} />
          )}
          {analysis.status === "invalid" && (
            <div className="card"><p className="error">{analysis.final_summary ?? "The startup name was rejected."}</p></div>
          )}
          {(analysis.status === "completed" || analysis.status === "degraded") && (
            <>
              <ReportView report={analysis.final_report} summary={analysis.final_summary} />
              <ChatPanel analysisId={analysis.id} />
            </>
          )}
        </div>
      </div>
    </div>
  );
}
