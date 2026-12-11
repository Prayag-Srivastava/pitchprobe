"use client";
import Link from "next/link";
import { useParams } from "next/navigation";
import { useState } from "react";
import type { Decision } from "@/components/ApprovalPanel";
import { Icon } from "@/components/Icon";
import { TERMINAL, WarRoomView } from "@/components/WarRoomView";
import { api } from "@/lib/api";
import { useRequireAuth } from "@/lib/useRequireAuth";
import { LIVE_STATUSES, useNow, useWarRoom } from "@/lib/useWarRoom";

export default function WarRoomPage() {
  const ready = useRequireAuth();
  const { id } = useParams<{ id: string }>();
  const { analysis, setAnalysis, room, error, connected } = useWarRoom(id, ready);
  const [exporting, setExporting] = useState(false);

  const status = analysis?.status ?? "queued";
  const now = useNow(LIVE_STATUSES.has(status) || status === "awaiting_approval");

  async function decide(d: Decision) {
    await api(`/api/analyses/${id}/resume`, { method: "POST", body: JSON.stringify(d) });
    setAnalysis((a) => (a ? { ...a, status: "resuming", interrupt: null } : a));
  }

  /** Download the run (its stored events + result) as JSON; save it as frontend/public/demo/run.json to make it the demo. */
  async function exportRun() {
    setExporting(true);
    try {
      const data = await api<{ analysis: { startup_name: string } }>(`/api/analyses/${id}/export`);
      const blob = new Blob([JSON.stringify(data, null, 1)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `pitchprobe-run-${data.analysis.startup_name.toLowerCase().replace(/[^a-z0-9]+/g, "-")}.json`;
      a.click();
      URL.revokeObjectURL(url);
    } finally {
      setExporting(false);
    }
  }

  if (!ready) return null;
  if (error && !analysis) return <div className="page"><p className="error">{error}</p></div>;
  if (!analysis) return <div className="page"><div className="loading"><span className="spinner" /> Opening the war room…</div></div>;

  return (
    <div className="page warroom">
      <div className="wr-top">
        <Link href="/dashboard" className="back"><span>←</span> All analyses</Link>
      </div>
      {error && <p className="error">{error}</p>}
      {!connected && LIVE_STATUSES.has(status) && (
        <p className="muted small"><span className="spinner" /> Reconnecting to live updates… The run keeps going, and the page catches up when it is back.</p>
      )}
      <WarRoomView
        analysis={analysis}
        room={room}
        now={now}
        onDecide={decide}
        actions={TERMINAL.has(status) ? (
          <button className="btn btn-ghost sm" onClick={exportRun} disabled={exporting} title="Download this run as JSON, for the demo replay">
            <Icon name="download" size={13} /> {exporting ? "Exporting…" : "Export run"}
          </button>
        ) : undefined}
      />
    </div>
  );
}
