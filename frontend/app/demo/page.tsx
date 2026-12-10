"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { Icon, Logo } from "@/components/Icon";
import { WarRoomView } from "@/components/WarRoomView";
import { loadDemoRun, useReplay, type RunExport, type Speed } from "@/lib/replay";

/** "Watch demo": replays a recorded run through the live war room. No account, backend or API calls. */
export default function DemoPage() {
  const [run, setRun] = useState<RunExport | null>(null);
  const [speed, setSpeed] = useState<Speed>("fast");
  const { analysis, room, now, progress, restart } = useReplay(run, speed);

  useEffect(() => {
    loadDemoRun().then(setRun);
  }, []);

  if (!run || !analysis) return <div className="page"><div className="loading"><span className="spinner" /> Loading the demo run…</div></div>;

  const recordedOn = run.exported_at ? new Date(run.analysis.created_at ?? run.exported_at).toLocaleDateString() : null;

  return (
    <div className="page warroom">
      <div className="wr-top">
        <Link href="/" className="back"><Logo size={18} /> PitchProbe</Link>
      </div>
      <div className="replay-bar">
        <Icon name="play" size={15} />
        <span className="small">
          {run.source === "scripted"
            ? "Scripted sample run, replayed in the real war room UI."
            : `Recorded run${recordedOn ? ` from ${recordedOn}` : ""}, replayed event by event. No API calls are made.`}
        </span>
        <div className="replay-progress"><i style={{ width: `${Math.round(progress * 100)}%` }} /></div>
        <select className="replay-speed" value={speed} onChange={(e) => setSpeed(e.target.value as Speed)} aria-label="Replay speed">
          <option value="fast">Fast (idle gaps skipped)</option>
          <option value="real">Real time</option>
        </select>
        <button className="btn btn-ghost sm" onClick={restart}>Restart</button>
        <Link href="/login?mode=register" className="btn btn-primary sm">Run your own <Icon name="arrow" size={13} /></Link>
      </div>
      <WarRoomView analysis={analysis} room={room} now={now} replay eyebrow={run.source === "scripted" ? "Demo replay (scripted sample)" : "Replay of a recorded run"} />
    </div>
  );
}
