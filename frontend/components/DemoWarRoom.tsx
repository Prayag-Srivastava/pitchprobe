"use client";
import { useEffect, useMemo, useState } from "react";
import { AGENTS, type AgentId } from "@/lib/agents";
import { demoScript } from "@/lib/demoScript";
import { applyEvents, emptyWarRoom, type WarRoom } from "@/lib/warroom";
import { AgentCard } from "./AgentCard";
import { CommsFeed } from "./CommsFeed";
import { PipelineGraph } from "./PipelineGraph";

/** Landing-page hero: replays a scripted run through the real war room components, on a loop. */
export function DemoWarRoom() {
  const script = useMemo(demoScript, []);
  const [room, setRoom] = useState<WarRoom>(emptyWarRoom);
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    let cancelled = false;
    let start = performance.now();
    let i = 0;
    let st = emptyWarRoom();
    let raf = 0;
    let lastSec = 0;
    const tick = () => {
      if (cancelled) return;
      const t = performance.now() - start;
      const batch = [];
      while (i < script.length && script[i][0] <= t) {
        batch.push({ ...script[i][1], _t: Date.now() });
        i += 1;
      }
      if (batch.length) {
        st = applyEvents(st, batch);
        setRoom(st);
      }
      const sec = Math.floor(Date.now() / 1000);
      if (sec !== lastSec) {
        lastSec = sec;
        setNow(Date.now());
      }
      if (i >= script.length && t > script[script.length - 1][0] + 4000) {
        // loop
        start = performance.now();
        i = 0;
        st = emptyWarRoom();
        setRoom(st);
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => {
      cancelled = true;
      cancelAnimationFrame(raf);
    };
  }, [script]);

  const statuses = Object.fromEntries(AGENTS.map((a) => [a.id, { status: room.agents[a.id].status, runs: room.agents[a.id].runs }])) as Record<AgentId, { status: WarRoom["agents"]["market"]["status"]; runs: number }>;
  const ended = room.endedAt != null;

  return (
    <div className="demo">
      <div className="demo-chrome">
        <span /><span /><span />
        <div className="demo-url">pitchprobe.app/analyses/medlyne</div>
      </div>
      <div className="demo-body">
        <PipelineGraph statuses={statuses} ended={ended} />
        <div className="demo-grid">
          <div className="cards cards-3 compact">
            <AgentCard agent={room.agents.market} now={now} ended={ended} />
            <AgentCard agent={room.agents.risk} now={now} ended={ended} />
            <AgentCard agent={room.agents.team} now={now} ended={ended} />
          </div>
          <CommsFeed items={room.feed.filter((f) => f.kind !== "tool")} live={!ended} startedAt={room.startedAt} />
        </div>
      </div>
    </div>
  );
}
