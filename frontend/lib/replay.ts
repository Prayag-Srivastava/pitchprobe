"use client";
/**
 * Demo replay: plays an exported run (GET /api/analyses/:id/export, saved as
 * public/demo/run.json) back through the same reducer and components as a live run.
 * No backend and no API keys are involved, so it works for anyone opening the site.
 */
import { useEffect, useRef, useState } from "react";
import { demoScript } from "./demoScript";
import type { Analysis, AnalysisStatus, FinalReport, RunHealth } from "./types";
import { applyEvents, emptyWarRoom, type TimedEvent, type WarRoom } from "./warroom";

export interface RunExport {
  format: "pitchprobe-run@1";
  exported_at?: string;
  source?: "recorded" | "scripted";
  analysis: {
    id?: string;
    startup_name: string;
    status: AnalysisStatus;
    final_report: FinalReport | null;
    final_summary: string | null;
    health?: RunHealth | null;
    error?: string | null;
    created_at?: string;
    completed_at?: string | null;
  };
  /** Stored events in order; `t` is milliseconds since the first event. */
  events: (TimedEvent & { t: number })[];
}

export type Speed = "fast" | "real";
/** In fast mode no pause between two events is longer than this (a real run takes ~10 minutes). */
const FAST_MAX_GAP_MS = 900;

export async function loadDemoRun(url = "/demo/run.json"): Promise<RunExport> {
  try {
    const res = await fetch(url, { cache: "no-store" });
    if (res.ok) {
      const run = (await res.json()) as RunExport;
      if (run?.format === "pitchprobe-run@1" && Array.isArray(run.events) && run.events.length) return { source: "recorded", ...run };
    }
  } catch {
    /* fall through to the scripted sample */
  }
  return scriptedRun();
}

/** The landing page's scripted run, in the export format, for when no recorded run is bundled. */
export function scriptedRun(): RunExport {
  const events = demoScript().map(([t, e]) => ({ ...e, t }));
  return {
    format: "pitchprobe-run@1",
    source: "scripted",
    analysis: {
      startup_name: "Medlyne (sample)",
      status: "completed",
      health: { outcome: "ok", reason: "", failed_agents: [], succeeded_agents: ["market", "risk", "team"], errors: [], rate_limited: false },
      final_report: {
        startup_name: "Medlyne",
        investment_recommendation: "invest_with_caution",
        confidence_in_recommendation: "medium",
        executive_summary: "Strong team and real workflow lock-in in a large clinic-software market; cash runway is the main risk.",
        key_strengths: ["Founders with a prior exit in health-tech", "128% net revenue retention", "Workflow lock-in across scheduling, billing and notes"],
        key_concerns: ["Deck TAM of $52B counts adjacent markets", "16-month CAC payback", "SOC 2 audit not yet complete"],
        red_flags: [],
        due_diligence_next_steps: ["Rebuild the TAM bottom-up", "Review the SOC 2 timeline", "Check cohort-level payback"],
      },
      final_summary:
        "# Medlyne: invest with caution\n\nThis is a scripted sample run, shown because no recorded run is bundled with this deployment. " +
        "Export a real run from its analysis page and save it as `frontend/public/demo/run.json` to replay that instead.",
    },
    events,
  };
}

function statusAfter(prev: AnalysisStatus, e: TimedEvent, run: RunExport): AnalysisStatus {
  switch (e.type) {
    case "interrupt":
      return "awaiting_approval";
    case "node_started":
      return prev === "awaiting_approval" ? "resuming" : prev;
    case "node_completed":
      return prev === "awaiting_approval" && e.node === "approval_gate" ? "resuming" : prev;
    case "completed":
    case "error":
      return run.analysis.status;
    default:
      return prev;
  }
}

/** Plays `run` through applyEvents on a timer. Returns the replayed analysis row and war room. */
export function useReplay(run: RunExport | null, speed: Speed) {
  const [room, setRoom] = useState<WarRoom>(emptyWarRoom);
  const [status, setStatus] = useState<AnalysisStatus>("queued");
  const [progress, setProgress] = useState(0);
  const [now, setNow] = useState(() => Date.now());
  const [epoch, setEpoch] = useState(0);
  const speedRef = useRef(speed);
  speedRef.current = speed;

  useEffect(() => {
    if (!run) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let st = emptyWarRoom();
    let s: AnalysisStatus = "running";
    let i = 0;
    let clock = Date.now(); // replayed wall-clock time of the last event
    setRoom(st);
    setStatus(s);
    setProgress(0);

    const step = () => {
      if (cancelled) return;
      const batch: TimedEvent[] = [];
      const t0 = run.events[i]?.t ?? 0;
      // Events recorded within the same few ms are applied together (token bursts).
      while (i < run.events.length && run.events[i].t - t0 < 30) {
        const { t, ...e } = run.events[i];
        batch.push({ ...e, _t: clock + (t - t0) });
        s = statusAfter(s, e, run);
        i += 1;
      }
      st = applyEvents(st, batch);
      setRoom(st);
      setStatus(s);
      setProgress(i / run.events.length);
      setNow(clock);
      if (i >= run.events.length) return;
      const gap = Math.max(0, run.events[i].t - run.events[i - 1].t);
      const wait = speedRef.current === "fast" ? Math.min(gap, FAST_MAX_GAP_MS) : gap;
      clock += wait;
      timer = setTimeout(step, wait);
    };
    step();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [run, epoch]);

  const done = run != null && progress >= 1;
  const analysis: Analysis | null = run
    ? {
        id: run.analysis.id ?? "demo",
        startup_name: run.analysis.startup_name,
        status: done ? run.analysis.status : status === "queued" ? "running" : status,
        interrupt: status === "awaiting_approval" ? { type: "approval" } : null,
        final_report: done ? run.analysis.final_report : null,
        final_summary: done ? run.analysis.final_summary : null,
        error: done ? run.analysis.error ?? null : null,
        health: done ? run.analysis.health ?? null : null,
        created_at: run.analysis.created_at ?? new Date(room.startedAt ?? now).toISOString(),
        completed_at: null,
      }
    : null;

  return { analysis, room, now, progress, restart: () => setEpoch((n) => n + 1) };
}
