"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { getSocket } from "./socket";
import type { AgentEvent, Analysis, StoredEvent } from "./types";
import { applyEvents, emptyWarRoom, type TimedEvent, type WarRoom } from "./warroom";

export const LIVE_STATUSES = new Set(["queued", "running", "resuming"]);

/**
 * Loads an analysis with its stored events, then follows the Socket.io room.
 * Live events are buffered and folded into the war room once per animation frame,
 * so a burst of tokens from three parallel agents costs one render, not hundreds.
 */
export function useWarRoom(id: string, enabled: boolean) {
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [room, setRoom] = useState<WarRoom>(emptyWarRoom);
  const [error, setError] = useState<string | null>(null);
  const buffer = useRef<TimedEvent[]>([]);
  const frame = useRef<number | null>(null);
  const loaded = useRef(false);

  const flush = useCallback(() => {
    frame.current = null;
    const batch = buffer.current;
    buffer.current = [];
    if (batch.length) setRoom((r) => applyEvents(r, batch));
  }, []);

  const push = useCallback(
    (e: TimedEvent) => {
      buffer.current.push(e);
      if (frame.current == null) frame.current = requestAnimationFrame(flush);
    },
    [flush],
  );

  const load = useCallback(async () => {
    const r = await api<{ analysis: Analysis; events: StoredEvent[]; narrative: string | null }>(`/api/analyses/${id}`);
    setAnalysis(r.analysis);
    if (!loaded.current) {
      // First load: rebuild the room from history, then live events append to it.
      loaded.current = true;
      const history: TimedEvent[] = r.events.map((e) => ({ ...e.payload, _t: new Date(e.created_at).getTime() }));
      const pending = buffer.current;
      buffer.current = [];
      setRoom(() => {
        let st = applyEvents(emptyWarRoom(), history);
        if (r.narrative) st = { ...st, narrative: r.narrative };
        return applyEvents(st, pending);
      });
    }
  }, [id]);

  useEffect(() => {
    if (!enabled) return;
    loaded.current = false;
    setRoom(emptyWarRoom());
    load().catch((e) => setError(e.message));
    const socket = getSocket();
    const subscribe = () =>
      socket.emit("analysis:subscribe", { analysisId: id }, (ack: { ok: boolean; error?: string }) => {
        if (!ack?.ok) setError(ack?.error ?? "could not subscribe to live updates");
      });
    const onEvent = (e: AgentEvent & { analysisId: string }) => {
      if (e.analysisId !== id) return;
      if (!loaded.current && e.type !== "agent_token" && e.type !== "narrative_token") return; // history will include it
      push({ ...e, _t: Date.now() });
    };
    const onStatus = (s: { analysisId: string; status: Analysis["status"] }) => {
      if (s.analysisId !== id) return;
      setAnalysis((a) => (a ? { ...a, status: s.status } : a));
      // terminal / paused states carry big payloads: refetch the row instead of trusting the socket
      if (!LIVE_STATUSES.has(s.status)) load().catch(() => {});
    };
    subscribe();
    socket.on("connect", subscribe);
    socket.on("analysis:event", onEvent);
    socket.on("analysis:status", onStatus);
    return () => {
      socket.emit("analysis:unsubscribe", { analysisId: id });
      socket.off("connect", subscribe);
      socket.off("analysis:event", onEvent);
      socket.off("analysis:status", onStatus);
      if (frame.current != null) cancelAnimationFrame(frame.current);
      frame.current = null;
      buffer.current = [];
    };
  }, [enabled, id, load, push]);

  return { analysis, setAnalysis, room, error, reload: load };
}

/** Current time, re-rendered every `ms` while `active`. */
export function useNow(active: boolean, ms = 1000) {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!active) return;
    const t = setInterval(() => setNow(Date.now()), ms);
    return () => clearInterval(t);
  }, [active, ms]);
  return now;
}

export function formatDuration(ms: number) {
  if (!Number.isFinite(ms) || ms < 0) return "0s";
  const sec = Math.round(ms / 1000);
  if (sec < 60) return `${sec}s`;
  return `${Math.floor(sec / 60)}m ${String(sec % 60).padStart(2, "0")}s`;
}
