"use client";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { getSocket } from "./socket";
import type { AgentEvent, Analysis, StoredEvent } from "./types";
import { applyEvents, emptyWarRoom, type TimedEvent, type WarRoom } from "./warroom";

export const LIVE_STATUSES = new Set(["queued", "running", "resuming"]);

/** With no live event for this long during a run, refetch the stored events in case the socket missed some. */
const STALE_MS = 20_000;
/**
 * While a run is live and the tab is visible, ping the API this often. Free hosts
 * (Render) put a service to sleep after ~15 min without HTTP requests, and the
 * worker that drives the run lives in the same process.
 */
const KEEPALIVE_MS = 4 * 60_000;

/**
 * Loads an analysis with its stored events, then follows the Socket.io room.
 * Live events are buffered and folded into the war room once per animation frame,
 * so a burst of tokens from three parallel agents costs one render, not hundreds.
 *
 * Events sent while the socket was down (a phone switching apps, a sleeping host,
 * a network blip) are never replayed by Socket.io, so the page rebuilds itself from
 * the stored events whenever it may have missed some: on reconnect, when the tab
 * becomes visible again, and when a live run has gone quiet for a while.
 */
export function useWarRoom(id: string, enabled: boolean) {
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [room, setRoom] = useState<WarRoom>(emptyWarRoom);
  const [error, setError] = useState<string | null>(null);
  const buffer = useRef<TimedEvent[]>([]);
  const frame = useRef<number | null>(null);
  const loaded = useRef(false);
  const lastEvent = useRef(Date.now());
  const status = useRef<Analysis["status"] | null>(null);
  const [connected, setConnected] = useState(true);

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
    lastEvent.current = Date.now();
    status.current = r.analysis.status;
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

  /** Rebuild the room from the stored events (they include everything the socket may have missed). */
  const inflight = useRef<Promise<void> | null>(null);
  const resync = useCallback(() => {
    // reconnect + tab focus often fire together: share one refetch
    inflight.current ??= (async () => {
      loaded.current = false;
      try {
        await load();
        setError(null);
      } catch (e) {
        loaded.current = true; // keep following live events; the next resync tries again
        throw e;
      } finally {
        inflight.current = null;
      }
    })();
    return inflight.current;
  }, [load]);

  useEffect(() => {
    if (!enabled) return;
    loaded.current = false;
    setRoom(emptyWarRoom());
    load().catch((e) => setError(e.message));
    const socket = getSocket();
    setConnected(socket.connected);
    // A connect after the socket has been up once is a reconnect: events in between were lost.
    let seen = socket.connected;
    const subscribe = () =>
      socket.emit("analysis:subscribe", { analysisId: id }, (ack: { ok: boolean; error?: string }) => {
        if (!ack?.ok) setError(ack?.error ?? "could not subscribe to live updates");
      });
    const onConnect = () => {
      setConnected(true);
      subscribe();
      if (seen && loaded.current) resync().catch(() => {});
      seen = true;
    };
    const onDisconnect = () => setConnected(false);
    const onVisible = () => {
      if (document.visibilityState === "visible" && loaded.current) resync().catch(() => {});
    };
    const onEvent = (e: AgentEvent & { analysisId: string }) => {
      if (e.analysisId !== id) return;
      lastEvent.current = Date.now();
      if (!loaded.current && e.type !== "agent_token" && e.type !== "narrative_token") return; // history will include it
      push({ ...e, _t: Date.now() });
    };
    const onStatus = (s: { analysisId: string; status: Analysis["status"] }) => {
      if (s.analysisId !== id) return;
      lastEvent.current = Date.now();
      status.current = s.status;
      setAnalysis((a) => (a ? { ...a, status: s.status } : a));
      // terminal / paused states carry big payloads: refetch the row instead of trusting the socket
      if (!LIVE_STATUSES.has(s.status)) load().catch(() => {});
    };
    // A live run that has gone quiet may have lost events: check the stored ones.
    const staleTimer = setInterval(() => {
      const live = status.current != null && LIVE_STATUSES.has(status.current);
      if (live && loaded.current && document.visibilityState === "visible" && Date.now() - lastEvent.current > STALE_MS) {
        resync().catch(() => {});
      }
    }, STALE_MS / 2);
    const keepAlive = setInterval(() => {
      const live = status.current != null && LIVE_STATUSES.has(status.current);
      if (live && document.visibilityState === "visible") api("/health").catch(() => {});
    }, KEEPALIVE_MS);

    if (socket.connected) subscribe();
    socket.on("connect", onConnect);
    socket.on("disconnect", onDisconnect);
    socket.on("connect_error", onDisconnect);
    socket.on("analysis:event", onEvent);
    socket.on("analysis:status", onStatus);
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      socket.emit("analysis:unsubscribe", { analysisId: id });
      socket.off("connect", onConnect);
      socket.off("disconnect", onDisconnect);
      socket.off("connect_error", onDisconnect);
      socket.off("analysis:event", onEvent);
      socket.off("analysis:status", onStatus);
      document.removeEventListener("visibilitychange", onVisible);
      clearInterval(staleTimer);
      clearInterval(keepAlive);
      if (frame.current != null) cancelAnimationFrame(frame.current);
      frame.current = null;
      buffer.current = [];
    };
  }, [enabled, id, load, push, resync]);

  return { analysis, setAnalysis, room, error, connected, reload: resync };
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
