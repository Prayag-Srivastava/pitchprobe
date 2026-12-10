"use client";
import { memo, useEffect, useRef, useState } from "react";
import { AGENT_BY_ID } from "@/lib/agents";
import type { FeedItem } from "@/lib/warroom";
import { AgentAvatar } from "./AgentAvatar";
import { Icon } from "./Icon";

function who(id: FeedItem["from"]) {
  return id === "system" ? "PitchProbe" : AGENT_BY_ID[id].name;
}

const KIND_LABEL: Partial<Record<FeedItem["kind"], string>> = {
  dispatch: "dispatch",
  handoff: "handoff",
  tool: "tool call",
  verdict: "verdict",
  human: "decision",
  error: "error",
};

function Feed({ items, live, startedAt }: { items: FeedItem[]; live: boolean; startedAt?: number }) {
  const ref = useRef<HTMLDivElement>(null);
  const [stick, setStick] = useState(true);
  const [hideTools, setHideTools] = useState(false);
  const shown = hideTools ? items.filter((i) => i.kind !== "tool") : items;

  useEffect(() => {
    const el = ref.current;
    if (el && stick) el.scrollTop = el.scrollHeight;
  }, [shown.length, stick]);

  return (
    <section className="panel feed-panel">
      <header className="panel-head">
        <h3>
          Agent comms
          {live && <span className="live-tag"><span className="dot-live" /> LIVE</span>}
        </h3>
        <label className="toggle small">
          <input type="checkbox" checked={!hideTools} onChange={(e) => setHideTools(!e.target.checked)} /> tool calls
        </label>
      </header>
      <div
        className="feed"
        ref={ref}
        onScroll={(e) => {
          const el = e.currentTarget;
          setStick(el.scrollHeight - el.scrollTop - el.clientHeight < 40);
        }}
      >
        {shown.length === 0 && <p className="muted small pad">Messages between agents will appear here as they work.</p>}
        {shown.map((m) => (
          <div key={m.id} className={`msg msg-${m.kind} ${m.tone ? `tone-${m.tone}` : ""}`}>
            <AgentAvatar id={m.from} size={26} status={m.from === "system" ? "idle" : "done"} />
            <div className="msg-body">
              <div className="msg-head">
                <strong style={m.from !== "system" ? { color: AGENT_BY_ID[m.from].color } : undefined}>{who(m.from)}</strong>
                {m.to && m.to.length > 0 && (
                  <>
                    <Icon name="arrow" size={12} className="muted" />
                    {m.to.map((t) => (
                      <strong key={t} style={{ color: AGENT_BY_ID[t].color }}>{AGENT_BY_ID[t].name}</strong>
                    ))}
                  </>
                )}
                {KIND_LABEL[m.kind] && <span className={`kind kind-${m.kind}`}>{KIND_LABEL[m.kind]}</span>}
                <span className="msg-time">{startedAt ? `+${Math.max(0, Math.round((m.t - startedAt) / 1000))}s` : ""}</span>
              </div>
              <div className="msg-text">{m.text}</div>
              {m.detail && (
                <details className="err-details">
                  <summary>details</summary>
                  <pre>{m.detail}</pre>
                </details>
              )}
            </div>
          </div>
        ))}
      </div>
      {!stick && (
        <button className="jump" onClick={() => setStick(true)}>Jump to latest ↓</button>
      )}
    </section>
  );
}

export const CommsFeed = memo(Feed);
