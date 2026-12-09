"use client";
import { memo } from "react";
import { debateTurns, type Debate } from "@/lib/warroom";
import { Icon } from "./Icon";

function Bubble({ side, children, live }: { side: "bull" | "bear" | "judge"; children: React.ReactNode; live?: boolean }) {
  const label = side === "bull" ? "Bull" : side === "bear" ? "Bear" : "Judge";
  return (
    <div className={`bubble-row side-${side}`}>
      <span className={`speaker sp-${side}`}>{side === "bull" ? "▲" : side === "bear" ? "▼" : <Icon name="gavel" size={14} />}</span>
      <div className={`speech sp-${side}`}>
        <div className="speech-label">{label}</div>
        <div>{children}{live && <span className="caret" />}</div>
      </div>
    </div>
  );
}

function Arena({ topics, debates, live, running }: { topics: string[]; debates: Debate[]; live: string; running: boolean }) {
  const allTopics = Array.from(new Set([...topics, ...debates.map((d) => d.topic)]));
  if (allTopics.length === 0) return null;

  // While the Debate Chamber streams, show the transcript as alternating speakers.
  // Turns up to the last judged topic are already shown as finished exchanges above.
  const all = running ? debateTurns(live) : [];
  const judged = debates.filter((d) => d.verdict).length;
  const judgeAt = all.map((t, i) => (t.side === "judge" ? i : -1)).filter((i) => i >= 0);
  const turns = judged > 0 && judgeAt[judged - 1] != null ? all.slice(judgeAt[judged - 1] + 1) : all;

  return (
    <section className="panel debate">
      <header className="panel-head">
        <h3><Icon name="scale" size={16} /> Debate chamber</h3>
        <span className="muted small">Contested points argued by a bull and a bear, ruled on by a judge</span>
      </header>
      {allTopics.map((topic, i) => {
        const d = debates.find((x) => x.topic === topic);
        const hasArgs = d?.bull_argument || d?.bear_argument;
        return (
          <div key={topic} className="debate-topic">
            <div className="topic-head">
              <span className="topic-no">#{i + 1}</span>
              <span className="topic-text">{topic}</span>
              {d?.winner ? (
                <span className={`winner w-${d.winner}`}>{d.winner === "draw" ? "Draw" : `${d.winner.toUpperCase()} wins`}{d.confidence ? ` · ${d.confidence}` : ""}</span>
              ) : (
                running && <span className="chip"><span className="typing"><i /><i /><i /></span> arguing</span>
              )}
            </div>
            {hasArgs && (
              <div className="exchange">
                {d?.bull_argument && <Bubble side="bull">{d.bull_argument}</Bubble>}
                {d?.bear_argument && <Bubble side="bear">{d.bear_argument}</Bubble>}
              </div>
            )}
            {d?.verdict && <Bubble side="judge">{d.verdict}</Bubble>}
          </div>
        );
      })}
      {running && turns.length > 0 && (
        <div className="exchange live-exchange">
          <div className="sub-head"><span className="dot-live" /> Live transcript</div>
          {turns.map((t, i, arr) =>
            t.side === "note" ? (
              <p key={i} className="muted small">{t.text}</p>
            ) : (
              <Bubble key={i} side={t.side} live={i === arr.length - 1}>{t.text}</Bubble>
            ),
          )}
        </div>
      )}
    </section>
  );
}

export const DebateArena = memo(Arena);
