"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { AgentAvatar } from "@/components/AgentAvatar";
import { DemoWarRoom } from "@/components/DemoWarRoom";
import { Icon, Logo } from "@/components/Icon";
import { AGENTS } from "@/lib/agents";
import { getToken } from "@/lib/api";

const FEATURES = [
  {
    icon: "bolt" as const,
    title: "Parallel specialists",
    text: "A supervisor fans the work out to market, risk and team agents that research at the same time with web search and your pitch deck (RAG).",
  },
  {
    icon: "check" as const,
    title: "Agents that check each other",
    text: "A fact-checker verifies every claim against sources. A critic scores the research and sends weak reports back for another round.",
  },
  {
    icon: "scale" as const,
    title: "Bull vs bear debate",
    text: "Contested points go to a debate chamber: a bull and a bear argue, and a judge rules. The rulings shape the final memo.",
  },
  {
    icon: "hand" as const,
    title: "You stay in control",
    text: "The graph pauses before the memo is written. Approve, steer the writer, edit findings, or reject. State is checkpointed, so it resumes exactly where it stopped.",
  },
];

const STACK = ["LangGraph", "LangChain", "FastAPI", "Express", "Socket.io", "BullMQ", "PostgreSQL", "Redis", "ChromaDB", "Next.js", "LangSmith", "MCP"];

export default function Landing() {
  const [authed, setAuthed] = useState(false);
  useEffect(() => setAuthed(!!getToken()), []);
  const cta = authed ? "/dashboard" : "/login?mode=register";

  return (
    <div className="landing">
      <nav className="land-nav">
        <Link href="/" className="brand"><Logo size={28} /> <span>Pitch<b>Probe</b></span></Link>
        <div className="land-links">
          <a href="#how">How it works</a>
          <a href="https://github.com/Prayag-Srivastava/pitchprobe" target="_blank" rel="noreferrer"><Icon name="github" size={16} /> GitHub</a>
          {authed ? (
            <Link href="/dashboard" className="btn btn-primary sm">Open dashboard</Link>
          ) : (
            <>
              <Link href="/login">Sign in</Link>
              <Link href="/login?mode=register" className="btn btn-primary sm">Get started</Link>
            </>
          )}
        </div>
      </nav>

      <header className="hero">
        <div className="hero-copy">
          <div className="eyebrow glow-pill"><span className="dot-live" /> Multi-agent due diligence, streamed live</div>
          <h1>
            A committee of AI agents.<br />
            <span className="grad">One investment memo.</span><br />
            Watch them argue.
          </h1>
          <p className="lead">
            Name a startup and drop in its pitch deck. PitchProbe&apos;s agents research in parallel, fact-check each
            other, debate the contested points, and pause for your approval before writing a VC-grade memo.
          </p>
          <div className="hero-cta">
            <Link href={cta} className="btn btn-primary lg">Launch an analysis <Icon name="arrow" size={18} /></Link>
            <Link href="/demo" className="btn btn-ghost lg"><Icon name="play" size={16} /> Watch demo</Link>
          </div>
          <div className="cast">
            {AGENTS.filter((a) => a.id !== "validate").map((a) => (
              <span key={a.id} className="cast-item" title={`${a.name}: ${a.role}`}>
                <AgentAvatar id={a.id} size={34} status="done" />
              </span>
            ))}
            <span className="muted small">and you, at the approval gate</span>
          </div>
        </div>
        <div className="hero-demo">
          <DemoWarRoom />
        </div>
      </header>

      <section id="how" className="land-section">
        <h2 className="center">Not one chatbot. A whole investment committee.</h2>
        <p className="center muted lead narrow">
          Every step is a node in a LangGraph state machine. Each event streams over WebSockets, so you see
          every thought, tool call, handoff and verdict as it happens.
        </p>
        <div className="features">
          {FEATURES.map((f) => (
            <div key={f.title} className="feature">
              <div className="feature-icon"><Icon name={f.icon} size={22} /></div>
              <h3>{f.title}</h3>
              <p>{f.text}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="land-section">
        <h2 className="center">Meet the committee</h2>
        <div className="roster">
          {AGENTS.map((a, i) => (
            <div key={a.id} className="roster-item" style={{ ["--c" as string]: a.color, animationDelay: `${i * 60}ms` }}>
              <AgentAvatar id={a.id} size={44} status="done" />
              <div>
                <strong>{a.name}</strong>
                <span>{a.role}</span>
              </div>
            </div>
          ))}
        </div>
      </section>

      <section className="land-section">
        <div className="stack-strip">
          {STACK.map((s) => <span key={s}>{s}</span>)}
        </div>
      </section>

      <section className="land-section cta-band">
        <h2>Run your first analysis in under three minutes.</h2>
        <Link href={cta} className="btn btn-primary lg">Get started <Icon name="arrow" size={18} /></Link>
      </section>

      <footer className="land-foot">
        <span><Logo size={18} /> PitchProbe</span>
        <span className="muted">Built by Prayag Srivastava</span>
      </footer>
    </div>
  );
}
