"use client";
import Link from "next/link";
import { useEffect, useState } from "react";
import { AgentAvatar } from "@/components/AgentAvatar";
import { DemoWarRoom } from "@/components/DemoWarRoom";
import { Icon, Wordmark } from "@/components/Icon";
import { AGENTS, type AgentId } from "@/lib/agents";
import { getToken } from "@/lib/api";

const STEPS: { title: string; text: string; agents: AgentId[] }[] = [
  {
    title: "Research, in parallel",
    text: "The supervisor reads the request and sends a market analyst, a risk officer and a talent scout off at the same time. They search the web and, if you attached one, the pitch deck.",
    agents: ["supervisor", "market", "risk", "team"],
  },
  {
    title: "Check each other",
    text: "A fact-checker tests every claim against independent sources. A critic scores the reports and sends weak ones back for another round.",
    agents: ["fact_check", "critic"],
  },
  {
    title: "Argue the hard parts",
    text: "Anything still contested goes to a debate. A bull and a bear make their case, and a judge rules. The rulings are carried into the memo.",
    agents: ["debate"],
  },
  {
    title: "Wait for your call",
    text: "The run pauses before anything is written. Approve it, steer the writer, edit a finding, or reject it. State is checkpointed, so it resumes exactly where it stopped.",
    agents: ["approval", "writer", "editor"],
  },
];

const STACK: [string, string][] = [
  ["Orchestration", "LangGraph state machine, LangChain agents, checkpointed with Postgres"],
  ["Models", "Groq and Gemini, chosen per agent, with automatic fallback"],
  ["Retrieval", "Pitch decks chunked and embedded into ChromaDB"],
  ["Realtime", "Express, Socket.io and BullMQ on Redis, one event per token"],
  ["Frontend", "Next.js and React, no UI kit"],
  ["Tooling", "LangSmith tracing, offline evals, MCP tool servers"],
];

export default function Landing() {
  const [authed, setAuthed] = useState(false);
  useEffect(() => setAuthed(!!getToken()), []);
  const cta = authed ? "/dashboard" : "/login?mode=register";

  return (
    <div className="landing">
      <nav className="site-nav">
        <Link href="/" className="brand"><Wordmark /></Link>
        <div className="site-links">
          <a href="#how" className="hide-sm">How it works</a>
          <a href="#memo" className="hide-sm">The memo</a>
          <a href="https://github.com/Prayag-Srivastava/pitchprobe" target="_blank" rel="noreferrer" className="hide-sm">GitHub</a>
          {authed ? (
            <Link href="/dashboard" className="btn btn-primary sm">Open analyses</Link>
          ) : (
            <>
              <Link href="/login">Sign in</Link>
              <Link href="/login?mode=register" className="btn btn-primary sm">Get started</Link>
            </>
          )}
        </div>
      </nav>

      <header className="l-hero">
        <p className="kicker">Startup due diligence · multi-agent · streamed live</p>
        <h1>
          Nine agents look into a startup.<br />
          <em>They don&apos;t always agree.</em>
        </h1>
        <div className="l-hero-row">
          <p className="lead">
            Give PitchProbe a company name and, if you have it, the pitch deck. Specialists research it side by side,
            a fact-checker and a critic push back on what they find, and the disputed points get argued out before an
            investment memo is written. You see every step as it happens, and you sign off before the memo exists.
          </p>
          <div className="l-cta">
            <Link href={cta} className="btn btn-primary lg">Start an analysis <Icon name="arrow" size={17} /></Link>
            <Link href="/demo" className="btn lg"><Icon name="play" size={14} /> Watch a recorded run</Link>
          </div>
        </div>
      </header>

      <figure className="l-demo">
        <DemoWarRoom />
        <figcaption>
          <span>Fig. 1</span> A scripted run, drawn by the same components as a real one: the pipeline, the three
          specialists and the message log between agents.
        </figcaption>
      </figure>

      <section id="how" className="l-section">
        <div className="l-head">
          <span className="l-num">01</span>
          <h2>How a run works</h2>
        </div>
        <ol className="steps">
          {STEPS.map((s, i) => (
            <li key={s.title} className="step">
              <div className="step-top">
                <span className="step-no">{String(i + 1).padStart(2, "0")}</span>
                <span className="step-cast">
                  {s.agents.map((id) => <AgentAvatar key={id} id={id} size={26} status="done" />)}
                </span>
              </div>
              <h3>{s.title}</h3>
              <p>{s.text}</p>
            </li>
          ))}
        </ol>
      </section>

      <section className="l-section">
        <div className="l-head">
          <span className="l-num">02</span>
          <h2>The committee</h2>
          <p className="l-aside">Each one is a node in the graph, with its own prompt, tools and model.</p>
        </div>
        <ul className="roster">
          {AGENTS.map((a) => (
            <li key={a.id} className="roster-row" style={{ ["--c" as string]: a.color }}>
              <AgentAvatar id={a.id} size={30} status="done" />
              <strong>{a.name}</strong>
              <span>{a.role}</span>
              <em>{a.group}</em>
            </li>
          ))}
        </ul>
      </section>

      <section id="memo" className="l-section">
        <div className="l-head">
          <span className="l-num">03</span>
          <h2>What comes out</h2>
        </div>
        <div className="l-memo">
          <div className="l-memo-copy">
            <p>
              A memo you could forward: a recommendation on a five-point scale, the reasoning behind it, the debate
              rulings, and what to check before a term sheet. Every number in it has been through the fact-checker.
            </p>
            <p>
              After that you can keep asking questions. The analyst answers from the memo and its evidence, and remembers
              the conversation.
            </p>
            <Link href="/demo" className="text-link">See a full run <Icon name="arrow" size={15} /></Link>
          </div>
          <article className="paper" aria-label="Sample memo excerpt">
            <header>
              <span>Investment memo · Medlyne</span>
              <span>Invest with caution</span>
            </header>
            <h3>Strong team, real lock-in. Cash is the risk.</h3>
            <p>
              Medlyne sells scheduling, billing and clinical notes as one product, and clinics that adopt it expand:
              net revenue retention is <mark>128%</mark>.
            </p>
            <p>
              The deck sizes the market at <s>$52B</s> <mark className="m-fix">$38B</mark> for clinic software, growing about
              14% a year.
            </p>
            <aside className="paper-note" style={{ ["--c" as string]: "#fbbf24" }}>
              <b>Fact-Checker</b> The deck&apos;s figure includes hospital outpatient departments. Corrected from two
              independent sources.
            </aside>
            <p>
              The open question is money. CAC payback is <mark>16 months</mark> and runway is 14, so the next round has to
              land on time.
            </p>
          </article>
        </div>
      </section>

      <section className="l-section">
        <div className="l-head">
          <span className="l-num">04</span>
          <h2>Under the hood</h2>
        </div>
        <dl className="stack">
          {STACK.map(([k, v]) => (
            <div key={k}><dt>{k}</dt><dd>{v}</dd></div>
          ))}
        </dl>
      </section>

      <section className="l-end">
        <h2>Try it on a company you know well.</h2>
        <p>See whether the committee reaches the same conclusion you did.</p>
        <div className="l-cta">
          <Link href={cta} className="btn btn-primary lg">Start an analysis <Icon name="arrow" size={17} /></Link>
          <Link href="/demo" className="btn lg">Watch a recorded run</Link>
        </div>
      </section>

      <footer className="site-foot">
        <Wordmark size={18} />
        <span>Built by Prayag Srivastava</span>
        <a href="https://github.com/Prayag-Srivastava/pitchprobe" target="_blank" rel="noreferrer"><Icon name="github" size={15} /> Source</a>
      </footer>
    </div>
  );
}
