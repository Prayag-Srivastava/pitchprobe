"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { AgentAvatar } from "@/components/AgentAvatar";
import { Icon, Logo } from "@/components/Icon";
import type { AgentId } from "@/lib/agents";
import { api, setToken } from "@/lib/api";

const QUOTES: { id: AgentId; text: string }[] = [
  { id: "market", text: "The deck says $52B. Independent data says $38B for clinics. Flagging it." },
  { id: "fact_check", text: "Contradicted: the TAM includes hospital outpatient departments." },
  { id: "critic", text: "Risk report has no numbers. Sending it back for a revision round." },
  { id: "debate", text: "Bear wins on payback: runway is shorter than CAC recovery." },
  { id: "editor", text: "Softened one claim, fixed one inconsistency. Memo is ready." },
];

export default function LoginPage() {
  const router = useRouter();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [quote, setQuote] = useState(0);

  useEffect(() => {
    if (new URLSearchParams(window.location.search).get("mode") === "register") setMode("register");
    const t = setInterval(() => setQuote((q) => (q + 1) % QUOTES.length), 3200);
    return () => clearInterval(t);
  }, []);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const { token } = await api<{ token: string }>(`/api/auth/${mode}`, {
        method: "POST",
        body: JSON.stringify({ email, password }),
      });
      setToken(token);
      router.push("/dashboard");
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="auth">
      <aside className="auth-art">
        <Link href="/" className="brand"><Logo size={30} /> <span>Pitch<b>Probe</b></span></Link>
        <div className="auth-pitch">
          <h2>Due diligence by a committee of agents that check each other&apos;s work.</h2>
          <div className="quote-stack">
            {QUOTES.map((q, i) => (
              <div key={q.id} className={`quote ${i === quote ? "on" : i === (quote + QUOTES.length - 1) % QUOTES.length ? "prev" : ""}`}>
                <AgentAvatar id={q.id} size={36} status="running" />
                <p>{q.text}</p>
              </div>
            ))}
          </div>
        </div>
        <div className="orbit" aria-hidden>
          {(["market", "risk", "team", "fact_check", "critic", "debate", "writer", "editor"] as AgentId[]).map((id, i) => (
            <span key={id} className="orbit-item" style={{ ["--i" as string]: i }}>
              <AgentAvatar id={id} size={34} status="done" />
            </span>
          ))}
          <span className="orbit-core"><Logo size={56} /></span>
        </div>
      </aside>

      <main className="auth-main">
        <form className="auth-form" onSubmit={submit}>
          <h1>{mode === "login" ? "Welcome back" : "Create your account"}</h1>
          <p className="muted">{mode === "login" ? "Sign in to open your war room." : "Start your first multi-agent analysis in minutes."}</p>
          <div className="seg">
            <button type="button" className={mode === "login" ? "on" : ""} onClick={() => setMode("login")}>Sign in</button>
            <button type="button" className={mode === "register" ? "on" : ""} onClick={() => setMode("register")}>Register</button>
          </div>
          <label htmlFor="email">Email</label>
          <input id="email" type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@fund.com" />
          <label htmlFor="password">Password</label>
          <input id="password" type="password" autoComplete={mode === "login" ? "current-password" : "new-password"} required minLength={8} value={password} onChange={(e) => setPassword(e.target.value)} placeholder="8+ characters" />
          {error && <p className="error">{error}</p>}
          <button className="btn btn-primary lg block" disabled={busy} type="submit">
            {busy ? <span className="spinner" /> : null}
            {mode === "login" ? "Sign in" : "Create account"} <Icon name="arrow" size={17} />
          </button>
        </form>
      </main>
    </div>
  );
}
