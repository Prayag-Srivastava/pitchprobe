"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Icon, Wordmark } from "@/components/Icon";
import { AGENT_BY_ID, type AgentId } from "@/lib/agents";
import { api, setToken } from "@/lib/api";

const LOG: { id: AgentId; t: string; text: string }[] = [
  { id: "market", t: "00:41", text: "The deck says $52B. Independent data says $38B for clinics. Flagging it." },
  { id: "fact_check", t: "01:12", text: "Contradicted: the TAM includes hospital outpatient departments." },
  { id: "critic", t: "01:30", text: "Risk report has no numbers. Sending it back for another round." },
  { id: "debate", t: "02:05", text: "Bear wins on payback: runway is shorter than CAC recovery." },
  { id: "editor", t: "03:18", text: "Softened one claim, fixed one inconsistency. Memo is ready." },
];

export default function LoginPage() {
  const router = useRouter();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [active, setActive] = useState(0);

  useEffect(() => {
    if (new URLSearchParams(window.location.search).get("mode") === "register") setMode("register");
    const t = setInterval(() => setActive((n) => (n + 1) % LOG.length), 2600);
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

  const register = mode === "register";

  return (
    <div className="auth">
      <aside className="auth-side">
        <Link href="/" className="brand"><Wordmark /></Link>
        <div className="auth-copy">
          <h2>Every claim gets a second opinion before it reaches the memo.</h2>
          <ol className="auth-log" aria-label="Excerpt from a run">
            {LOG.map((l, i) => {
              const a = AGENT_BY_ID[l.id];
              return (
                <li key={l.id} className={i === active ? "on" : ""} style={{ ["--c" as string]: a.color }}>
                  <time>{l.t}</time>
                  <b>{a.name}</b>
                  <span>{l.text}</span>
                </li>
              );
            })}
          </ol>
        </div>
        <p className="auth-foot">Excerpt from a recorded run on a sample company.</p>
      </aside>

      <main className="auth-main">
        <Link href="/" className="brand auth-brand-sm"><Wordmark /></Link>
        <form className="auth-form" onSubmit={submit}>
          <h1>{register ? "Create an account" : "Sign in"}</h1>
          <p className="muted">{register ? "Your analyses and decks are kept private to your account." : "Pick up where your committee left off."}</p>
          <label htmlFor="email">Email</label>
          <input id="email" type="email" autoComplete="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="you@fund.com" />
          <label htmlFor="password">Password</label>
          <input id="password" type="password" autoComplete={register ? "new-password" : "current-password"} required minLength={8} value={password} onChange={(e) => setPassword(e.target.value)} placeholder="At least 8 characters" />
          {error && <p className="error">{error}</p>}
          <button className="btn btn-primary lg block" disabled={busy} type="submit">
            {busy ? <span className="spinner" /> : null}
            {register ? "Create account" : "Sign in"} <Icon name="arrow" size={17} />
          </button>
          <p className="auth-switch">
            {register ? "Already have an account?" : "New to PitchProbe?"}{" "}
            <button type="button" className="link-btn" onClick={() => { setMode(register ? "login" : "register"); setError(null); }}>
              {register ? "Sign in" : "Create an account"}
            </button>
          </p>
          <p className="auth-switch">
            Just looking? <Link href="/demo">Watch a recorded run</Link> without an account.
          </p>
        </form>
      </main>
    </div>
  );
}
