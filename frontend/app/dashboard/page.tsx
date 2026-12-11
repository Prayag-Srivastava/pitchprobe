"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useRef, useState } from "react";
import { AgentAvatar } from "@/components/AgentAvatar";
import { Icon } from "@/components/Icon";
import { RecommendationBadge, StatusBadge } from "@/components/StatusBadge";
import type { AgentId } from "@/lib/agents";
import { api } from "@/lib/api";
import type { Analysis, AnalysisListItem, DocumentItem } from "@/lib/types";
import { useRequireAuth } from "@/lib/useRequireAuth";

const LIVE = new Set(["queued", "running", "resuming", "awaiting_approval"]);
const LAUNCH_CREW: AgentId[] = ["supervisor", "market", "risk", "team", "fact_check", "critic", "debate", "writer", "editor"];

function timeAgo(iso: string) {
  const s = Math.max(1, Math.round((Date.now() - new Date(iso).getTime()) / 1000));
  if (s < 60) return `${s}s ago`;
  if (s < 3600) return `${Math.round(s / 60)}m ago`;
  if (s < 86400) return `${Math.round(s / 3600)}h ago`;
  return new Date(iso).toLocaleDateString();
}

export default function Dashboard() {
  const ready = useRequireAuth();
  const router = useRouter();
  const [analyses, setAnalyses] = useState<AnalysisListItem[] | null>(null);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [name, setName] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [drag, setDrag] = useState(false);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const fileInput = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!ready) return;
    const load = () => api<{ analyses: AnalysisListItem[] }>("/api/analyses").then((r) => setAnalyses(r.analyses)).catch((e) => setError(e.message));
    load();
    api<{ documents: DocumentItem[] }>("/api/documents").then((r) => setDocuments(r.documents)).catch(() => {});
    const t = setInterval(load, 5000);
    return () => clearInterval(t);
  }, [ready]);

  async function start(e: React.FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      if (file) {
        // Agents find decks by name, so tag the deck with the startup name.
        setStatus("Indexing pitch deck…");
        const form = new FormData();
        form.append("file", file);
        form.append("documentName", `${name.trim()} Pitch Deck`);
        await api("/api/documents", { method: "POST", body: form });
      }
      setStatus("Assembling the agents…");
      const { analysis } = await api<{ analysis: Analysis }>("/api/analyses", {
        method: "POST",
        body: JSON.stringify({ startupName: name }),
      });
      router.push(`/analyses/${analysis.id}`);
    } catch (err) {
      setError((err as Error).message);
      setStatus(null);
      setBusy(false);
    }
  }

  function pick(f: File | undefined | null) {
    if (!f) return;
    if (f.type !== "application/pdf") return setError("Pitch decks must be PDFs.");
    setError(null);
    setFile(f);
  }

  if (!ready) return null;
  const list = analyses ?? [];
  const counts = {
    total: list.length,
    live: list.filter((a) => LIVE.has(a.status)).length,
    done: list.filter((a) => a.status === "completed" || a.status === "degraded").length,
    invest: list.filter((a) => a.recommendation === "strong_invest" || a.recommendation === "invest_with_caution").length,
  };

  return (
    <div className="page dash">
      <header className="dash-head">
        <div>
          <p className="kicker">Workspace</p>
          <h1>Analyses</h1>
        </div>
        <dl className="dash-stats">
          <div><dt>Runs</dt><dd>{counts.total}</dd></div>
          <div><dt>In progress</dt><dd className={counts.live ? "live" : ""}>{counts.live}</dd></div>
          <div><dt>Memos</dt><dd>{counts.done}</dd></div>
          <div><dt>Invest signals</dt><dd>{counts.invest}</dd></div>
        </dl>
      </header>

      <section
        className={`composer ${drag ? "drag" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
        onDragLeave={() => setDrag(false)}
        onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files?.[0]); }}
      >
        <form onSubmit={start}>
          <label htmlFor="startup" className="composer-label">New analysis</label>
          <div className="composer-row">
            <input id="startup" placeholder="Which startup? e.g. Airbnb" required maxLength={100} value={name} onChange={(e) => setName(e.target.value)} autoFocus autoComplete="off" />
            <input ref={fileInput} type="file" accept="application/pdf" hidden onChange={(e) => pick(e.target.files?.[0])} />
            <button type="button" className="btn lg" onClick={() => fileInput.current?.click()} disabled={busy}>
              <Icon name={file ? "doc" : "upload"} size={16} /> {file ? "Change deck" : "Attach deck"}
            </button>
            <button className="btn btn-primary lg" disabled={busy || !name.trim()} type="submit">
              {busy ? <><span className="spinner" /> {status}</> : <>Run the committee <Icon name="arrow" size={17} /></>}
            </button>
          </div>
          {file && (
            <p className="composer-file">
              <Icon name="doc" size={15} /> <strong>{file.name}</strong>
              <span className="muted">{(file.size / 1e6).toFixed(1)} MB · indexed for search before the run starts</span>
              <button type="button" className="icon-btn" aria-label="Remove deck" onClick={() => setFile(null)}><Icon name="x" size={14} /></button>
            </p>
          )}
          {error && <p className="error">{error}</p>}
          <div className="composer-foot">
            <span className="crew">
              {LAUNCH_CREW.map((id, i) => (
                <span key={id} style={{ animationDelay: `${i * 70}ms` }} className={busy ? "crew-go" : ""}>
                  <AgentAvatar id={id} size={22} status={busy ? "running" : "idle"} />
                </span>
              ))}
            </span>
            <span className="muted small">
              {busy ? "The agents are starting up…" : "Nine agents, usually 3 to 10 minutes. The run pauses for your approval before the memo is written. A PDF deck is optional; drop it anywhere here."}
            </span>
          </div>
        </form>
      </section>

      <div className="dash-grid">
        <section>
          <div className="sec-head">
            <h2>Recent</h2>
            {list.length > 0 && <span className="muted small">{list.length} total</span>}
          </div>
          {analyses === null ? (
            <div className="skeleton-list">{[0, 1, 2].map((i) => <div key={i} className="skeleton" />)}</div>
          ) : list.length === 0 ? (
            <div className="empty">
              <p><strong>Nothing here yet.</strong></p>
              <p className="muted">Name a startup above to start your first run, or <Link href="/demo">watch a recorded one</Link> first.</p>
            </div>
          ) : (
            <div className="runs">
              <div className="runs-head" aria-hidden>
                <span>Company</span><span>Verdict</span><span>Status</span><span>Started</span>
              </div>
              <ul>
                {list.map((a) => (
                  <li key={a.id}>
                    <Link href={`/analyses/${a.id}`} className={`run run-${a.status}`}>
                      <span className="run-name">
                        <strong>{a.startup_name}</strong>
                        {a.reason && (a.status === "failed" || a.status === "degraded") && <span className="run-reason">{a.reason}</span>}
                      </span>
                      <span className="run-rec">{a.status !== "failed" && a.recommendation ? <RecommendationBadge value={a.recommendation} /> : <span className="faint">-</span>}</span>
                      <span className="run-status"><StatusBadge status={a.status} /></span>
                      <span className="run-time">{timeAgo(a.created_at)}</span>
                      <Icon name="arrow" size={15} className="run-go" />
                    </Link>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </section>

        <aside>
          <div className="sec-head">
            <h2>Deck library</h2>
            {documents.length > 0 && <span className="muted small">{documents.length}</span>}
          </div>
          {documents.length === 0 ? (
            <p className="muted small side-note">No decks yet. Without one, the agents rely on web research only.</p>
          ) : (
            <ul className="docs">
              {documents.map((d) => (
                <li key={d.id}>
                  <Icon name="doc" size={15} />
                  <span className="truncate">{d.document_name}</span>
                  <span className="muted small">{d.pages ?? "?"} pp · {d.chunks ?? "?"} chunks</span>
                </li>
              ))}
            </ul>
          )}
          <p className="faint small side-note">Decks are split into chunks and embedded, so every agent can search them during a run.</p>
        </aside>
      </div>
    </div>
  );
}
