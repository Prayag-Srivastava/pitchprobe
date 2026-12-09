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
    <div className="page dashboard">
      <section className="composer">
        <div className="composer-glow" />
        <div className="composer-copy">
          <div className="eyebrow">New analysis</div>
          <h1>Which startup should the committee look at?</h1>
          <p className="muted">Nine agents will research, verify, debate and draft a memo. You approve before it&apos;s written.</p>
        </div>
        <form className="composer-form" onSubmit={start}>
          <div className="composer-input">
            <Icon name="search" size={20} />
            <input id="startup" placeholder="Startup name, e.g. Airbnb" required maxLength={100} value={name} onChange={(e) => setName(e.target.value)} autoFocus />
            <button className="btn btn-primary lg" disabled={busy || !name.trim()} type="submit">
              {busy ? <><span className="spinner" /> {status}</> : <>Launch agents <Icon name="arrow" size={18} /></>}
            </button>
          </div>
          <div
            className={`dropzone ${drag ? "drag" : ""} ${file ? "has-file" : ""}`}
            onClick={() => fileInput.current?.click()}
            onDragOver={(e) => { e.preventDefault(); setDrag(true); }}
            onDragLeave={() => setDrag(false)}
            onDrop={(e) => { e.preventDefault(); setDrag(false); pick(e.dataTransfer.files?.[0]); }}
          >
            <input ref={fileInput} type="file" accept="application/pdf" hidden onChange={(e) => pick(e.target.files?.[0])} />
            <Icon name={file ? "doc" : "upload"} size={18} />
            {file ? (
              <span><strong>{file.name}</strong> <span className="muted">· {(file.size / 1e6).toFixed(1)} MB, will be indexed for RAG</span></span>
            ) : (
              <span>Drop a pitch deck PDF here <span className="muted">(optional, agents search it with RAG)</span></span>
            )}
            {file && <button type="button" className="icon-btn" onClick={(e) => { e.stopPropagation(); setFile(null); }}><Icon name="x" size={14} /></button>}
          </div>
          {error && <p className="error">{error}</p>}
          <div className="crew">
            {LAUNCH_CREW.map((id, i) => (
              <span key={id} style={{ animationDelay: `${i * 70}ms` }} className={busy ? "crew-go" : ""}>
                <AgentAvatar id={id} size={30} status={busy ? "running" : "idle"} />
              </span>
            ))}
            <span className="muted small">{busy ? "Agents are spinning up…" : "Your committee, standing by"}</span>
          </div>
        </form>
      </section>

      <section className="kpis">
        <div className="kpi-card"><span>Analyses</span><b>{counts.total}</b></div>
        <div className="kpi-card"><span>In progress</span><b className={counts.live ? "pulse-text" : ""}>{counts.live}</b></div>
        <div className="kpi-card"><span>Memos written</span><b>{counts.done}</b></div>
        <div className="kpi-card"><span>Invest signals</span><b>{counts.invest}</b></div>
      </section>

      <div className="dash-grid">
        <section className="panel">
          <header className="panel-head"><h3>Your analyses</h3></header>
          {analyses === null ? (
            <div className="skeleton-list">{[0, 1, 2].map((i) => <div key={i} className="skeleton" />)}</div>
          ) : list.length === 0 ? (
            <div className="empty">
              <Icon name="sparkle" size={28} />
              <p>No analyses yet. Name a startup above and watch the agents go to work.</p>
            </div>
          ) : (
            <ul className="runs">
              {list.map((a) => (
                <li key={a.id}>
                  <Link href={`/analyses/${a.id}`} className={`run run-${a.status}`}>
                    <span className="run-mark">{a.startup_name.slice(0, 1).toUpperCase()}</span>
                    <span className="run-main">
                      <strong>{a.startup_name}</strong>
                      <span className="muted small">{timeAgo(a.created_at)}</span>
                      {a.reason && (a.status === "failed" || a.status === "degraded") && <span className="run-reason">{a.reason}</span>}
                    </span>
                    {a.status !== "failed" && <RecommendationBadge value={a.recommendation} />}
                    <StatusBadge status={a.status} />
                    <Icon name="arrow" size={16} className="run-go" />
                  </Link>
                </li>
              ))}
            </ul>
          )}
        </section>

        <section className="panel">
          <header className="panel-head"><h3><Icon name="doc" size={15} /> Deck library</h3></header>
          {documents.length === 0 ? (
            <p className="muted small pad">No decks yet. Without one, agents rely on web research.</p>
          ) : (
            <ul className="docs">
              {documents.map((d) => (
                <li key={d.id}>
                  <Icon name="doc" size={16} />
                  <span className="truncate">{d.document_name}</span>
                  <span className="muted small">{d.pages ?? "?"} pages · {d.chunks ?? "?"} chunks</span>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </div>
  );
}
