"use client";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { RecommendationBadge, StatusBadge } from "@/components/StatusBadge";
import { api } from "@/lib/api";
import type { Analysis, AnalysisListItem, DocumentItem } from "@/lib/types";
import { useRequireAuth } from "@/lib/useRequireAuth";

export default function Dashboard() {
  const ready = useRequireAuth();
  const router = useRouter();
  const [analyses, setAnalyses] = useState<AnalysisListItem[]>([]);
  const [documents, setDocuments] = useState<DocumentItem[]>([]);
  const [name, setName] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    if (!ready) return;
    api<{ analyses: AnalysisListItem[] }>("/api/analyses").then((r) => setAnalyses(r.analyses)).catch((e) => setError(e.message));
    api<{ documents: DocumentItem[] }>("/api/documents").then((r) => setDocuments(r.documents)).catch(() => {});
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
      setStatus("Starting agents…");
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

  if (!ready) return null;
  return (
    <div className="grid grid-main">
      <div>
        <form className="card stack" onSubmit={start}>
          <h2>New analysis</h2>
          <div>
            <label htmlFor="startup">Startup name</label>
            <input id="startup" placeholder="e.g. Airbnb" required maxLength={100} value={name} onChange={(e) => setName(e.target.value)} />
          </div>
          <div>
            <label htmlFor="deck">Pitch deck PDF (optional)</label>
            <input id="deck" type="file" accept="application/pdf" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
          </div>
          {error && <p className="error">{error}</p>}
          <button className="btn-primary" disabled={busy || !name.trim()} type="submit">
            {status ?? "Run analysis"}
          </button>
        </form>
        <div className="card">
          <h3>Indexed decks</h3>
          {documents.length === 0 ? (
            <p className="muted small">No decks yet. Agents will rely on web research.</p>
          ) : (
            <ul className="list small">
              {documents.map((d) => (
                <li key={d.id}>{d.document_name} <span className="muted">· {d.pages ?? "?"} pages</span></li>
              ))}
            </ul>
          )}
        </div>
      </div>
      <div className="card">
        <h2>Your analyses</h2>
        {analyses.length === 0 ? (
          <p className="muted">Nothing yet. Start one on the left.</p>
        ) : (
          <ul className="list">
            {analyses.map((a) => (
              <li key={a.id} className="row">
                <Link href={`/analyses/${a.id}`}><strong>{a.startup_name}</strong></Link>
                <span className="muted small">{new Date(a.created_at).toLocaleString()}</span>
                <span className="spacer" />
                {a.status !== "failed" && <RecommendationBadge value={a.recommendation} />}
                <StatusBadge status={a.status} />
                {a.reason && (a.status === "failed" || a.status === "degraded") && (
                  <span className="row-reason">{a.reason}</span>
                )}
              </li>
            ))}
          </ul>
        )}
      </div>
    </div>
  );
}
