"use client";
import { useEffect, useRef, useState } from "react";
import { api } from "@/lib/api";
import { getSocket } from "@/lib/socket";
import type { ChatMessage } from "@/lib/types";

export function ChatPanel({ analysisId }: { analysisId: string }) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [draft, setDraft] = useState("");
  const [streaming, setStreaming] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const logRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    api<{ messages: ChatMessage[] }>(`/api/analyses/${analysisId}/chat`).then((r) => setMessages(r.messages)).catch(() => {});
    const socket = getSocket();
    const onToken = (e: { analysisId: string; text: string }) => {
      if (e.analysisId === analysisId) setStreaming((s) => (s ?? "") + e.text);
    };
    socket.on("chat:token", onToken);
    return () => { socket.off("chat:token", onToken); };
  }, [analysisId]);

  useEffect(() => { logRef.current?.scrollTo({ top: logRef.current.scrollHeight }); }, [messages, streaming]);

  async function send(e: React.FormEvent) {
    e.preventDefault();
    const text = draft.trim();
    if (!text) return;
    setDraft("");
    setError(null);
    setMessages((m) => [...m, { id: `local-${Date.now()}`, role: "user", content: text }]);
    setStreaming("");
    try {
      const { message } = await api<{ message: ChatMessage }>(`/api/analyses/${analysisId}/chat`, {
        method: "POST",
        body: JSON.stringify({ message: text }),
      });
      setMessages((m) => [...m, message]);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setStreaming(null);
    }
  }

  return (
    <div className="card stack">
      <h2>Ask about this report</h2>
      <div className="chat-log" ref={logRef}>
        {messages.length === 0 && streaming === null && (
          <p className="muted small">Try “What would change your recommendation?” or “Summarize the team risks.”</p>
        )}
        {messages.map((m) => <div key={m.id} className={`bubble ${m.role}`}>{m.content}</div>)}
        {streaming !== null && <div className="bubble assistant cursor">{streaming}</div>}
      </div>
      {error && <p className="error">{error}</p>}
      <form className="row" onSubmit={send}>
        <input style={{ flex: 1, width: "auto" }} placeholder="Ask a follow-up question…" value={draft} onChange={(e) => setDraft(e.target.value)} />
        <button className="btn-primary" disabled={streaming !== null || !draft.trim()}>Send</button>
      </form>
    </div>
  );
}
