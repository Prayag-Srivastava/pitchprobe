"use client";
import { useEffect, useRef, useState } from "react";
import ReactMarkdown from "react-markdown";
import { api } from "@/lib/api";
import { getSocket } from "@/lib/socket";
import type { ChatMessage } from "@/lib/types";
import { AgentAvatar } from "./AgentAvatar";
import { Icon } from "./Icon";

const PROMPTS = ["What would change your recommendation?", "Summarize the team risks", "What should I ask the founders?"];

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

  useEffect(() => { logRef.current?.scrollTo({ top: logRef.current.scrollHeight, behavior: "smooth" }); }, [messages, streaming]);

  async function send(text: string) {
    text = text.trim();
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
    <section className="panel chat">
      <header className="panel-head">
        <h3><Icon name="send" size={15} /> Ask the analyst</h3>
        <span className="muted small">Answers come from this memo and its evidence, with memory of the conversation</span>
      </header>
      <div className="chat-log" ref={logRef}>
        {messages.length === 0 && streaming === null && (
          <div className="chat-empty">
            {PROMPTS.map((p) => <button key={p} className="chip chip-btn" onClick={() => send(p)}>{p}</button>)}
          </div>
        )}
        {messages.map((m) => (
          <div key={m.id} className={`chat-msg ${m.role}`}>
            {m.role === "assistant" && <AgentAvatar id="writer" size={28} status="done" />}
            <div className="chat-bubble"><ReactMarkdown>{m.content}</ReactMarkdown></div>
          </div>
        ))}
        {streaming !== null && (
          <div className="chat-msg assistant">
            <AgentAvatar id="writer" size={28} status="running" />
            <div className="chat-bubble">{streaming || <span className="typing"><i /><i /><i /></span>}{streaming && <span className="caret" />}</div>
          </div>
        )}
      </div>
      {error && <p className="error">{error}</p>}
      <form className="chat-input" onSubmit={(e) => { e.preventDefault(); send(draft); }}>
        <input placeholder="Ask a follow-up question…" value={draft} onChange={(e) => setDraft(e.target.value)} />
        <button className="btn btn-primary" disabled={streaming !== null || !draft.trim()}><Icon name="send" size={15} /> Send</button>
      </form>
    </section>
  );
}
