/**
 * Folds the agent event stream (see ai-service/api/streaming.py) into the state the
 * war room renders: per-agent status, thoughts and tool calls, a chronological comms
 * feed of handoffs and verdicts, fact-check claims, critic scores and debates.
 *
 * `applyEvents` is incremental: live tokens arrive many times a second, so the page
 * batches them per animation frame and only the agents that changed are copied.
 */
import { AGENTS, AGENT_BY_ID, agentFor, type AgentId } from "./agents";
import type { AgentEvent } from "./types";

export type AgentStatus = "idle" | "running" | "done" | "failed" | "waiting";

export interface ToolCall {
  key: string;
  tool: string;
  label: string;
  detail: string;
  status: "running" | "done";
  result?: string;
}

export interface AgentState {
  id: AgentId;
  status: AgentStatus;
  runs: number;
  thoughts: string;
  tokens: number;
  tools: ToolCall[];
  startedAt?: number;
  endedAt?: number;
  error?: string;
  /** "rate_limit" errors show as a short "Limit reached" badge; the raw text goes under details. */
  errorKind?: "rate_limit" | "error";
  errorDetail?: string;
  /** Set when the agent's provider ran out of quota and the call went to the fallback model. */
  fallback?: { from: string; to: string; reason: string };
  note?: string;
  highlights: string[];
}

export type FeedKind = "dispatch" | "tool" | "handoff" | "verdict" | "status" | "error" | "human";

export interface FeedItem {
  id: number;
  t: number;
  from: AgentId | "system";
  to?: AgentId[];
  kind: FeedKind;
  text: string;
  /** Raw error text, folded away under "details" in the feed. */
  detail?: string;
  tone?: "good" | "bad" | "warn" | "info";
}

export interface Claim {
  agent?: string;
  claim: string;
  verdict: "supported" | "unsupported" | "contradicted" | "unverifiable" | string;
  evidence?: string;
  source?: string | null;
}

export interface Critique {
  quality: number;
  revise: string[];
  contested: string[];
  critiques: { agent: string; issues: string[]; severity?: string; revision_request?: string | null }[];
}

export interface Debate {
  topic: string;
  bull_argument?: string;
  bear_argument?: string;
  winner?: "bull" | "bear" | "draw" | string;
  verdict?: string;
  confidence?: string;
}

export interface WarRoom {
  agents: Record<AgentId, AgentState>;
  feed: FeedItem[];
  claims: Claim[] | null;
  reliability?: string;
  critique?: Critique;
  debateTopics: string[];
  debates: Debate[];
  debateLive: string;
  narrative: string;
  round: number;
  startedAt?: number;
  endedAt?: number;
  usage?: Usage | null;
  events: number;
}

export interface Usage {
  total_tokens?: number;
  total_cost_usd?: number;
  by_model?: Record<string, { input: number; output: number; calls: number }>;
  by_agent?: Record<string, { input: number; output: number; calls: number; models?: string[] }>;
  [k: string]: unknown;
}

const RATE_LIMIT = /rate[ _-]?limit|RateLimitError|\b429\b|too many requests|tokens per (minute|day)|\bTP[MD]\b|\bRP[MD]\b|quota/i;

/** Short, human summary of an agent error, plus whether it is a provider limit. */
export function describeAgentError(raw: string): { kind: "rate_limit" | "error"; short: string; detail: string } {
  const detail = raw.replace(/^\[|\]$/g, "").trim();
  if (RATE_LIMIT.test(detail)) {
    const model = detail.match(/for model [`'"]?([\w./:-]+)/i)?.[1];
    const window = /per day|\bTPD\b|\bRPD\b/i.test(detail) ? "daily" : /per minute|\bTPM\b|\bRPM\b/i.test(detail) ? "per-minute" : "";
    const what = [window && `${window} limit`, model].filter(Boolean).join(" on ");
    return { kind: "rate_limit", short: `Limit reached${what ? `: ${what}` : ""}`, detail };
  }
  const firstLine = detail.split("\n")[0];
  const short = firstLine.length > 140 ? `${firstLine.slice(0, 137)}…` : firstLine;
  return { kind: "error", short, detail };
}

/** An event plus the time it happened (ms). Stored events use created_at, live ones arrival time. */
export type TimedEvent = AgentEvent & { _t?: number };

export function emptyWarRoom(): WarRoom {
  const agents = {} as Record<AgentId, AgentState>;
  for (const a of AGENTS) agents[a.id] = { id: a.id, status: "idle", runs: 0, thoughts: "", tokens: 0, tools: [], highlights: [] };
  return { agents, feed: [], claims: null, debateTopics: [], debates: [], debateLive: "", narrative: "", round: 0, events: 0 };
}

const TOOL_LABELS: Record<string, string> = {
  search_web: "Web search",
  search_pitch_deck: "Pitch deck",
  list_available_pitch_decks: "Deck library",
  calculator: "Calculator",
  run_python: "Code executor",
  check_citations: "Citation check",
};

const name = (id: AgentId) => AGENT_BY_ID[id].name;
const listNames = (ids: AgentId[]) => ids.map(name).join(", ");
const s = (v: unknown) => (v == null ? "" : String(v));
const asList = (v: unknown): string[] => (Array.isArray(v) ? v.map(String) : []);

/**
 * Why an agent's step failed, from its node update. A node that finished is only
 * "done" if its agent actually produced its output: review agents degrade softly
 * (review_errors), the Writer leaves "[Synthesis failed ...]" and no report.
 */
function failureOf(id: AgentId, update: unknown, st: WarRoom): string | undefined {
  if (!update || typeof update !== "object") return undefined;
  const u = update as {
    specialist_reports?: { report?: unknown }[]; review_errors?: unknown[];
    final_report?: unknown; final_summary?: unknown; final_memo?: unknown;
  };
  const bad = (Array.isArray(u.specialist_reports) ? u.specialist_reports : []).find((r) => typeof r?.report === "string");
  if (bad) return String(bad.report).replace(/^\[|\]$/g, "");
  // A debate that settled some topics did its job; the topics it lost are noted on the card.
  const partialDebate = id === "debate" && Array.isArray((u as { debates?: unknown[] }).debates) && (u as { debates: unknown[] }).debates.length > 0;
  if (Array.isArray(u.review_errors) && u.review_errors.length > 0 && !partialDebate) return String(u.review_errors[0]);
  if (id === "writer" && "final_report" in u && u.final_report == null) {
    return s(u.final_summary).replace(/^\[|\]$/g, "") || "The Writer produced no memo.";
  }
  if (id === "editor") {
    const memo = s(u.final_memo);
    if (memo.startsWith("[Synthesis failed") || memo === "No report was produced.") return "Nothing to edit: the Writer did not produce a memo.";
    if (st.agents.writer.status === "failed" && !u.final_memo) return "Nothing to edit: the Writer did not produce a memo.";
  }
  return undefined;
}

function setError(a: AgentState, raw: string) {
  const d = describeAgentError(raw);
  a.error = d.short;
  a.errorKind = d.kind;
  a.errorDetail = d.detail;
}

function reportHighlights(id: AgentId, r: Record<string, unknown>): string[] {
  const out: string[] = [];
  if (id === "market") {
    if (r.market_size_usd) out.push(`Market ${s(r.market_size_usd)}`);
    if (r.industry) out.push(s(r.industry));
    out.push(`${asList(r.main_competitors).length} competitors mapped`);
  } else if (id === "risk") {
    if (r.overall_severity) out.push(`Severity: ${s(r.overall_severity)}`);
    const n = ["regulatory_risks", "financial_risks", "operational_risks", "market_risks"].reduce((k, f) => k + asList(r[f]).length, 0);
    out.push(`${n} risks found`);
  } else if (id === "team") {
    if (r.overall_team_score) out.push(`Team: ${s(r.overall_team_score)}`);
    out.push(`${Array.isArray(r.founders) ? r.founders.length : 0} founders profiled`);
  }
  if (r.confidence) out.push(`${s(r.confidence)} confidence`);
  return out;
}

/** Split "Bull: ... Bear: ... Judge: ..." style debate text into turns (best effort, live only). */
export function debateTurns(text: string): { side: "bull" | "bear" | "judge" | "note"; text: string }[] {
  const parts = text.split(/(?=\b(?:Bull|Bear|Judge)\s*:)/);
  return parts
    .map((p) => {
      const m = p.match(/^(Bull|Bear|Judge)\s*:\s*/);
      return m
        ? { side: m[1].toLowerCase() as "bull" | "bear" | "judge", text: p.slice(m[0].length).trim() }
        : { side: "note" as const, text: p.trim() };
    })
    .filter((t) => t.text);
}

export function applyEvents(prev: WarRoom, events: TimedEvent[]): WarRoom {
  if (events.length === 0) return prev;
  const st: WarRoom = { ...prev, agents: { ...prev.agents }, feed: prev.feed.slice() };
  const touched = new Set<AgentId>();
  const agent = (id: AgentId) => {
    if (!touched.has(id)) {
      st.agents[id] = { ...st.agents[id], tools: st.agents[id].tools.slice(), highlights: st.agents[id].highlights.slice() };
      touched.add(id);
    }
    return st.agents[id];
  };
  let nextId = prev.feed.length ? prev.feed[prev.feed.length - 1].id + 1 : 1;
  const feed = (item: Omit<FeedItem, "id" | "t">, t: number) => {
    st.feed.push({ id: nextId++, t, ...item });
    if (st.feed.length > 400) st.feed.splice(0, st.feed.length - 400);
  };

  for (const e of events) {
    const t = e._t ?? Date.now();
    st.events += 1;
    const id = agentFor(e.node ?? null);
    try {
      switch (e.type) {
        case "run_started":
          st.startedAt ??= t;
          feed({ from: "system", kind: "status", text: "Run started. Agents are coming online.", tone: "info" }, t);
          break;

        case "node_started": {
          if (!id) break;
          st.startedAt ??= t;
          const a = agent(id);
          if (id === "approval" && a.status === "waiting") break; // resume re-enters the gate
          a.runs += 1;
          a.status = "running";
          a.startedAt = t;
          a.endedAt = undefined;
          a.error = undefined;
          a.errorKind = undefined;
          a.errorDetail = undefined;
          a.note = undefined;
          if (a.runs > 1 && a.thoughts) a.thoughts += `\n\n── revision round ${a.runs - 1} ──\n`;
          if (id === "fact_check" && a.runs > 1) st.round = a.runs - 1;
          if (id === "fact_check") {
            const from = (["market", "risk", "team"] as AgentId[]).filter((x) => st.agents[x].status === "done");
            if (from.length) feed({ from: from[0], to: ["fact_check"], kind: "handoff", text: `${listNames(from)} handed ${from.length} report${from.length > 1 ? "s" : ""} to the Fact-Checker.` }, t);
          }
          if (id === "writer") feed({ from: "approval", to: ["writer"], kind: "handoff", text: "Approved findings handed to the Writer." }, t);
          if (id === "editor") feed({ from: "writer", to: ["editor"], kind: "handoff", text: "Draft memo handed to the Editor." }, t);
          break;
        }

        case "node_completed": {
          if (!id) break;
          const a = agent(id);
          const u = (e.update ?? {}) as Record<string, unknown>;
          const err = failureOf(id, u, st);
          a.status = err ? "failed" : "done";
          a.endedAt = t;
          if (err) {
            setError(a, err);
            feed({ from: id, kind: "error", text: a.error ?? err.slice(0, 160), detail: a.errorDetail, tone: "bad" }, t);
          }
          if (id === "validate") {
            if (u.is_valid === false) feed({ from: "validate", kind: "verdict", text: s(u.validation_message) || "Request rejected.", tone: "bad" }, t);
            else feed({ from: "validate", kind: "verdict", text: "Request looks valid. Passing it to the Supervisor.", tone: "good" }, t);
          }
          if (id === "supervisor") {
            const picks = asList(u.specialists_to_run).map((x) => agentFor(x)).filter(Boolean) as AgentId[];
            const to = picks.length ? picks : (["market", "risk", "team"] as AgentId[]);
            feed({ from: "supervisor", to, kind: "dispatch", text: `Dispatching ${listNames(to)} in parallel.${u.supervisor_reasoning ? ` ${s(u.supervisor_reasoning)}` : ""}` }, t);
          }
          if (["market", "risk", "team"].includes(id) && !err) {
            const rep = Array.isArray(u.specialist_reports) ? (u.specialist_reports[0] as { report?: unknown } | undefined)?.report : undefined;
            if (rep && typeof rep === "object") a.highlights = reportHighlights(id, rep as Record<string, unknown>);
            feed({ from: id, kind: "verdict", text: `Report filed${a.runs > 1 ? " (revised)" : ""}. ${a.highlights.join(" · ")}`, tone: "good" }, t);
          }
          if (id === "fact_check" && u.fact_check && typeof u.fact_check === "object") {
            const fc = u.fact_check as { claims?: Claim[]; overall_reliability?: string };
            st.claims = fc.claims ?? [];
            st.reliability = fc.overall_reliability;
            const counts = countVerdicts(st.claims);
            a.highlights = [`${st.claims.length} claims`, `${counts.supported ?? 0} supported`, `${(counts.contradicted ?? 0) + (counts.unsupported ?? 0)} flagged`];
            for (const c of st.claims.filter((c) => c.verdict === "contradicted" || c.verdict === "unsupported")) {
              const target = agentFor(c.agent ?? null);
              feed({ from: "fact_check", to: target ? [target] : undefined, kind: "verdict", text: `${c.verdict === "contradicted" ? "Contradicted" : "Unsupported"}: “${c.claim}”`, tone: "bad" }, t);
            }
          }
          if (id === "critic" && u.critique && typeof u.critique === "object") {
            const c = u.critique as { overall_quality?: number; contested_points?: string[]; agent_critiques?: Critique["critiques"] };
            const fb = (u.revision_feedback ?? {}) as Record<string, string>;
            st.critique = {
              quality: Number(c.overall_quality ?? 0),
              revise: Object.keys(fb),
              contested: c.contested_points ?? [],
              critiques: c.agent_critiques ?? [],
            };
            a.highlights = [`Quality ${st.critique.quality}/10`, fb && Object.keys(fb).length ? `${Object.keys(fb).length} sent back` : "No rework", `${st.critique.contested.length} contested`];
            for (const [who, req] of Object.entries(fb)) {
              const target = agentFor(who);
              if (target) feed({ from: "critic", to: [target], kind: "handoff", text: `Sent back for revision: ${req || "major issues found."}`, tone: "warn" }, t);
            }
            if (st.critique.contested.length && !Object.keys(fb).length)
              feed({ from: "critic", to: ["debate"], kind: "handoff", text: `${st.critique.contested.length} contested point${st.critique.contested.length > 1 ? "s" : ""} sent to the Debate Chamber.` }, t);
          }
          if (id === "debate" && Array.isArray(u.debates)) {
            st.debates = u.debates as Debate[];
            a.highlights = st.debates.map((d) => (s(d.verdict).startsWith("No ruling") ? "No ruling" : `${s(d.winner).toUpperCase()} won`));
            const lost = Array.isArray(u.review_errors) ? u.review_errors.length : 0;
            if (lost) a.note = `${lost} topic${lost > 1 ? "s" : ""} could not be debated`;
          }
          if (id === "approval") {
            const act = s(u.review_action);
            const instr = s(u.synthesis_custom_instructions);
            if (act === "reject") feed({ from: "approval", kind: "human", text: "You rejected the analysis.", tone: "bad" }, t);
            else if (act) feed({ from: "approval", kind: "human", text: act === "instructions" && instr ? `You approved with instructions: “${instr}”` : act === "edit" ? "You edited the findings and approved." : "You approved the findings.", tone: "good" }, t);
          }
          if (id === "writer" && !err) {
            const fr = u.final_report as { investment_recommendation?: string } | undefined;
            if (fr?.investment_recommendation) a.highlights = [fr.investment_recommendation.replace(/_/g, " ")];
          }
          if (id === "editor" && typeof u.final_memo === "string" && !err) {
            const head = u.final_memo.split("\n")[0].replace(/^#\s*/, "");
            a.highlights = [head.slice(0, 80)];
          }
          break;
        }

        case "token_batch": {
          // Tokens are stored in batches (backend/src/events.js) so a reload or a replay
          // can show the agents' thoughts and the memo draft, not just the outcomes.
          if (e.narrative) {
            st.narrative += e.text ?? "";
            agent("writer").tokens += Number(e.count ?? 1);
            break;
          }
          if (!id || !e.text) break;
          const a = agent(id);
          a.thoughts += e.text;
          if (a.thoughts.length > 12000) a.thoughts = a.thoughts.slice(-8000);
          a.tokens += Number(e.count ?? 1);
          if (id === "debate") st.debateLive += e.text;
          break;
        }

        case "agent_token": {
          if (!id || !e.text) break;
          const a = agent(id);
          a.thoughts += e.text;
          if (a.thoughts.length > 12000) a.thoughts = a.thoughts.slice(-8000);
          a.tokens += 1;
          if (id === "debate") st.debateLive += e.text;
          break;
        }

        case "narrative_token": {
          st.narrative += e.text ?? "";
          const w = agent("writer");
          w.tokens += 1;
          if (w.status === "idle") w.status = "running";
          break;
        }

        case "tool_event": {
          const aid = agentFor(s(e.agent) || (e.node ?? null));
          if (!aid) break;
          const a = agent(aid);
          const ev = s(e.event);
          if (ev === "model_fallback") {
            const from = s(e.from_model);
            const to = s(e.to_model);
            const reason = s(e.reason) || "provider refused the request";
            a.fallback = { from, to, reason };
            feed({ from: aid, kind: "status", text: `${reason} on ${from}: switched to ${to}.`, detail: s(e.detail) || undefined, tone: "warn" }, t);
            break;
          }
          if (ev === "review_skipped") {
            const reason = s(e.reason) || "not needed";
            a.note = reason.startsWith("economy mode") ? "Round skipped: economy mode" : "Round skipped";
            feed({ from: aid, kind: "status", text: `Skipped this round (${reason}).`, tone: "info" }, t);
            break;
          }
          if (ev === "review_started" || ev === "review_complete" || ev === "debate_started" || ev === "debate_verdict" || ev === "editor_complete") {
            handleReviewEvent(st, a, e, t, feed);
            break;
          }
          const tool = s(e.tool) || ev.replace(/_(started|complete)$/, "");
          const detail = s(e.query ?? e.deck ?? e.deck_name ?? e.url ?? e.expression ?? "");
          const key = `${tool}|${detail}`;
          if (ev.endsWith("_started")) {
            a.tools.push({ key, tool, label: TOOL_LABELS[tool] ?? tool.replace(/_/g, " "), detail, status: "running" });
            if (a.tools.length > 40) a.tools.splice(0, a.tools.length - 40);
            feed({ from: aid, kind: "tool", text: `${TOOL_LABELS[tool] ?? tool}${detail ? `: ${detail}` : ""}` }, t);
          } else if (ev.endsWith("_complete")) {
            const call = [...a.tools].reverse().find((c) => c.key === key && c.status === "running") ?? [...a.tools].reverse().find((c) => c.tool === tool && c.status === "running");
            const result =
              e.results_count != null ? `${s(e.results_count)} results`
              : e.chunks_found != null ? `${s(e.chunks_found)} passages`
              : Array.isArray(e.decks_found) ? `${e.decks_found.length} decks`
              : "done";
            if (call) Object.assign(call, { status: "done", result });
            else a.tools.push({ key, tool, label: TOOL_LABELS[tool] ?? tool, detail, status: "done", result });
          }
          break;
        }

        case "interrupt":
          agent("approval").status = "waiting";
          agent("approval").startedAt ??= t;
          feed({ from: "approval", kind: "status", text: "The pipeline paused. The agents are waiting for your approval.", tone: "warn" }, t);
          break;

        case "completed": {
          st.endedAt = t;
          st.usage = (e.usage as WarRoom["usage"]) ?? null;
          const health = e.health as { outcome?: string; reason?: string } | undefined;
          for (const a of Object.values(st.agents)) {
            if (a.status === "running") Object.assign(agent(a.id), { status: health?.outcome === "failed" ? "failed" : "done", endedAt: t });
            // a tool whose "complete" event never arrived is not still running once the run is over
            if (a.tools.some((c) => c.status === "running")) agent(a.id).tools = a.tools.map((c) => (c.status === "running" ? { ...c, status: "done" as const } : c));
          }
          if (e.status === "invalid") feed({ from: "system", kind: "status", text: "Stopped: the request was not valid.", tone: "bad" }, t);
          else if (health?.outcome === "rejected") feed({ from: "system", kind: "status", text: "Run ended at the approval gate.", tone: "warn" }, t);
          else if (health?.outcome === "degraded") feed({ from: "system", kind: "status", text: `Memo published with gaps. ${s(health.reason)}`, tone: "warn" }, t);
          else if (health?.outcome === "failed") feed({ from: "system", kind: "status", text: `Run failed. ${s(health.reason)}`, tone: "bad" }, t);
          else feed({ from: "system", kind: "status", text: "Investment memo published.", tone: "good" }, t);
          break;
        }

        case "error":
          st.endedAt = t;
          for (const a of Object.values(st.agents)) if (a.status === "running") Object.assign(agent(a.id), { status: "failed", endedAt: t });
          {
            const d = describeAgentError(s(e.message));
            feed({ from: "system", kind: "error", text: d.kind === "rate_limit" ? `Run stopped. ${d.short}.` : d.short, detail: d.detail, tone: "bad" }, t);
          }
          break;
      }
    } catch (err) {
      // one malformed event must not take down the whole war room
      console.warn("skipped event", e.type, err);
    }
  }
  return st;
}

function handleReviewEvent(st: WarRoom, a: AgentState, e: TimedEvent, t: number, feed: (i: Omit<FeedItem, "id" | "t">, t: number) => void) {
  const ev = s(e.event);
  if (ev === "review_started" && a.id === "fact_check") {
    feed({ from: "fact_check", kind: "status", text: Number(e.round) > 0 ? `Re-checking claims after revision round ${s(e.round)}.` : "Extracting claims to verify." }, t);
  } else if (ev === "review_complete" && a.id === "fact_check") {
    const counts = (e.counts ?? {}) as Record<string, number>;
    const parts = Object.entries(counts).map(([k, v]) => `${v} ${k}`).join(", ");
    feed({ from: "fact_check", kind: "verdict", text: `Reliability ${s(e.reliability) || "?"}. ${parts}`, tone: e.reliability === "high" ? "good" : e.reliability === "low" ? "bad" : "warn" }, t);
  } else if (ev === "review_complete" && a.id === "critic") {
    const q = Number(e.quality ?? 0);
    feed({ from: "critic", kind: "verdict", text: `Scored the research ${q}/10.`, tone: q >= 8 ? "good" : q >= 5 ? "warn" : "bad" }, t);
  } else if (ev === "debate_started") {
    st.debateTopics = asList(e.topics);
    st.debateLive = "";
    feed({ from: "debate", kind: "status", text: `Opening ${st.debateTopics.length} debate${st.debateTopics.length === 1 ? "" : "s"}: bull vs bear.` }, t);
  } else if (ev === "debate_verdict") {
    const topic = s(e.topic);
    if (!st.debates.find((d) => d.topic === topic)) {
      // Borrow the arguments from the live transcript until the node's full result arrives.
      const turns = debateTurns(st.debateLive);
      const last = (side: string) => [...turns].reverse().find((x) => x.side === side)?.text;
      st.debates = [...st.debates, { topic, winner: s(e.winner), verdict: s(e.verdict), bull_argument: last("bull"), bear_argument: last("bear") }];
    }
    if (s(e.verdict).startsWith("No ruling")) feed({ from: "debate", kind: "verdict", text: `No ruling on “${topic}”: the judge's answer was malformed, both arguments stand.`, tone: "warn" }, t);
    else feed({ from: "debate", kind: "verdict", text: `Judge rules for the ${s(e.winner).toUpperCase()} on “${topic}”`, tone: e.winner === "bull" ? "good" : e.winner === "bear" ? "bad" : "info" }, t);
  } else if (ev === "editor_complete") {
    feed({ from: "editor", kind: "verdict", text: `Softened ${s(e.softened)} claim(s), made ${s(e.fixes)} consistency fix(es).`, tone: "good" }, t);
  }
}

export function countVerdicts(claims: Claim[] | null): Record<string, number> {
  const out: Record<string, number> = {};
  for (const c of claims ?? []) out[c.verdict] = (out[c.verdict] ?? 0) + 1;
  return out;
}

export type PhaseState = "done" | "now" | "todo" | "skip" | "failed";

/**
 * State of each phase pill. A phase is "done" only if every agent in it that ran
 * succeeded; one failed agent makes it "failed", and a phase nobody ran is "skip".
 */
export function phaseStates(st: WarRoom, phases: { agents: AgentId[] }[], ended: boolean): PhaseState[] {
  const cur = currentPhase(st);
  return phases.map((p, i) => {
    const ran = p.agents.filter((x) => st.agents[x].status !== "idle");
    const failed = ran.some((x) => st.agents[x].status === "failed");
    if (ended) return failed ? "failed" : ran.length ? "done" : "skip";
    if (i < cur) return failed ? "failed" : ran.length ? "done" : "skip";
    return i === cur ? (failed ? "failed" : "now") : "todo";
  });
}

/** Which phase index (0-based into PHASES) the run is in, from agent statuses. */
export function currentPhase(st: WarRoom): number {
  const order: AgentId[][] = [["validate", "supervisor"], ["market", "risk", "team"], ["fact_check", "critic"], ["debate"], ["approval"], ["writer", "editor"]];
  let idx = 0;
  order.forEach((ids, i) => {
    if (ids.some((x) => st.agents[x].status !== "idle")) idx = i;
  });
  // a revision round re-runs specialists while the review phase is in progress
  if (idx === 1 && st.round > 0) idx = 2;
  return idx;
}
