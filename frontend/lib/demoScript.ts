/**
 * A short scripted run for the landing page hero. It produces the same event types the
 * backend streams, so the hero is rendered by the real war room components.
 */
import type { TimedEvent } from "./warroom";

type At = [number, TimedEvent];

function speak(node: string, text: string, start: number, every = 45): { events: At[]; end: number } {
  const words = text.split(/(\s+)/).filter(Boolean);
  const events: At[] = words.map((w, i) => [start + i * every, { type: "agent_token", node, text: w }]);
  return { events, end: start + words.length * every };
}

function tool(agent: string, kind: string, toolName: string, query: string, start: number, ms = 1100): At[] {
  return [
    [start, { type: "tool_event", event: `${kind}_started`, agent, tool: toolName, query }],
    [start + ms, { type: "tool_event", event: `${kind}_complete`, agent, tool: toolName, query, results_count: 5 }],
  ];
}

export function demoScript(): At[] {
  const ev: At[] = [];
  const push = (...xs: At[]) => ev.push(...xs);

  push([0, { type: "run_started" }], [100, { type: "node_started", node: "validate" }]);
  push([700, { type: "node_completed", node: "validate", update: { is_valid: true } }], [800, { type: "node_started", node: "supervisor" }]);
  push(...speak("supervisor", "B2B health-tech with a deck on file. Running market, risk and team in parallel.", 900, 35).events);
  push([3000, { type: "node_completed", node: "supervisor", update: { specialists_to_run: ["market", "risk", "team"] } }]);

  const lanes: [string, string, string][] = [
    ["market", "Sizing the clinic software market and checking the deck's TAM against independent data.", "clinic software market size 2026"],
    ["risk", "Patient notes mean HIPAA exposure. Checking enforcement history and the burn-rate slide.", "HIPAA AI clinical notes"],
    ["team", "Profiling the founders: prior companies, exits and domain depth.", "founders background"],
  ];
  let specialistsEnd = 0;
  lanes.forEach(([a, text, q], i) => {
    const t0 = 3100 + i * 250;
    push([t0, { type: "node_started", node: `${a}_specialist` }]);
    const s1 = speak(`${a}_specialist`, text, t0 + 300);
    push(...s1.events);
    push(...tool(a, "web_search", "search_web", q, s1.end + 100));
    const s2 = speak(`${a}_specialist`, " Evidence collected. Filing the report.", s1.end + 1400);
    push(...s2.events);
    const report = a === "market" ? { market_size_usd: "$38B", industry: "Clinic SaaS", main_competitors: ["a", "b", "c"], confidence: "medium" }
      : a === "risk" ? { overall_severity: "medium", regulatory_risks: ["x", "y"], financial_risks: ["z"], confidence: "high" }
      : { overall_team_score: "strong", founders: [{}, {}, {}], confidence: "high" };
    push([s2.end + 300, { type: "node_completed", node: `${a}_specialist`, update: { specialist_reports: [{ name: a, report }] } }]);
    specialistsEnd = Math.max(specialistsEnd, s2.end + 300);
  });

  let t = specialistsEnd + 300;
  push([t, { type: "node_started", node: "fact_check" }]);
  push(...speak("fact_check", "Verifying six claims against independent sources.", t + 200).events);
  push(...tool("fact_check", "web_search", "search_web", "independent market estimate", t + 1400));
  t += 3200;
  const claims = [
    { agent: "market", claim: "Clinic software market is ~$38B", verdict: "supported" },
    { agent: "market", claim: "Deck TAM of $52B is clinic-only", verdict: "contradicted" },
    { agent: "team", claim: "CEO led product at a unicorn", verdict: "supported" },
    { agent: "risk", claim: "SOC 2 audit in progress", verdict: "unverifiable" },
  ];
  push([t, { type: "node_completed", node: "fact_check", update: { fact_check: { claims, overall_reliability: "medium" } } }]);
  push([t + 100, { type: "node_started", node: "critic" }]);
  const c = speak("critic", "Market and team are solid. Two points are genuinely contested: send them to debate.", t + 200);
  push(...c.events);
  t = c.end + 200;
  push([t, { type: "node_completed", node: "critic", update: { critique: { overall_quality: 8, contested_points: ["Pricing power vs bundled AI", "16-month CAC payback"] }, revision_feedback: {} } }]);
  push([t + 100, { type: "node_started", node: "debate" }]);
  push([t + 150, { type: "tool_event", event: "debate_started", agent: "debate", topics: ["Pricing power vs bundled AI"] }]);
  const b1 = speak("debate", "Bull: Workflow lock-in across scheduling, billing and notes; NRR is 128%. ", t + 300, 40);
  const b2 = speak("debate", "Bear: A free scribe inside the EHR caps pricing. ", b1.end + 100, 40);
  const b3 = speak("debate", "Judge: Lock-in outweighs bundling for now. ", b2.end + 100, 40);
  push(...b1.events, ...b2.events, ...b3.events);
  t = b3.end + 200;
  push([t, { type: "tool_event", event: "debate_verdict", agent: "debate", topic: "Pricing power vs bundled AI", winner: "bull", verdict: "Lock-in outweighs bundling for now." }]);
  push([t + 300, { type: "node_completed", node: "debate", update: {} }]);
  push([t + 400, { type: "node_started", node: "approval_gate" }], [t + 500, { type: "interrupt" }]);
  push([t + 2200, { type: "node_completed", node: "approval_gate", update: { review_action: "approve" } }]);
  push([t + 2300, { type: "node_started", node: "synthesizer" }]);
  const n = "Strong team, large market, real lock-in. Cash is the risk: proceed with caution.".split(/(\s+)/);
  n.forEach((w, i) => push([t + 2500 + i * 45, { type: "narrative_token", text: w }]));
  t = t + 2600 + n.length * 45;
  push([t, { type: "node_completed", node: "synthesizer", update: { final_report: { investment_recommendation: "invest_with_caution" } } }]);
  push([t + 100, { type: "node_started", node: "editor" }]);
  push([t + 1600, { type: "node_completed", node: "editor", update: { final_memo: "# Invest with caution" } }]);
  push([t + 1700, { type: "completed", status: "completed", health: { outcome: "ok" } }]);

  return ev.sort((x, y) => x[0] - y[0]);
}
