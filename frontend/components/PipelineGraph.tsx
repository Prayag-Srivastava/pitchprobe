"use client";
import { memo } from "react";
import { AGENT_BY_ID, type AgentId } from "@/lib/agents";
import type { AgentStatus } from "@/lib/warroom";
import { PATHS } from "./Icon";

type Statuses = Record<AgentId, { status: AgentStatus; runs: number }>;

const POS: Record<AgentId, [number, number]> = {
  validate: [55, 125],
  supervisor: [165, 125],
  market: [295, 45],
  risk: [295, 125],
  team: [295, 205],
  fact_check: [425, 125],
  critic: [535, 125],
  debate: [645, 125],
  approval: [755, 125],
  writer: [865, 125],
  editor: [975, 125],
};

const EDGES: [AgentId, AgentId][] = [
  ["validate", "supervisor"],
  ["supervisor", "market"], ["supervisor", "risk"], ["supervisor", "team"],
  ["market", "fact_check"], ["risk", "fact_check"], ["team", "fact_check"],
  ["fact_check", "critic"], ["critic", "debate"], ["debate", "approval"],
  ["approval", "writer"], ["writer", "editor"],
];

const R = 25;

function edgePath(a: AgentId, b: AgentId) {
  const [x1, y1] = POS[a];
  const [x2, y2] = POS[b];
  const sx = x1 + R, ex = x2 - R;
  const mx = (sx + ex) / 2;
  return `M${sx},${y1} C${mx},${y1} ${mx},${y2} ${ex},${y2}`;
}

// critic -> approval when there is nothing to debate (dips under the debate node)
const BYPASS = `M${POS.critic[0] + 18},${POS.critic[1] + 18} C${POS.critic[0] + 60},${POS.critic[1] + 80} ${POS.approval[0] - 60},${POS.approval[1] + 80} ${POS.approval[0] - 18},${POS.approval[1] + 18}`;
// critic -> specialists revision loop (arcs over the top)
const LOOP = `M${POS.critic[0]},${POS.critic[1] - R} C${POS.critic[0]},${POS.market[1] - 55} ${POS.market[0] + 40},${POS.market[1] - 55} ${POS.market[0] + 12},${POS.market[1] - R + 2}`;

function edgeState(st: Statuses, a: AgentId, b: AgentId): "idle" | "done" | "active" {
  const A = st[a].status, B = st[b].status;
  if ((A === "done" || A === "failed") && (B === "running" || B === "waiting")) return "active";
  if ((A === "done" || A === "failed") && B !== "idle") return "done";
  return "idle";
}

function Graph({ statuses, ended }: { statuses: Statuses; ended: boolean }) {
  const revising = (["market", "risk", "team"] as AgentId[]).some((x) => statuses[x].runs > 1);
  const loopActive = (["market", "risk", "team"] as AgentId[]).some((x) => statuses[x].runs > 1 && statuses[x].status === "running");
  const bypassUsed = statuses.critic.status === "done" && statuses.debate.status === "idle" && statuses.approval.status !== "idle";

  return (
    <div className="graph-wrap">
      <svg className="graph" viewBox="0 0 1030 250" role="img" aria-label="Agent pipeline">
        <defs>
          <filter id="glow" x="-50%" y="-50%" width="200%" height="200%">
            <feGaussianBlur stdDeviation="4" result="b" />
            <feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge>
          </filter>
          <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M0,0 L10,5 L0,10 z" fill="#f97316" />
          </marker>
        </defs>

        {/* phase bands */}
        <g className="bands">
          <text x="110" y="16">INTAKE</text>
          <text x="295" y="16" textAnchor="middle">PARALLEL RESEARCH</text>
          <text x="535" y="16" textAnchor="middle">REVIEW COMMITTEE</text>
          <text x="755" y="16" textAnchor="middle">HUMAN</text>
          <text x="920" y="16" textAnchor="middle">OUTPUT</text>
        </g>

        <path d={LOOP} className={`edge loop ${loopActive ? "active" : revising ? "done" : ""}`} markerEnd={revising ? "url(#arrow)" : undefined} />
        {revising && <text className="edge-label" x={(POS.critic[0] + POS.market[0]) / 2 + 20} y={POS.market[1] - 30} textAnchor="middle">revise</text>}
        <path d={BYPASS} className={`edge ${bypassUsed ? "done" : "faint"}`} />

        {EDGES.map(([a, b]) => {
          const state = edgeState(statuses, a, b);
          const d = edgePath(a, b);
          return (
            <g key={`${a}-${b}`}>
              <path d={d} className={`edge ${state}`} />
              {state === "active" && (
                <circle r="3.5" className="particle" filter="url(#glow)">
                  <animateMotion dur="1.2s" repeatCount="indefinite" path={d} />
                </circle>
              )}
            </g>
          );
        })}
        {loopActive && (
          <circle r="3.5" className="particle warn" filter="url(#glow)">
            <animateMotion dur="1.6s" repeatCount="indefinite" path={LOOP} />
          </circle>
        )}

        {(Object.keys(POS) as AgentId[]).map((id) => {
          const [x, y] = POS[id];
          const a = AGENT_BY_ID[id];
          const { status, runs } = statuses[id];
          const skipped = ended && status === "idle";
          return (
            <g key={id} className={`gnode g-${skipped ? "skipped" : status}`} transform={`translate(${x},${y})`} style={{ ["--c" as string]: a.color }}>
              {status === "running" && <circle r={R + 9} className="halo" />}
              {status === "waiting" && <circle r={R + 9} className="halo warn" />}
              <circle r={R} className="core" />
              {status === "running" && <circle r={R + 4} className="spin" />}
              <svg x={-11} y={-11} width={22} height={22} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" className="gicon">
                <path d={PATHS[a.icon]} />
              </svg>
              {status === "done" && (
                <g transform={`translate(${R - 6},${-R + 6})`} className="badge-done">
                  <circle r="7" />
                  <path d="M-3,0 L-1,2 L3,-2" />
                </g>
              )}
              {status === "failed" && (
                <g transform={`translate(${R - 6},${-R + 6})`} className="badge-fail">
                  <circle r="7" />
                  <path d="M-2.5,-2.5 L2.5,2.5 M2.5,-2.5 L-2.5,2.5" />
                </g>
              )}
              {runs > 1 && (
                <g transform={`translate(${-R + 6},${-R + 6})`} className="badge-runs">
                  <circle r="7" />
                  <text y="3" textAnchor="middle">{runs}</text>
                </g>
              )}
              <text y={R + 16} textAnchor="middle" className="glabel">{a.name}</text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export const PipelineGraph = memo(Graph);
