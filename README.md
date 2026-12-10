# 🚀 PitchProbe

> Production-grade AI-powered startup due diligence platform built with LangChain, LangGraph, and modern agentic AI architecture.

## What It Is

PitchProbe is a multi-agent AI system that analyzes startups for venture capital due diligence. Six kinds of agents work as an investment committee: Research specialists (market, risk, team) gather evidence from pitch decks and the web, a Fact-Check agent verifies their claims and citations, a Critic sends weak reports back for revision and flags contested questions for a bull-vs-bear Debate, a Writer synthesizes the recommendation, and an Editor turns it into a publishable memo.

## Architecture

```
validate → supervisor → [market | risk | team]          Research (parallel)
         → fact_check → critic ─┬→ back to specialists   (major issues, max 1 round)
                                ├→ debate                 (bull vs bear, judge rules)
                                └→ approval_gate 🛑       (human: approve / steer / edit / reject)
         → synthesizer (Writer) → editor → final memo
```

- **Review loop:** Fact-Check (citation checker + web + code executor), Critic, Debate and Editor agents

- **Multi-Agent Orchestration:** LangGraph supervisor pattern with parallel specialist agents
- **Document-Aware RAG:** ChromaDB + Gemini embeddings with metadata filtering
- **Live Streaming:** Real-time progress events and token-level narrative streaming
- **Dual-LLM Synthesis:** Structured data layer + streamed narrative layer
- **Production Patterns:** middleware stack (retries, call limits, token budget, dynamic model selection, PII redaction), guardrails (input validation, prompt-injection sanitizer, source grounding), rate limiting, token and cost tracking, node retry policies, graceful degradation
- **Runs on free API keys:** agents spread across Groq models (one daily quota each), per-minute limits waited out, automatic fallback to Gemini when a quota runs out, an economy mode that trims tokens per run, and tokens logged per agent
- **Demo replay:** any finished run can be exported and replayed in the live UI with no API calls ("Watch demo")
- **Observability:** LangSmith tracing, LangGraph Studio, offline pytest suite, eval set with code and LLM-as-judge evaluators

## Tech Stack

**AI/ML:**
- LangChain (agents, tools, RAG)
- LangGraph (orchestration, state management, streaming)
- Groq `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` (one model per agent, set in `.env`)
- Google Gemini (embeddings, and the fallback model when a Groq quota runs out)
- ChromaDB (vector store)
- Tavily (web search)

**Infrastructure:**
- FastAPI (AI service)
- Express.js + Socket.io (backend)
- Next.js (frontend)
- PostgreSQL + Redis
- Docker

## Project Status

All 15 parts of the learning roadmap are implemented.

| Part | Topic | Status |
|------|-------|--------|
| 1 | Foundation (models, structured output) | ✅ Complete |
| 2 | Tools & tool calling | ✅ Complete |
| 3 | RAG pipeline | ✅ Complete |
| 4 | Single-agent deep dive | ✅ Complete |
| 5 | Multi-agent with LangGraph | ✅ Complete |
| 6 | Streaming | ✅ Complete |
| 7 | Memory & persistence | ✅ Complete |
| 8 | Human-in-the-loop (approve / steer / edit / reject) | ✅ Complete |
| 5+ | Six-agent review loop (fact-check, critic, debate, editor) | ✅ Complete |
| 9 | Production features (middleware, guardrails, cost) | ✅ Complete |
| 10 | Observability (LangSmith, tests, evals) | ✅ Complete |
| 11 | MCP server + external MCP tools, subagents-as-tools pattern | ✅ Complete |
| 12 | Backend (FastAPI wrapper, Express, Socket.io, BullMQ) | ✅ Complete |
| 13 | Frontend (Next.js, live agent feed, report viewer, chat) | ✅ Complete |
| 14 | Database & storage (Postgres, Redis, Chroma, S3) | ✅ Complete |
| 15 | Deployment & HLD (Docker, Render/Railway, CI) | ✅ Complete |

## Code Layout (ai-service/)

```
pitchprobe/                 core package (import has no side effects)
  config.py                 settings from env / .env
  llm.py                    get_chat_model(role): cached model factory
  tools/                    stream events, Chroma retrieval, deck + web tools
  agents/                   report schemas, market / risk / team agents, registry,
                            fact_check / critic / debate / editor review agents
  tools/                    + code_executor (sandboxed math), citation_checker
  middleware/               Part 9: guardrails, cost tracking, model selection, rate limit
  observability/            Part 10: LangSmith run config
  integrations/             Part 11: MCP server, MCP client for agents, lead-analyst multi-agent
  graph/                    state, nodes, review loop, approval gate, synthesizer,
                            builder, SQLite checkpointer, console runner
  studio.py                 entry point for `langgraph dev` (langgraph.json)
evals/                      dataset + evaluators + runner (local or LangSmith)
pitchprobe_agents/          legacy import path (re-exports from pitchprobe)
partN_*.py                  learning-path demos, Parts 1-11
mcp_servers.example.json    template for external MCP servers (PITCHPROBE_MCP_CONFIG)
tests/                      offline tests (fake LLMs, no API keys)
```

```python
from pitchprobe.graph import build_graph
from pitchprobe.graph.checkpoint import sqlite_checkpointer
graph = build_graph(checkpointer=sqlite_checkpointer())   # with_approval=True by default
```

## Setup

```bash
# Clone
git clone https://github.com/Prayag-Srivastava/pitchprobe.git
cd pitchprobe/ai-service

# Virtual environment
python -m venv venv
.\venv\Scripts\activate   # Windows
# source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Configure API keys
cp .env.example .env
# Edit .env and add your GROQ_API_KEY, GOOGLE_API_KEY, TAVILY_API_KEY
# Each agent has its own model setting (PITCHPROBE_MODEL_<AGENT>); the defaults suit free keys.
# See docs/RUNNING.md ("Free API keys") for the model spread, Gemini fallback and ECONOMY_MODE.
# If Groq retires a model, change it there: https://console.groq.com/docs/models

# Build the vector store (one-time, from a pitch deck PDF)
python part3_advanced_pitch_deck_analyzer.py

# Run the full multi-agent streaming system
python part6_6_full_streaming_pitchprobe.py

# Run it with the human approval gate (approve / steer / edit / reject)
python part8_3_pitchprobe_with_approval.py

# Part 9: production layer (guardrails, cost per model, budget-aware model choice)
python part9_production_features.py "Stripe" 0.20

# Part 10: traced run (set LANGSMITH_* in .env), Studio, evals
python part10_observability.py
langgraph dev                       # needs: pip install -U "langgraph-cli[inmem]"
python -m evals.run_evals --limit 2

# Part 11: MCP server + MCP tools in agents (no API keys), then the lead-analyst pattern
python part11_mcp_integrations.py
python part11_mcp_integrations.py --lead "Who founded Airbnb and is the team strong?"

# Offline tests (no API keys)
pytest
# Live smoke tests (real API calls)
pytest --live -m live
```

## MCP (Part 11)

**Use PitchProbe's tools from any MCP client.** Add this to Claude Desktop, Cursor or VS Code:

```json
{"mcpServers": {"pitchprobe": {
  "command": "python",
  "args": ["-m", "pitchprobe.integrations.mcp_server"],
  "cwd": "/path/to/pitchprobe/ai-service"
}}}
```

Tools: `list_pitch_decks`, `search_pitch_deck`, `check_citations`, `execute_python`, `search_web`
(when `TAVILY_API_KEY` is set) and, with `--with-analysis`, `analyze_startup` (full six-agent run).
Over HTTP: `python -m pitchprobe.integrations.mcp_server --transport streamable-http --port 8765`.

**Give the agents external MCP tools.** Copy `mcp_servers.example.json` to `mcp_servers.json`, enable
the servers you want, and set `PITCHPROBE_MCP_CONFIG=mcp_servers.json`. Each server's `agents` list
picks which agents get its tools (`market`, `risk`, `team`, `fact_check`, `lead`). Leave the variable
unset and nothing MCP-related loads; an unreachable server is skipped with a warning.

## Full stack (Parts 12–15)

PitchProbe now runs as a web app: Next.js frontend → Express + Socket.io + BullMQ backend → FastAPI
wrapper around the LangGraph agents, with Postgres (app data + LangGraph checkpoints), Redis and Chroma.

- Run it: [docs/RUNNING.md](docs/RUNNING.md) (`docker compose up --build`)
- Architecture and diagrams: [docs/HLD.md](docs/HLD.md)
