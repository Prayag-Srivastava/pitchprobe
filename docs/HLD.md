# PitchProbe: High-Level Design

PitchProbe is a multi-agent due-diligence system. A VC enters a startup name (optionally uploading a
pitch deck), watches specialist agents research it live, approves or steers their findings, then
reads an investment memo and asks follow-up questions.

## 1. System architecture

```mermaid
flowchart LR
    U[VC in browser] -->|HTTPS REST| FE[Next.js frontend]
    U <-->|WebSocket| API
    FE -->|REST + JWT| API[Express API<br/>REST + Socket.io]
    API -->|enqueue jobs| Q[(Redis<br/>BullMQ queue)]
    Q --> W[BullMQ worker]
    W -->|HTTP + SSE| AI[FastAPI AI service<br/>LangGraph]
    API -->|chat, uploads<br/>HTTP + SSE| AI
    W -->|redis-emitter| PS[(Redis pub/sub)]
    PS -->|socket.io redis adapter| API
    API --> PG[(PostgreSQL<br/>users, analyses,<br/>events, chat)]
    W --> PG
    AI -->|PostgresSaver| PG2[(PostgreSQL<br/>LangGraph checkpoints)]
    AI --> CH[(ChromaDB<br/>deck embeddings)]
    API --> S3[(S3 / R2<br/>original PDFs)]
    AI -->|LLM| GROQ[Groq gpt-oss-120b]
    AI -->|embeddings| GEM[Gemini]
    AI -->|search| TAV[Tavily]
```

`PG` and `PG2` are the same Postgres database in the default deployment; the app tables and the
LangGraph checkpoint tables are separate and owned by different services.

| Component | Responsibility | Tech |
|---|---|---|
| Frontend | Dashboard, live agent timeline, approval UI, report viewer, chat | Next.js 16 (App Router), socket.io-client |
| API | Auth (JWT), REST, ownership checks, Socket.io rooms, report cache | Express 5, Socket.io 4, zod, pg |
| Worker | Runs long analysis jobs, persists events, broadcasts them | BullMQ, @socket.io/redis-emitter |
| AI service | Graph execution, streaming, interrupt/resume, chat memory, PDF ingest | FastAPI, LangGraph, LangChain |
| Postgres | App data + LangGraph checkpoints (pause/resume across restarts) | Postgres 17 |
| Redis | Job queue, Socket.io pub/sub, report cache, partial narrative buffer | Redis 7 (`noeviction`) |
| ChromaDB | Pitch-deck chunks, filtered by `document_name` | Chroma (embedded, on a volume) |
| S3 | Original uploaded PDFs | S3 / Cloudflare R2 / MinIO (local disk in dev) |

## 2. Analysis lifecycle

```mermaid
sequenceDiagram
    autonumber
    actor VC
    participant FE as Next.js
    participant API as Express
    participant Q as BullMQ (Redis)
    participant W as Worker
    participant AI as FastAPI + LangGraph
    participant DB as Postgres

    VC->>FE: "Analyze Airbnb"
    FE->>API: POST /api/analyses
    API->>DB: insert analysis (queued)
    API->>Q: add job start-<id>
    API-->>FE: 202 {id}
    FE->>API: socket: analysis:subscribe {id}
    Q->>W: job
    W->>AI: POST /threads/<id>/runs (SSE)
    loop graph streams
        AI-->>W: node_started / tool_event / agent_token / node_completed
        W->>DB: persist non-token events
        W-->>FE: socket analysis:event (via Redis adapter)
    end
    AI-->>W: interrupt {specialist summaries, reports}
    W->>DB: status = awaiting_approval
    W-->>FE: analysis:status
    Note over AI,DB: graph state is checkpointed in Postgres; no process holds it in memory
    VC->>FE: Approve with instructions
    FE->>API: POST /api/analyses/<id>/resume
    API->>DB: status = resuming (conditional), audit row in approvals
    API->>Q: add job resume-<id>
    Q->>W: job
    W->>AI: POST /threads/<id>/resume (SSE) -> Command(resume=...)
    AI-->>W: narrative_token ... completed {final_report}
    W->>DB: status = completed, final_report
    W-->>FE: analysis:status completed
    VC->>FE: "What would change your mind?"
    FE->>API: POST /api/analyses/<id>/chat
    API->>AI: POST /threads/<id>/chat (SSE)
    AI-->>API: chat_token ...
    API-->>FE: socket chat:token, then HTTP response with full answer
```

## 3. Agent graph (AI service)

```mermaid
flowchart TD
    S([START]) --> V[validate]
    V -->|invalid| E([END])
    V -->|valid| SUP[supervisor<br/>picks specialists]
    SUP -->|Send fan-out| M[market agent]
    SUP --> R[risk agent]
    SUP --> T[team agent]
    M --> FC[fact_check<br/>citations, web, calculator]
    R --> FC
    T --> FC
    FC --> C{critic}
    C -.->|revise: major issues, max 1 round| M
    C -->|contested question| D[debate<br/>bull vs bear, judge]
    C -->|ok| G{{approval_gate<br/>interrupt}}
    D --> G
    G -->|approve / instructions / edit| SY[synthesizer / Writer<br/>structured + streamed narrative]
    G -->|reject| E
    SY --> ED[editor<br/>final memo]
    ED --> E
```

Research specialists (market, risk, team) run in parallel. The Fact-Check agent verifies their claims
and citations, the Critic either sends weak reports back or escalates a contested question to the
Debate agent, a human approves at the gate, the Writer synthesizes and the Editor polishes the memo.
The API doesn't depend on node names: it reads whatever nodes the graph emits, and the frontend
labels unknown nodes automatically.

`ai-service/api/graph_factory.py` is the only place that imports graph code. It uses
`pitchprobe.graph.builder.build_graph`, with a fallback to the Part 8.3 graph.

### 3.1 MCP integrations (Part 11, optional)

```mermaid
flowchart LR
    subgraph AI[AI service]
        AG[market / risk / team /<br/>fact_check / lead agents]
        CL[mcp_client<br/>langchain-mcp-adapters]
        SRV[mcp_server<br/>FastMCP]
    end
    CFG[[PITCHPROBE_MCP_CONFIG<br/>mcp_servers.json]] --> CL
    CL -->|stdio / streamable HTTP / SSE| EXT[External MCP servers<br/>filings, data room, CRM...]
    CL -->|server-prefixed tools| AG
    DESK[Claude Desktop / Cursor /<br/>other agents] -->|MCP| SRV
    SRV --> TOOLS[deck search, citation checker,<br/>sandboxed Python, web search,<br/>analyze_startup]
```

* **Inbound (server).** `python -m pitchprobe.integrations.mcp_server` exposes PitchProbe's tools, a
  `due_diligence_checklist` prompt and a `pitchprobe://decks` resource over stdio or streamable HTTP.
  `--with-analysis` adds `analyze_startup`, which runs the full graph and answers the approval gate
  automatically. The protocol uses stdout on stdio, so tool bodies redirect prints to stderr.
* **Outbound (client).** When `PITCHPROBE_MCP_CONFIG` (or inline `PITCHPROBE_MCP_SERVERS`) is set,
  `get_mcp_tools(agent)` discovers each server's tools once per process and appends them to the
  agents named in that server's `agents` list. Tools are prefixed with the server name so they can't
  shadow built-ins, an optional `tools` allow-list narrows what an agent sees, and `${VAR}` in the
  config is expanded from the environment so tokens stay out of the file.
* **Failure isolation.** Unset config means the MCP SDK is never imported. A broken config or an
  unreachable server is logged and skipped, so an analysis never fails because of MCP.
* **Trust.** External tool output goes through the same Part 9 middleware as built-in tools
  (prompt-injection sanitizer, retries, call limits).
* **Sync agents, async adapters.** The adapters return async-only tools. `make_sync_compatible` wraps
  them so the graph's sync `agent.invoke` works; each call opens a short MCP session, which is safe
  across event loops.

### 3.2 Two multi-agent styles

The production path is the LangGraph graph above: the control flow (fan-out, review loop, approval)
is fixed in code, which makes it predictable and auditable. `pitchprobe.integrations.multi_agent`
adds LangChain's lighter **subagents-as-tools** pattern: a Lead Analyst agent calls the market, risk
and team agents as tools and picks which ones a question needs. It suits ad-hoc questions ("who are
the founders?" needs only the team agent) but gives no guaranteed review or human gate, so it is
exposed as a second graph (`lead_analyst` in `langgraph.json`, handy with Agent Chat UI) rather
than replacing the main one.

## 4. Streaming contract

One JSON event per SSE `data:` line, identical from FastAPI to the worker to the browser:

| type | fields | persisted? |
|---|---|---|
| `run_started` | thread_id | yes |
| `node_started` / `node_completed` | node, update | yes |
| `tool_event` | agent, tool, event, query… (from `get_stream_writer`) | yes |
| `agent_token` | node, text | no (broadcast only) |
| `narrative_token` | text | buffered in Redis until completion |
| `interrupt` | payload | yes, and on `analyses.interrupt` |
| `completed` | status, final_report, final_summary | yes |
| `error` | message | yes |

A page refresh rebuilds the timeline from `agent_events` and the in-progress narrative from Redis.

## 5. Data model

```mermaid
erDiagram
    users ||--o{ analyses : owns
    users ||--o{ documents : uploads
    analyses ||--o{ agent_events : streams
    analyses ||--o{ approvals : "HITL decisions"
    analyses ||--o{ chat_messages : "Q&A"
    analyses {
        uuid id PK "also the LangGraph thread_id"
        uuid user_id FK
        text startup_name
        enum status "queued|running|awaiting_approval|resuming|completed|invalid|failed"
        jsonb interrupt
        jsonb final_report
        text final_summary
    }
    documents {
        uuid id PK
        text document_name "Chroma metadata filter"
        text storage_key "s3:// or local path"
    }
```

LangGraph's own tables (`checkpoints`, `checkpoint_writes`, `checkpoint_blobs`, `checkpoint_migrations`)
are created by `PostgresSaver.setup()`. Chat history lives in checkpoint thread `<id>:chat` (used by
the model) and is mirrored to `chat_messages` (used by the UI).

## 6. Key design decisions

- **Queue between API and AI service.** Runs take minutes and cost money. BullMQ decouples them from
  HTTP requests, caps concurrency (`WORKER_CONCURRENCY`), and survives API restarts. Jobs use
  `attempts: 1` because a graph run isn't idempotent; if a stalled job is re-run, the AI service
  answers 409 and the worker syncs status from the checkpoint instead of re-running.
- **Interrupts are durable.** While awaiting approval nothing is held in memory. Resume can land on
  any worker and any AI-service replica because state is in Postgres.
- **Chat skips the queue.** It's short and interactive, so the API streams it directly.
- **Idempotent approvals.** `UPDATE … WHERE status = 'awaiting_approval'` means a double click or a
  second tab can't resume twice.
- **Service auth.** The AI service is private and checks a shared `X-Internal-Key`. Users never reach it.
- **One event schema end to end** keeps the worker a thin relay and makes the UI testable with a fake graph.
- **MCP is opt-in and fail-open.** New data sources plug in through config, not code, and a dead MCP
  server costs an agent some tools, never the run.

## 7. Scaling and limits

| Concern | Today | Next step |
|---|---|---|
| AI service replicas | 1 (embedded Chroma on a local disk; in-process "already running" guard) | Run Chroma as a server (`chromadb/chroma`), then scale replicas; move the running-guard to a Redis lock |
| Worker throughput | `WORKER_CONCURRENCY` x replicas | Bounded mostly by Groq / Tavily rate limits |
| Socket fan-out | Redis adapter, any number of API replicas | Sticky sessions needed only if the polling transport is used |
| Cost control | Per-user rate limit on new analyses (`ANALYSES_PER_HOUR`) | Token accounting per analysis (Part 9 middleware) |
| Auth | JWT in localStorage | httpOnly cookies + refresh tokens |
| Cancellation | Not supported | Abort the SSE request and add a cancel flag checked between nodes |

## 8. Deployment

```mermaid
flowchart LR
    subgraph Render / Railway
      WEB[pitchprobe-web<br/>Next.js] --- APIS[pitchprobe-api<br/>Express]
      APIS --- WK[pitchprobe-worker]
      APIS -. private .- AIS[pitchprobe-ai<br/>FastAPI + disk for Chroma]
      WK -. private .- AIS
      DB[(Managed Postgres)]
      KV[(Managed Redis<br/>noeviction)]
    end
    APIS --- DB
    WK --- DB
    AIS --- DB
    APIS --- KV
    WK --- KV
    APIS --- S3[(S3 / R2)]
```

`render.yaml` is a ready Blueprint; each service also has a `railway.json`. See the README for steps.
