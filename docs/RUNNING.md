# Running and deploying PitchProbe

## Services

| Folder | What | Port |
|---|---|---|
| `ai-service/` | FastAPI + LangGraph agents (`api/`) | 8000 |
| `backend/` | Express API + Socket.io (`src/server.js`) and BullMQ worker (`src/worker.js`) | 4000 |
| `frontend/` | Next.js UI | 3000 |
| Postgres, Redis | data, checkpoints, queue, pub/sub | 5432, 6379 |

## Option A: Docker Compose (everything)

```bash
cp ai-service/.env.example ai-service/.env   # add GROQ_API_KEY, GOOGLE_API_KEY, TAVILY_API_KEY
docker compose up --build
# open http://localhost:3000, register, run an analysis
```

Postgres and Redis stay inside the Docker network and are not published to your machine, so they
can't clash with another project's database or Redis. Only the frontend (3000), backend (4000) and
AI service (8000) are published. To move those, set `FRONTEND_PORT`, `BACKEND_PORT` or
`AI_SERVICE_PORT`, for example `BACKEND_PORT=4100 docker compose up --build`.

### Troubleshooting

- **`getaddrinfo ENOTFOUND postgres` / `failed to resolve host 'postgres'`** usually means an earlier
  `up` failed half-way and left containers attached to an old network. Run
  `docker compose down --remove-orphans`, then `docker compose up --build`. Your data volumes are kept.
- **`port is already allocated`**: another app is using 3000, 4000 or 8000. Stop it or pick other
  ports with the variables above.
- The backend, worker and AI service now wait for Postgres (about 2.5 minutes, `DB_CONNECT_RETRIES`)
  and Compose restarts them if they still exit, so a slow database start fixes itself.

## Option B: run services by hand (best for development)

```bash
# publish Postgres + Redis on localhost (use POSTGRES_HOST_PORT / REDIS_HOST_PORT if 5432/6379 are taken)
docker compose -f docker-compose.yml -f docker-compose.ports.yml up -d postgres redis

# AI service
cd ai-service
python -m venv venv && source venv/bin/activate      # Windows: .\venv\Scripts\activate
pip install -r requirements.txt -r requirements-api.txt
uvicorn api.main:app --reload --port 8000
#   no API keys? run the scripted demo graph instead:  python -m tests.fake_server

# Backend (two terminals)
cd backend && npm install
cp .env.example .env    # then export the vars, or use `node --env-file=.env src/server.js`
node --env-file=.env src/server.js
node --env-file=.env src/worker.js

# Frontend
cd frontend && npm install && npm run dev
```

## Tests

```bash
cd ai-service && pytest tests -q                        # API tests with a fake graph, no keys needed
cd backend && npm test                                   # unit tests
TEST_DATABASE_URL=postgresql://pitchprobe:pitchprobe@localhost:5432/pitchprobe_test \
REDIS_URL=redis://localhost:6379/15 npm test             # + end-to-end test (drops that DB's public schema!)
cd frontend && npm run build
```

## Deploy

### Render
1. Push to GitHub, then in Render choose **New > Blueprint** and pick the repo (uses `render.yaml`).
2. Fill the secrets marked `sync: false`: `GROQ_API_KEY`, `GOOGLE_API_KEY`, `TAVILY_API_KEY`,
   one shared `AI_SERVICE_API_KEY` (same value on `pitchprobe-ai`, `pitchprobe-api`, `pitchprobe-worker`),
   `CORS_ORIGINS` (the web URL), `NEXT_PUBLIC_API_URL` (the API URL), and S3 credentials if you want S3.
3. Check that `AI_SERVICE_URL` on the API and worker matches the AI service's private address in the Render dashboard.

### Railway
Create one project with Postgres and Redis plugins, then add four services from this repo:
`ai-service` (root `ai-service/`), `api` (root `backend/`), `worker` (root `backend/`, start command
`node src/worker.js`), `web` (root `frontend/`). Each folder has a `railway.json`. Set the same env vars
as in `backend/.env.example` and `ai-service/.env.example`, using `${{Postgres.DATABASE_URL}}` and
`${{Redis.REDIS_URL}}` references, and `http://ai-service.railway.internal:8000` for `AI_SERVICE_URL`.
Give the AI service a volume mounted at `/app/chroma_db_advanced`.

## Optional: MCP (Part 11)
The AI service can also run as an MCP server for Claude Desktop, Cursor or other agents
(`python -m pitchprobe.integrations.mcp_server`, add `--transport streamable-http --port 8765` for a
network server). To give the agents tools from other MCP servers, mount a `mcp_servers.json` into the
AI service container and set `PITCHPROBE_MCP_CONFIG` to its path. Without it, MCP stays off.

## Environment variables

See `ai-service/.env.example`, `backend/.env.example`, `frontend/.env.example`.
In production the backend refuses to start without `DATABASE_URL`, `REDIS_URL`, `AI_SERVICE_URL` and `JWT_SECRET`.
