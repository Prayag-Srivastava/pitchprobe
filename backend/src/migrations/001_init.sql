-- PitchProbe application schema (Part 14).
-- LangGraph checkpoint tables (checkpoints, checkpoint_writes, checkpoint_blobs, ...) live in the
-- same database but are created and owned by the AI service's PostgresSaver.setup().

CREATE TABLE users (
  id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  email         TEXT NOT NULL UNIQUE,
  name          TEXT,
  password_hash TEXT NOT NULL,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE documents (
  id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  user_id       UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  document_name TEXT NOT NULL,           -- the Chroma `document_name` metadata agents filter on
  storage_key   TEXT NOT NULL,           -- S3 key or local path
  size_bytes    INTEGER NOT NULL,
  pages         INTEGER,
  chunks        INTEGER,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX documents_user_idx ON documents(user_id, created_at DESC);

CREATE TYPE analysis_status AS ENUM
  ('queued', 'running', 'awaiting_approval', 'resuming', 'completed', 'invalid', 'failed');

CREATE TABLE analyses (
  id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),  -- also the LangGraph thread_id
  user_id       UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  startup_name  TEXT NOT NULL,
  status        analysis_status NOT NULL DEFAULT 'queued',
  interrupt     JSONB,                  -- pending approval payload while awaiting_approval
  final_report  JSONB,                  -- FinalInvestmentReport
  final_summary TEXT,                   -- markdown report + narrative
  error         TEXT,
  created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  updated_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
  completed_at  TIMESTAMPTZ
);
CREATE INDEX analyses_user_idx ON analyses(user_id, created_at DESC);

-- Non-token stream events, so the live timeline can be rebuilt after a page refresh.
CREATE TABLE agent_events (
  id          BIGSERIAL PRIMARY KEY,
  analysis_id UUID NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
  type        TEXT NOT NULL,
  node        TEXT,
  payload     JSONB NOT NULL,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX agent_events_analysis_idx ON agent_events(analysis_id, id);

-- Audit trail of human-in-the-loop decisions.
CREATE TABLE approvals (
  id           BIGSERIAL PRIMARY KEY,
  analysis_id  UUID NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
  user_id      UUID NOT NULL REFERENCES users(id) ON DELETE CASCADE,
  action       TEXT NOT NULL CHECK (action IN ('approve', 'instructions', 'edit', 'reject')),
  instructions TEXT,
  edits        JSONB,
  created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE chat_messages (
  id          BIGSERIAL PRIMARY KEY,
  analysis_id UUID NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
  role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
  content     TEXT NOT NULL,
  created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX chat_messages_analysis_idx ON chat_messages(analysis_id, id);
