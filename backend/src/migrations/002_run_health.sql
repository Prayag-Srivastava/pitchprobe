-- Honest run outcomes: a graph that reached END is not necessarily a usable analysis.
-- degraded = memo exists but some agents failed; rejected = reviewer stopped it at the approval gate.
ALTER TYPE analysis_status ADD VALUE IF NOT EXISTS 'degraded';
ALTER TYPE analysis_status ADD VALUE IF NOT EXISTS 'rejected';
-- {outcome, reason, failed_agents, succeeded_agents, errors, rate_limited} from the AI service
ALTER TABLE analyses ADD COLUMN IF NOT EXISTS health JSONB;
