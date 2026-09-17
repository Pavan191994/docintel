-- Marks which served queries were semantic-cache hits, so the cost dashboard
-- can report a hit rate instead of just call volume. Cached hits still get a
-- row here (latency and route are worth tracking) but cost nothing, so
-- queries_today() must exclude them from the daily LLM budget count.
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS cached BOOLEAN NOT NULL DEFAULT false;

CREATE INDEX IF NOT EXISTS idx_usage_cached ON usage_log (cached);
