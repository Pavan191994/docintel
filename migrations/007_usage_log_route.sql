-- Which route handled the query (simple / multihop / sql). Needed for the
-- cost dashboard: multihop retrieves 3x the chunks of simple, so cost per
-- query differs by route, and that difference is the case for routing.
-- NULL for rows recorded before this column existed.
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS route TEXT;
CREATE INDEX IF NOT EXISTS idx_usage_route ON usage_log (route);
