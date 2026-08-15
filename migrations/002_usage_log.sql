-- Tracks every LLM call for cost visibility and to enforce a daily demo ceiling.
-- Rate limiting stops one abusive client; this stops many clients collectively
-- draining the API balance, which would take the public demo offline.
CREATE TABLE IF NOT EXISTS usage_log (
    id                BIGSERIAL PRIMARY KEY,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    tenant_id         BIGINT REFERENCES tenants(id) ON DELETE SET NULL,
    pipeline          TEXT,
    model             TEXT,
    prompt_tokens     INT NOT NULL DEFAULT 0,
    completion_tokens INT NOT NULL DEFAULT 0,
    latency_ms        INT
);

CREATE INDEX IF NOT EXISTS idx_usage_created ON usage_log (created_at DESC);
