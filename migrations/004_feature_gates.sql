-- Structured feature-gate data for the SQL retrieval route. Aggregate and
-- cross-version questions ("which gates were beta in 1.24 and stable by 1.31")
-- are ones vector search answers badly and SQL answers trivially.
CREATE TABLE IF NOT EXISTS feature_gates (
    id            BIGSERIAL PRIMARY KEY,
    name          TEXT NOT NULL,
    stage         TEXT NOT NULL,
    default_value BOOLEAN,
    from_version  TEXT,
    to_version    TEXT,
    doc_version   TEXT NOT NULL,
    UNIQUE (name, stage, from_version, doc_version)
);

CREATE INDEX IF NOT EXISTS idx_gates_name ON feature_gates (name);
CREATE INDEX IF NOT EXISTS idx_gates_stage ON feature_gates (stage, doc_version);
