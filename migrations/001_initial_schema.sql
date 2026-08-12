CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- tenants: the demo corpus and each uploaded doc set are separate tenants
CREATE TABLE tenants (
    id          BIGSERIAL PRIMARY KEY,
    slug        TEXT UNIQUE NOT NULL,
    name        TEXT NOT NULL,
    is_demo     BOOLEAN NOT NULL DEFAULT FALSE,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- documents: one row per source file
CREATE TABLE documents (
    id            BIGSERIAL PRIMARY KEY,
    tenant_id     BIGINT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    title         TEXT NOT NULL,
    source_path   TEXT,
    product       TEXT,          -- 'postgresql' | 'kubernetes'
    version       TEXT,          -- '13' | '16' | '1.24' | '1.31'
    doc_type      TEXT,          -- 'pdf' | 'markdown'
    page_count    INT,
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (tenant_id, source_path)
);

-- chunks: the retrieval unit
CREATE TABLE chunks (
    id             BIGSERIAL PRIMARY KEY,
    tenant_id      BIGINT NOT NULL REFERENCES tenants(id) ON DELETE CASCADE,
    document_id    BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    pipeline       TEXT NOT NULL,          -- 'v0' | 'v1'
    chunk_index    INT NOT NULL,
    content        TEXT NOT NULL,
    token_count    INT,
    page_number    INT,
    section        TEXT,
    product        TEXT,
    version        TEXT,
    content_type   TEXT DEFAULT 'prose',   -- 'prose' | 'table' | 'code'
    embedding      VECTOR(1024),
    tsv            TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- indexes
CREATE INDEX idx_chunks_tenant       ON chunks (tenant_id);
CREATE INDEX idx_chunks_pipeline     ON chunks (tenant_id, pipeline);
CREATE INDEX idx_chunks_version      ON chunks (tenant_id, product, version);
CREATE INDEX idx_chunks_tsv          ON chunks USING GIN (tsv);
CREATE INDEX idx_chunks_embedding    ON chunks USING hnsw (embedding vector_cosine_ops);

-- seed the demo tenant
INSERT INTO tenants (slug, name, is_demo)
VALUES ('demo', 'Demo corpus — PostgreSQL & Kubernetes docs', TRUE)
ON CONFLICT (slug) DO NOTHING;
