-- v1 metadata: section context for filtering and for prepending to embeddings.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section_path       TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS doc_title          TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS content_type_meta  TEXT;

-- The exact string sent to the embedder. Stored separately from content so
-- citations show the raw passage while embeddings carry section context.
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embed_text TEXT;

CREATE INDEX IF NOT EXISTS idx_chunks_section
    ON chunks (tenant_id, pipeline, section_path);
