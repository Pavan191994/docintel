ALTER TABLE chunks ADD COLUMN IF NOT EXISTS section_path TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS doc_title TEXT;
ALTER TABLE chunks ADD COLUMN IF NOT EXISTS content_type_meta TEXT;
CREATE INDEX IF NOT EXISTS idx_chunks_section ON chunks (tenant_id, pipeline, section_path);
