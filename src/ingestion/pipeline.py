from pathlib import Path

from src.common.config import get_pipeline
from src.ingestion.chunk import chunk_fixed
from src.ingestion.extract import extract

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


async def ingest_file(conn, path: str, tenant_id: int, pipeline_version: str,
                      product: str | None = None, version: str | None = None) -> int:
    cfg = get_pipeline(pipeline_version)
    p = Path(path).resolve()

    # Store a repo-relative path so the same file always produces the same
    # source_path, regardless of how the caller referenced it. The UNIQUE
    # constraint on (tenant_id, source_path) then makes re-ingestion idempotent.
    try:
        rel_path = str(p.relative_to(REPO_ROOT))
    except ValueError:
        rel_path = str(p)  # file outside the repo — keep the absolute path

    pages = extract(str(p))
    if not pages:
        return 0

    cur = await conn.execute(
        """
        INSERT INTO documents
            (tenant_id, title, source_path, product, version, doc_type, page_count)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (tenant_id, source_path) DO UPDATE SET title = EXCLUDED.title
        RETURNING id
        """,
        (tenant_id, p.name, rel_path, product, version, p.suffix.lstrip("."), len(pages)),
    )
    doc_id = (await cur.fetchone())[0]

    # re-ingesting replaces this pipeline's chunks only, leaving the other version intact
    await conn.execute(
        "DELETE FROM chunks WHERE document_id = %s AND pipeline = %s",
        (doc_id, pipeline_version),
    )

    idx = 0
    for page in pages:
        for text in chunk_fixed(page["text"], cfg.chunk_size, cfg.chunk_overlap):
            await conn.execute(
                """
                INSERT INTO chunks (tenant_id, document_id, pipeline, chunk_index,
                                    content, token_count, page_number, product, version)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (tenant_id, doc_id, pipeline_version, idx, text,
                 len(text.split()), page["page_number"], product, version),
            )
            idx += 1

    await conn.commit()
    return idx