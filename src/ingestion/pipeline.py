"""Ingestion pipeline. Branches on pipeline config so v0 and v1 coexist.

v0: PyMuPDF text extraction, fixed 500-token chunks, no overlap, no metadata.
    Deliberately naive — it is the baseline every v1 claim is measured against.

v1: structure-aware extraction and chunking. Strips frontmatter, shortcodes and
    running headers; splits on heading boundaries; carries section context into
    both a filterable column and the embedded text.

Both write to the same table, distinguished by the pipeline column, so the eval
runner and the demo can query either without re-ingesting.
"""

from pathlib import Path

from src.common.config import get_pipeline
from src.ingestion.chunk import chunk_fixed
from src.ingestion.chunk_semantic import chunk_markdown, chunk_pdf_page
from src.ingestion.extract import extract
from src.ingestion.metadata import (
    build_section_path,
    extract_markdown,
    extract_pdf_page,
    prepend_context,
)

REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _rows_v0(pages: list[dict], cfg) -> list[dict]:
    """Naive path: split every N tokens, keep no metadata beyond the page."""
    rows = []
    for page in pages:
        for text in chunk_fixed(page["text"], cfg.chunk_size, cfg.chunk_overlap):
            rows.append(
                {
                    "content": text,
                    "embed_text": None,  # v0 embeds raw content
                    "page_number": page["page_number"],
                    "section_path": None,
                    "doc_title": None,
                    "content_type_meta": None,
                }
            )
    return rows


def _rows_v1_markdown(raw: str, path: Path, cfg, product, version) -> list[dict]:
    """Markdown path: clean, chunk on headings, carry the heading path."""
    meta = extract_markdown(raw, str(path))
    rows = []
    for chunk in chunk_markdown(meta["text"], cfg.chunk_size, cfg.chunk_overlap):
        section_path = build_section_path(meta["doc_title"], chunk["headings"])
        rows.append(
            {
                "content": chunk["text"],
                # The embedded string carries product, version and section so a
                # chunk retrieves on its context as well as its words. Stored
                # separately because citations must show the raw passage.
                "embed_text": prepend_context(chunk["text"], section_path, product, version),
                "page_number": None,
                "section_path": section_path,
                "doc_title": meta["doc_title"],
                "content_type_meta": meta["content_type"],
            }
        )
    return rows


def _rows_v1_pdf(pages: list[dict], title: str, cfg, product, version) -> list[dict]:
    """PDF path: strip running headers, chunk on paragraph boundaries.

    Section comes from the running header (chapter) and the numbered heading
    on the page (subsection). Pages that continue a section carry neither, so
    the last seen values are carried forward.
    """
    rows = []
    last_section = None
    last_subsection = None

    for page in pages:
        meta = extract_pdf_page(page["text"], title)
        if meta["section"] and meta["section"] != last_section:
            # New chapter — a subsection from the previous one is meaningless here.
            last_subsection = None
        last_section = meta["section"] or last_section
        last_subsection = meta.get("subsection") or last_subsection

        section_path = build_section_path(None, [], pdf_section=last_section)
        if last_subsection:
            section_path = (
                f"{section_path} > {last_subsection}" if section_path else last_subsection
            )

        for text in chunk_pdf_page(meta["text"], cfg.chunk_size, cfg.chunk_overlap):
            rows.append(
                {
                    "content": text,
                    "embed_text": prepend_context(text, section_path, product, version),
                    "page_number": page["page_number"],
                    "section_path": section_path,
                    "doc_title": title,
                    "content_type_meta": None,
                }
            )
    return rows


async def ingest_file(
    conn,
    path: str,
    tenant_id: int,
    pipeline_version: str,
    product: str | None = None,
    version: str | None = None,
) -> int:
    cfg = get_pipeline(pipeline_version)
    p = Path(path).resolve()

    # Store a repo-relative path so the same file always produces the same
    # source_path regardless of how the caller referenced it. The UNIQUE
    # constraint on (tenant_id, source_path) then makes re-ingestion idempotent.
    try:
        rel_path = str(p.relative_to(REPO_ROOT))
    except ValueError:
        rel_path = str(p)

    is_markdown = p.suffix.lower() in {".md", ".txt"}

    if cfg.chunk_strategy == "semantic" and is_markdown:
        raw = p.read_text(encoding="utf-8", errors="ignore")
        if not raw.strip():
            return 0
        rows = _rows_v1_markdown(raw, p, cfg, product, version)
        page_count = 1
    else:
        pages = extract(str(p))
        if not pages:
            return 0
        page_count = len(pages)
        if cfg.chunk_strategy == "semantic":
            rows = _rows_v1_pdf(pages, p.name, cfg, product, version)
        else:
            rows = _rows_v0(pages, cfg)

    if not rows:
        return 0

    cur = await conn.execute(
        """
        INSERT INTO documents
            (tenant_id, title, source_path, product, version, doc_type, page_count)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (tenant_id, source_path) DO UPDATE SET title = EXCLUDED.title
        RETURNING id
        """,
        (tenant_id, p.name, rel_path, product, version, p.suffix.lstrip("."), page_count),
    )
    doc_id = (await cur.fetchone())[0]

    # Replace only this pipeline's chunks, leaving the other version intact.
    await conn.execute(
        "DELETE FROM chunks WHERE document_id = %s AND pipeline = %s",
        (doc_id, pipeline_version),
    )

    for idx, row in enumerate(rows):
        await conn.execute(
            """
            INSERT INTO chunks
                (tenant_id, document_id, pipeline, chunk_index, content, embed_text,
                 token_count, page_number, section, section_path, doc_title,
                 content_type_meta, product, version)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                tenant_id,
                doc_id,
                pipeline_version,
                idx,
                row["content"],
                row["embed_text"],
                len(row["content"].split()),
                row["page_number"],
                row["section_path"],
                row["section_path"],
                row["doc_title"],
                row["content_type_meta"],
                product,
                version,
            ),
        )

    await conn.commit()
    return len(rows)
