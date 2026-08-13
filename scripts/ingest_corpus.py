"""
Ingest the demo corpus into the database.

The corpus is four sources — two versions each of PostgreSQL and Kubernetes docs.
Two versions of the same product is the point: near-identical language across
versions is the hardest retrieval problem in this project, and it is what the
version-confusion questions in the golden dataset are built on.

Usage:
    python scripts/ingest_corpus.py --pipeline v0
    python scripts/ingest_corpus.py --pipeline v0 --source postgres
    python scripts/ingest_corpus.py --pipeline v0 --limit 50   # smoke test

Re-running is safe. ingest_file() deletes existing chunks for the same
document + pipeline before inserting, so v0 and v1 never clobber each other.
"""

import argparse
import asyncio
import sys
import time
from dataclasses import dataclass
from pathlib import Path

# Running "python scripts/ingest_corpus.py" puts scripts/ on sys.path, not the
# repo root, so "src" is not importable. Add the repo root explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.db import close_pool, get_conn, open_pool  # noqa: E402
from src.ingestion.pipeline import ingest_file  # noqa: E402

# Everything is relative to the repo root so the script behaves the same
# on the Mac and on the server.
REPO_ROOT = Path(__file__).resolve().parent.parent
RAW = REPO_ROOT / "data" / "raw"


@dataclass(frozen=True)
class Source:
    """One product version to ingest.

    product/version are written onto every chunk. Retrieval filters on them,
    so a question scoped to "Kubernetes 1.31" never surfaces 1.24 content.
    Getting these tags wrong silently breaks the version-confusion demo.
    """

    name: str
    product: str
    version: str
    path: Path
    pattern: str  # glob; a single file is just a glob that matches one path


SOURCES = [
    Source("pg13", "postgresql", "13", RAW / "postgres", "postgresql-13-A4.pdf"),
    Source("pg16", "postgresql", "16", RAW / "postgres", "postgresql-16-A4.pdf"),
    Source(
        "k8s-1.24",
        "kubernetes",
        "1.24",
        RAW / "kubernetes" / "k8s-1.24" / "content" / "en" / "docs",
        "**/*.md",
    ),
    Source(
        "k8s-1.31",
        "kubernetes",
        "1.31",
        RAW / "kubernetes" / "k8s-1.31" / "content" / "en" / "docs",
        "**/*.md",
    ),
]


async def get_tenant_id(conn, slug: str) -> int:
    """Look up the tenant row. Fail loudly rather than silently ingesting
    into the wrong tenant — that would poison the demo corpus."""
    cur = await conn.execute("SELECT id FROM tenants WHERE slug = %s", (slug,))
    row = await cur.fetchone()
    if row is None:
        raise SystemExit(f"tenant '{slug}' not found — check migrations ran")
    return row[0]


async def ingest_source(conn, source: Source, tenant_id: int, pipeline: str,
                        limit: int | None) -> tuple[int, int]:
    """Ingest one source. Returns (files_processed, chunks_created)."""
    if not source.path.exists():
        print(f"  SKIP {source.name}: {source.path} not found — run download_corpus.sh")
        return 0, 0

    files = sorted(source.path.glob(source.pattern))
    if limit:
        files = files[:limit]

    if not files:
        print(f"  SKIP {source.name}: no files matched {source.pattern}")
        return 0, 0

    total_chunks = 0
    processed = 0

    for i, path in enumerate(files, start=1):
        try:
            n = await ingest_file(
                conn,
                str(path),
                tenant_id=tenant_id,
                pipeline_version=pipeline,
                product=source.product,
                version=source.version,
            )
        except Exception as exc:
            # One malformed file should not abort a 1,300-file run.
            # Report and continue; the summary shows what was skipped.
            print(f"  ERROR {path.name}: {type(exc).__name__}: {exc}")
            continue

        total_chunks += n
        processed += 1

        # Progress every 100 files — markdown sources are large enough
        # that silence for several minutes looks like a hang.
        if i % 100 == 0 or i == len(files):
            print(f"  {source.name}: {i}/{len(files)} files, {total_chunks} chunks")

    return processed, total_chunks


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline",
        default="v0",
        choices=["v0", "v1"],
        help="which chunking strategy to use; both can coexist in the DB",
    )
    parser.add_argument("--tenant", default="demo", help="tenant slug to ingest into")
    parser.add_argument(
        "--source",
        help="ingest only this source (pg13, pg16, k8s-1.24, k8s-1.31)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="max files per source — use for a quick smoke test",
    )
    args = parser.parse_args()

    selected = SOURCES
    if args.source:
        selected = [s for s in SOURCES if s.name == args.source]
        if not selected:
            raise SystemExit(
                f"unknown source '{args.source}'. "
                f"Options: {', '.join(s.name for s in SOURCES)}"
            )

    started = time.perf_counter()
    await open_pool()

    grand_files = 0
    grand_chunks = 0

    try:
        async with get_conn() as conn:
            tenant_id = await get_tenant_id(conn, args.tenant)
            print(f"Ingesting into tenant '{args.tenant}' (id={tenant_id}), "
                  f"pipeline={args.pipeline}\n")

            for source in selected:
                print(f"{source.product} {source.version}")
                files, chunks = await ingest_source(
                    conn, source, tenant_id, args.pipeline, args.limit
                )
                grand_files += files
                grand_chunks += chunks
                print()
    finally:
        # Always close the pool, even if ingestion raised — otherwise the
        # process hangs on exit waiting for connections to drain.
        await close_pool()

    elapsed = time.perf_counter() - started
    print(f"Done: {grand_files} files, {grand_chunks} chunks in {elapsed:.1f}s")


if __name__ == "__main__":
    asyncio.run(main())