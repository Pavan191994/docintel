import argparse
import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.db import close_pool, get_conn, open_pool  # noqa: E402
from src.embeddings.embedder import embed_texts  # noqa: E402


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pipeline", default="v0")
    parser.add_argument("--batch", type=int, default=256)
    args = parser.parse_args()

    await open_pool()
    started = time.perf_counter()
    done = 0

    try:
        async with get_conn() as conn:
            cur = await conn.execute(
                """
                SELECT id, COALESCE(embed_text, content) FROM chunks
                WHERE pipeline=%s AND embedding IS NULL
                ORDER BY id LIMIT %s
                """,
                (args.pipeline, args.batch),
            )
            total = (await cur.fetchone())[0]
            print(f"{total} chunks to embed\n")

            while True:
                # Pull only unembedded rows, so the script is resumable —
                # kill it halfway and re-running picks up where it stopped.
                cur = await conn.execute(
                    """
                    SELECT id, content FROM chunks
                    WHERE pipeline=%s AND embedding IS NULL
                    ORDER BY id LIMIT %s
                    """,
                    (args.pipeline, args.batch),
                )
                rows = await cur.fetchall()
                if not rows:
                    break

                ids = [r[0] for r in rows]
                vectors = embed_texts([r[1] for r in rows])

                # One round trip instead of 256. unnest() expands the arrays into
                # rows, which we join back to chunks by id.
                await conn.execute(
                    """
                    UPDATE chunks SET embedding = data.emb::vector
                    FROM (SELECT unnest(%s::bigint[]) AS id,
                                 unnest(%s::text[])   AS emb) AS data
                    WHERE chunks.id = data.id
                    """,
                    (ids, [str(v) for v in vectors]),
                )
                await conn.commit()

                done += len(rows)
                rate = done / (time.perf_counter() - started)
                eta = (total - done) / rate if rate else 0
                print(f"  {done}/{total}  {rate:.0f}/s  ETA {eta / 60:.1f}m")
    finally:
        await close_pool()

    print(f"\nDone in {(time.perf_counter() - started) / 60:.1f}m")


if __name__ == "__main__":
    asyncio.run(main())
