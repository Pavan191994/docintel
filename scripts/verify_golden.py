"""Interactive verification of golden-dataset candidates.

Shows each candidate next to the chunk it was generated from, so the question you
are answering is "does this chunk actually say this?" rather than "is this true
about PostgreSQL?". The first takes five seconds; the second is research.

Nothing becomes ground truth until it passes through here. A rubber-stamped
golden set is worse than no golden set — it produces confident numbers that are
quietly wrong.

Usage:
    python scripts/verify_golden.py                    # all unverified
    python scripts/verify_golden.py --category table   # one category at a time
    python scripts/verify_golden.py --review-rejected  # revisit rejections
    python scripts/verify_golden.py --stats

Keys:
    y  verify as-is
    n  reject (kept in the file, excluded from the dataset)
    e  edit the expected answer, then verify
    q  edit the question text, then verify
    s  skip for now (stays unverified)
    x  save and exit

Progress is written after every decision, so quitting never loses work.
"""

import argparse
import asyncio
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.db import close_pool, get_conn, open_pool  # noqa: E402

CANDIDATES = Path(__file__).resolve().parent.parent / "eval" / "golden" / "candidates.jsonl"
VERIFIED = Path(__file__).resolve().parent.parent / "eval" / "golden" / "golden.jsonl"

WIDTH = min(shutil.get_terminal_size((100, 24)).columns, 100)


def load() -> list[dict]:
    if not CANDIDATES.exists():
        raise SystemExit(f"{CANDIDATES} not found — run generate_golden.py first")
    return [json.loads(x) for x in CANDIDATES.read_text().splitlines() if x.strip()]


def save(records: list[dict]) -> None:
    """Rewrite the whole file. Small enough that atomicity beats cleverness."""
    tmp = CANDIDATES.with_suffix(".tmp")
    tmp.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    tmp.replace(CANDIDATES)


def export_verified(records: list[dict]) -> int:
    """Write only verified records to golden.jsonl — the file the eval runner reads."""
    verified = [r for r in records if r["status"] == "verified"]
    VERIFIED.write_text("\n".join(json.dumps(r) for r in verified) + "\n")
    return len(verified)


def rule(char: str = "-") -> str:
    return char * WIDTH


def wrap(text: str, indent: str = "") -> str:
    import textwrap

    return textwrap.fill(
        text, width=WIDTH - len(indent), initial_indent=indent, subsequent_indent=indent
    )


async def fetch_chunks(conn, chunk_ids: list[int]) -> list[dict]:
    if not chunk_ids:
        return []
    cur = await conn.execute(
        """
        SELECT id, content, product, version, page_number
        FROM chunks WHERE id = ANY(%s) ORDER BY id
        """,
        (chunk_ids,),
    )
    rows = await cur.fetchall()
    return [
        {"id": r[0], "content": r[1], "product": r[2], "version": r[3], "page": r[4]} for r in rows
    ]


def render(rec: dict, chunks: list[dict], index: int, total: int) -> None:
    print("\n" + rule("="))
    scope = f"{rec.get('product') or 'any'} {rec.get('version') or ''}".strip()
    sub = f" / {rec['subcategory']}" if rec.get("subcategory") else ""
    print(f"[{index}/{total}]  {rec['category']}{sub}  ·  {scope}")
    print(rule("="))

    print("\nQUESTION")
    print(wrap(rec["question"], "  "))

    print("\nEXPECTED ANSWER")
    print(wrap(rec["expected_answer"], "  "))

    if rec["category"] == "unanswerable":
        print("\nSOURCE")
        print(wrap("No source chunk — the correct answer is a refusal.", "  "))
        if rec.get("notes"):
            print(wrap(f"Basis: {rec['notes']}", "  "))
        print("\n  CHECK: confirm the referenced page really is absent from this")
        print("  version. If it exists, this question is wrong and would penalise")
        print("  the system for answering correctly.")
    else:
        for c in chunks:
            page = f", p{c['page']}" if c["page"] else ""
            print(f"\nSOURCE CHUNK {c['id']}  ({c['product']} {c['version']}{page})")
            body = c["content"]
            if len(body) > 1800:
                body = body[:1800] + "\n  … [truncated]"
            print(wrap(body, "  "))

    print("\n" + rule())
    print("  y verify   n reject   e edit answer   q edit question   s skip   x exit")


def prompt_multiline(label: str, current: str) -> str:
    print(f"\ncurrent {label}:\n  {current}")
    print(f"new {label} (blank keeps current):")
    new = input("> ").strip()
    return new or current


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", choices=["lookup", "table", "multihop", "unanswerable"])
    parser.add_argument("--review-rejected", action="store_true")
    parser.add_argument("--stats", action="store_true")
    args = parser.parse_args()

    records = load()

    if args.stats:
        by_status: dict[str, int] = {}
        for r in records:
            by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        print(f"total: {len(records)}")
        for k, v in sorted(by_status.items()):
            print(f"  {k:<12} {v:>3}")
        n = export_verified(records)
        print(f"\ngolden.jsonl contains {n} verified records")
        return

    target = "rejected" if args.review_rejected else "unverified"
    queue = [
        (i, r)
        for i, r in enumerate(records)
        if r["status"] == target and (args.category is None or r["category"] == args.category)
    ]

    if not queue:
        print(
            f"nothing to review (status={target}"
            + (f", category={args.category}" if args.category else "")
            + ")"
        )
        export_verified(records)
        return

    print(f"{len(queue)} records to review. Progress saves after every decision.")

    await open_pool()
    decided = 0
    try:
        async with get_conn() as conn:
            for n, (idx, rec) in enumerate(queue, start=1):
                chunks = await fetch_chunks(conn, rec.get("source_chunk_ids", []))
                while True:
                    render(rec, chunks, n, len(queue))
                    key = input("\n> ").strip().lower()

                    if key == "y":
                        rec["status"] = "verified"
                        decided += 1
                        break
                    if key == "n":
                        rec["status"] = "rejected"
                        note = input("reason (optional): ").strip()
                        if note:
                            rec["notes"] = note
                        decided += 1
                        break
                    if key == "e":
                        rec["expected_answer"] = prompt_multiline(
                            "expected answer", rec["expected_answer"]
                        )
                        rec["status"] = "verified"
                        rec["notes"] = (rec.get("notes", "") + " [answer edited]").strip()
                        decided += 1
                        break
                    if key == "q":
                        rec["question"] = prompt_multiline("question", rec["question"])
                        rec["status"] = "verified"
                        rec["notes"] = (rec.get("notes", "") + " [question edited]").strip()
                        decided += 1
                        break
                    if key == "s":
                        break
                    if key == "x":
                        records[idx] = rec
                        save(records)
                        count = export_verified(records)
                        print(
                            f"\nsaved. {decided} decided this session, {count} verified in total."
                        )
                        return
                    print("  unrecognised key")

                records[idx] = rec
                save(records)
    finally:
        await close_pool()

    count = export_verified(records)
    print(f"\ndone. {decided} decided this session, {count} verified in total.")
    print(f"eval runner reads: {VERIFIED}")


if __name__ == "__main__":
    asyncio.run(main())
