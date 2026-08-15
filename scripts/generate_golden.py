"""Generate candidate golden-dataset questions from the corpus.

Design principle: every generated question carries the chunk id it came from.
That turns verification from "is this true about PostgreSQL?" into "does this
chunk actually say this?" — a five-second check instead of a research task.

Nothing this script produces is ground truth. Everything is a CANDIDATE with
status="unverified". You promote records to verified by reading them against
their source chunk. Skipping that step means measuring your system against an
LLM's reading of the docs rather than against the docs.

Usage:
    python scripts/generate_golden.py --count 60 --category lookup
    python scripts/generate_golden.py --count 30 --category table
    python scripts/generate_golden.py --count 20 --category multihop
    python scripts/generate_golden.py --stats

Output: eval/golden/candidates.jsonl (append-only, deduped by question text)
"""

import argparse
import asyncio
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import AsyncOpenAI  # noqa: E402

from src.common.db import close_pool, get_conn, open_pool  # noqa: E402
from src.common.settings import settings  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent.parent / "eval" / "golden" / "candidates.jsonl"

# Target mix. Deliberately balanced across products so the headline number is not
# dominated by whichever corpus happens to be easier.
TARGET_MIX = {
    "lookup": 60,  # 40% — single fact in one chunk
    "multihop": 38,  # 25% — needs two or more chunks
    "table": 30,  # 20% — value lives in a table or parameter list
    "unanswerable": 22,  # 15% — correct answer is a refusal (written by hand)
}

PROMPTS = {
    "lookup": """You are building an evaluation dataset for a documentation Q&A system.

From the passage below, write ONE question whose complete answer is contained in
this passage alone.

Rules:
- The question must be answerable ONLY from this passage. No outside knowledge.
- Ask about a specific fact: a default value, a behaviour, a constraint, a definition.
- Do NOT ask vague questions ("what does this section describe?").
- Do NOT reference "the passage" or "the context" in the question.
- The answer must be short and factual — one or two sentences.
- If the passage is an index page, a table of contents, or otherwise contains no
  substantive fact, return exactly: SKIP

Return JSON only, no markdown fences:
{"question": "...", "answer": "..."}""",
    "table": """You are building an evaluation dataset for a documentation Q&A system.

From the passage below, write ONE question whose answer is a specific value from a
table, parameter list, or configuration reference.

Rules:
- The answer must be a concrete value: a number, a size, a boolean, an enum, a unit.
- Prefer questions of the form "What is the default value of X?" or
  "What is the maximum allowed Y?"
- The value must appear verbatim in the passage.
- Do NOT reference "the passage" or "the context" in the question.
- If the passage contains no tabular or parameter-style value, return exactly: SKIP

Return JSON only, no markdown fences:
{"question": "...", "answer": "..."}""",
    "multihop": """You are building an evaluation dataset for a documentation Q&A system.

Below are TWO passages from the same product documentation. Write ONE question that
requires information from BOTH passages to answer completely.

Rules:
- Answering from only one passage must be incomplete or misleading.
- Do NOT reference "the passages" or "the context" in the question.
- The answer should synthesise both, in two or three sentences.
- If the two passages are unrelated and no sensible combined question exists,
  return exactly: SKIP

Return JSON only, no markdown fences:
{"question": "...", "answer": "..."}""",
}


def client() -> AsyncOpenAI:
    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY not set")
    return AsyncOpenAI(api_key=settings.openai_api_key)


async def sample_chunks(conn, n: int, min_tokens: int = 120) -> list[dict]:
    """Pull random substantive chunks, balanced across product/version.

    Short chunks are excluded: page headers, index fragments, and orphaned
    sentences produce useless questions and waste judge tokens.
    """
    cur = await conn.execute(
        """
        SELECT id, content, product, version, page_number
        FROM (
            SELECT id, content, product, version, page_number,
                   ROW_NUMBER() OVER (PARTITION BY product, version ORDER BY random()) AS rn
            FROM chunks
            WHERE pipeline = 'v0'
              AND length(content) > %s
              AND content NOT LIKE '%%configuration parameter,%%'
        ) ranked
        WHERE rn <= %s
        """,
        (min_tokens * 4, max(1, n // 4 + 5)),
    )
    rows = await cur.fetchall()
    random.shuffle(rows)
    return [
        {"chunk_id": r[0], "content": r[1], "product": r[2], "version": r[3], "page_number": r[4]}
        for r in rows[:n]
    ]


def _parse(raw: str) -> dict | None:
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    if raw == "SKIP" or raw.startswith("SKIP"):
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not data.get("question") or not data.get("answer"):
        return None
    return data


async def generate_one(
    oa: AsyncOpenAI, category: str, chunks: list[dict], model: str = "gpt-4o-mini"
) -> dict | None:
    if category == "multihop":
        passage = f"PASSAGE A:\n{chunks[0]['content']}\n\nPASSAGE B:\n{chunks[1]['content']}"
        source_ids = [c["chunk_id"] for c in chunks[:2]]
    else:
        passage = chunks[0]["content"]
        source_ids = [chunks[0]["chunk_id"]]

    resp = await oa.chat.completions.create(
        model=model,
        temperature=0,
        messages=[
            {"role": "system", "content": PROMPTS[category]},
            {"role": "user", "content": passage},
        ],
    )
    data = _parse(resp.choices[0].message.content)
    if data is None:
        return None

    return {
        "question": data["question"].strip(),
        "expected_answer": data["answer"].strip(),
        "category": category,
        "source_chunk_ids": source_ids,
        "product": chunks[0]["product"],
        "version": chunks[0]["version"],
        "page_number": chunks[0].get("page_number"),
        "status": "unverified",
        "notes": "",
    }


def existing_questions() -> set[str]:
    if not OUT_PATH.exists():
        return set()
    seen = set()
    with OUT_PATH.open() as f:
        for line in f:
            if line.strip():
                seen.add(json.loads(line)["question"].lower())
    return seen


def show_stats() -> None:
    if not OUT_PATH.exists():
        print("no candidates yet")
        return
    records = [json.loads(x) for x in OUT_PATH.read_text().splitlines() if x.strip()]
    by_cat: dict[str, int] = {}
    by_status: dict[str, int] = {}
    by_source: dict[str, int] = {}
    for r in records:
        by_cat[r["category"]] = by_cat.get(r["category"], 0) + 1
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
        key = f"{r['product']} {r['version']}"
        by_source[key] = by_source.get(key, 0) + 1

    print(f"total: {len(records)}\n")
    print("by category (target in brackets):")
    for cat, target in TARGET_MIX.items():
        print(f"  {cat:<14} {by_cat.get(cat, 0):>3} / {target}")
    print("\nby status:")
    for k, v in sorted(by_status.items()):
        print(f"  {k:<14} {v:>3}")
    print("\nby source:")
    for k, v in sorted(by_source.items()):
        print(f"  {k:<20} {v:>3}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--category", choices=["lookup", "table", "multihop"], default="lookup")
    parser.add_argument("--stats", action="store_true", help="show current coverage and exit")
    parser.add_argument(
        "--model", default="gpt-4o-mini", help="generator model; gpt-4o produces better questions"
    )
    args = parser.parse_args()

    if args.stats:
        show_stats()
        return

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    seen = existing_questions()
    oa = client()

    await open_pool()
    written = 0
    skipped = 0
    try:
        async with get_conn() as conn:
            # Over-sample: some chunks yield SKIP, some produce duplicates.
            need = args.count * 3 if args.category != "multihop" else args.count * 4
            pool = await sample_chunks(conn, need)

        step = 2 if args.category == "multihop" else 1
        with OUT_PATH.open("a") as out:
            for i in range(0, len(pool) - step + 1, step):
                if written >= args.count:
                    break
                rec = await generate_one(oa, args.category, pool[i : i + step], args.model)
                if rec is None:
                    skipped += 1
                    continue
                if rec["question"].lower() in seen:
                    skipped += 1
                    continue
                seen.add(rec["question"].lower())
                out.write(json.dumps(rec) + "\n")
                written += 1
                print(f"  [{written}/{args.count}] {rec['question'][:80]}")
    finally:
        await close_pool()

    print(f"\nwrote {written}, skipped {skipped} → {OUT_PATH}")
    print(
        "All records are status=unverified. Verify each against its source chunk "
        "before using them as ground truth."
    )


if __name__ == "__main__":
    asyncio.run(main())
