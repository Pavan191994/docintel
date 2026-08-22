"""Regenerate the multihop category with genuinely multi-hop questions.

The original multihop set paired two RANDOM chunks from anywhere in the corpus
and asked an LLM to write a question spanning both. That produced incoherent
questions welding unrelated topics together — "how can you list database roles
and verify that nginx is running", "how does the shoelace rule system handle
data updates and logging". No retrieval system can answer those, because nobody
would ask them. The category scored 0.47 and dragged the headline number down
about 10 points.

This pairs chunks that are genuinely related but distinct: same document,
different section, within a few chunks of each other. Then it validates each
candidate by checking whether either passage ALONE answers the question — if so,
the question is not multi-hop and gets rejected.

Usage:
    python scripts/regen_multihop.py --count 20
    python scripts/regen_multihop.py --count 20 --dry-run   # generate, do not write

Writes to eval/golden/candidates.jsonl with status=unverified. Existing multihop
records are marked status=retired rather than deleted, so the change is auditable.
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from openai import AsyncOpenAI  # noqa: E402

from src.common.db import close_pool, get_conn, open_pool  # noqa: E402
from src.common.settings import settings  # noqa: E402

CANDIDATES = Path(__file__).resolve().parent.parent / "eval" / "golden" / "candidates.jsonl"

GEN_MODEL = "gpt-4o"  # stronger model: question quality is the whole point here
VALIDATE_MODEL = "gpt-4o-mini"  # cheap, and the validation task is simple

GENERATE_PROMPT = """You are building an evaluation dataset for a documentation
Q&A system. Below are two passages from the SAME document, under different
section headings.

Write ONE question that requires information from BOTH passages to answer
completely.

Rules:
- The question must be one a real user of this documentation would plausibly ask.
- It must read as a single coherent question, not two unrelated questions joined
  by "and".
- Answering from only one passage must be incomplete, not merely shorter.
- Do NOT reference "the passages", "the context", or "the document".
- The answer should be two or three sentences synthesising both.
- If the two passages are not related closely enough to support a sensible
  combined question, return exactly: SKIP

Return JSON only, no markdown fences:
{"question": "...", "answer": "..."}"""

VALIDATE_PROMPT = """Decide whether a single passage fully answers a question.

"Fully" means a reader with only this passage could give the complete answer,
not a partial one.

Return JSON only: {"fully_answered": true|false}"""


def client() -> AsyncOpenAI:
    if not settings.openai_api_key:
        raise SystemExit("OPENAI_API_KEY not set")
    return AsyncOpenAI(api_key=settings.openai_api_key)


def _parse(raw: str) -> dict | None:
    raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    if raw.startswith("SKIP"):
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return None


async def sample_pairs(conn, n: int) -> list[dict]:
    """Pair chunks that are related but distinct.

    Same document keeps the subject coherent. Different section_path ensures the
    two passages cover different facets. The chunk_index window keeps them near
    each other in the document, so they are contextually connected rather than
    merely co-located in a 3,000-page manual.
    """
    cur = await conn.execute(
        """
        SELECT a.id, a.content, a.section_path,
               b.id, b.content, b.section_path,
               a.product, a.version
        FROM chunks a
        JOIN chunks b
          ON a.document_id = b.document_id
         AND a.section_path IS DISTINCT FROM b.section_path
         AND b.chunk_index BETWEEN a.chunk_index + 1 AND a.chunk_index + 8
        WHERE a.pipeline = 'v1'
          AND length(a.content) > 400
          AND length(b.content) > 400
          AND a.section_path IS NOT NULL
          AND a.section_path NOT LIKE %s
          AND b.section_path NOT LIKE %s
        ORDER BY random()
        LIMIT %s
        """,
        ("%<%", "%<%", n),
    )
    rows = await cur.fetchall()
    return [
        {
            "id_a": r[0],
            "text_a": r[1],
            "sec_a": r[2],
            "id_b": r[3],
            "text_b": r[4],
            "sec_b": r[5],
            "product": r[6],
            "version": r[7],
        }
        for r in rows
    ]


async def generate(oa: AsyncOpenAI, pair: dict) -> dict | None:
    passages = (
        f"PASSAGE A (section: {pair['sec_a']}):\n{pair['text_a']}\n\n"
        f"PASSAGE B (section: {pair['sec_b']}):\n{pair['text_b']}"
    )
    resp = await oa.chat.completions.create(
        model=GEN_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": GENERATE_PROMPT},
            {"role": "user", "content": passages},
        ],
    )
    data = _parse(resp.choices[0].message.content)
    if not data or not data.get("question") or not data.get("answer"):
        return None
    return data


async def is_fully_answered(oa: AsyncOpenAI, question: str, passage: str) -> bool:
    resp = await oa.chat.completions.create(
        model=VALIDATE_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": VALIDATE_PROMPT},
            {"role": "user", "content": f"QUESTION: {question}\n\nPASSAGE:\n{passage}"},
        ],
    )
    data = _parse(resp.choices[0].message.content) or {}
    return bool(data.get("fully_answered"))


async def validate(oa: AsyncOpenAI, question: str, pair: dict) -> bool:
    """A genuine multi-hop question is answerable from NEITHER passage alone."""
    a, b = await asyncio.gather(
        is_fully_answered(oa, question, pair["text_a"]),
        is_fully_answered(oa, question, pair["text_b"]),
    )
    return not a and not b


def retire_existing() -> int:
    """Mark old multihop records retired rather than deleting them, so the
    dataset change stays auditable."""
    records = [json.loads(x) for x in CANDIDATES.read_text().splitlines() if x.strip()]
    n = 0
    for r in records:
        if r["category"] == "multihop" and r["status"] != "retired":
            r["status"] = "retired"
            r["notes"] = (
                r.get("notes", "") + " [retired: random pairing produced incoherent questions]"
            ).strip()
            n += 1
    CANDIDATES.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return n


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    oa = client()
    await open_pool()

    accepted: list[dict] = []
    rejected = skipped = 0

    try:
        async with get_conn() as conn:
            # Over-sample: SKIPs and validation rejections are both common.
            pairs = await sample_pairs(conn, args.count * 5)

        for pair in pairs:
            if len(accepted) >= args.count:
                break

            data = await generate(oa, pair)
            if data is None:
                skipped += 1
                continue

            if not await validate(oa, data["question"], pair):
                rejected += 1
                print(f"  reject (single passage suffices): {data['question'][:70]}")
                continue

            accepted.append(
                {
                    "question": data["question"].strip(),
                    "expected_answer": data["answer"].strip(),
                    "category": "multihop",
                    "source_chunk_ids": [pair["id_a"], pair["id_b"]],
                    "product": pair["product"],
                    "version": pair["version"],
                    "page_number": None,
                    "status": "unverified",
                    "notes": f"sections: {pair['sec_a']} + {pair['sec_b']}",
                }
            )
            print(f"  [{len(accepted)}/{args.count}] {data['question'][:75]}")
    finally:
        await close_pool()

    print(
        f"\naccepted {len(accepted)}, rejected {rejected} (not multi-hop), "
        f"skipped {skipped} (unrelated passages)"
    )

    if args.dry_run:
        print("dry run — nothing written")
        return

    retired = retire_existing()
    with CANDIDATES.open("a") as out:
        for rec in accepted:
            out.write(json.dumps(rec) + "\n")

    print(f"retired {retired} old multihop records")
    print(f"wrote {len(accepted)} new candidates -> {CANDIDATES}")
    print("\nNext: python scripts/verify_golden.py --category multihop")


if __name__ == "__main__":
    asyncio.run(main())
