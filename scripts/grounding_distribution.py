"""Measure the grounding-score distribution before choosing a threshold.

The guardrail question is not "does a grounding check work" — it is "do
hallucinated answers score low enough to separate from correct ones". If the two
distributions overlap, no threshold exists that catches hallucinations without
refusing correct answers, and the guardrail would make accuracy worse.

This runs the check across the whole golden set and prints the distribution by
outcome, so the threshold comes from the data rather than a guess.

Usage:
    python scripts/grounding_distribution.py
    python scripts/grounding_distribution.py --limit 40   # cheaper trial
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.config import get_pipeline  # noqa: E402
from src.common.db import close_pool, get_conn, open_pool  # noqa: E402
from src.generation.answer import generate_answer  # noqa: E402
from src.guardrails.grounding import grounding_score  # noqa: E402
from src.retrieval.dense import dense_search  # noqa: E402
from src.retrieval.hybrid import hybrid_search  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "eval" / "golden" / "golden.jsonl"

# The three documented hallucinations. If a threshold works, these must fall
# below it while correct answers stay above.
HALLUCINATION_MARKERS = (
    "What fields are available on the PodSecurityPolicy spec?",
    "What is the v1beta1 kubelet credential provider config format?",
    "What is the apiVersion for a v1beta1 Ingress resource?",
)

CONCURRENCY = 2


async def score_one(sem, golden: dict, pipeline: str) -> dict:
    async with sem:
        cfg = get_pipeline(pipeline)
        search = hybrid_search if cfg.retrieval == "hybrid" else dense_search

        async with get_conn() as conn:
            chunks = await search(
                conn,
                golden["question"],
                tenant_id=1,
                pipeline=pipeline,
                top_k=15,
                product=golden.get("product"),
                version=golden.get("version"),
            )

        answer, _ = await generate_answer(golden["question"], chunks)
        score, unsupported = await grounding_score(answer, [c["content"] for c in chunks])

        return {
            "question": golden["question"],
            "category": golden["category"],
            "answer": answer,
            "grounding": score,
            "unsupported": unsupported,
            "is_known_hallucination": golden["question"] in HALLUCINATION_MARKERS,
        }


def histogram(label: str, scores: list[float]) -> None:
    scores = [s for s in scores if s is not None]
    if not scores:
        print(f"{label:<28} no scores")
        return
    buckets = [0] * 5
    for s in scores:
        buckets[min(int(s * 5), 4)] += 1
    bar = " ".join(f"{b:>3}" for b in buckets)
    print(
        f"{label:<28} n={len(scores):<4} "
        f"min={min(scores):.2f} mean={sum(scores) / len(scores):.2f}   [{bar}]"
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", default="v1")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    golden = [json.loads(x) for x in GOLDEN.read_text().splitlines() if x.strip()]
    if args.limit:
        golden = golden[: args.limit]

    print(f"scoring {len(golden)} answers for grounding...\n")

    sem = asyncio.Semaphore(CONCURRENCY)
    await open_pool()
    try:
        results = await asyncio.gather(
            *(score_one(sem, g, args.pipeline) for g in golden),
            return_exceptions=True,
        )
    finally:
        await close_pool()

    errors = [r for r in results if isinstance(r, Exception)]
    results = [r for r in results if not isinstance(r, Exception)]
    if errors:
        print(f"warning: {len(errors)} errored\n")

    # Buckets: refusals score None (no claims to check) and are excluded.
    print("grounding score distribution  [0-.2 .2-.4 .4-.6 .6-.8 .8-1]\n")
    histogram("all answers", [r["grounding"] for r in results])
    for cat in ["lookup", "table", "multihop", "unanswerable"]:
        histogram(cat, [r["grounding"] for r in results if r["category"] == cat])

    print()
    known = [r for r in results if r["is_known_hallucination"]]
    print(f"known hallucinations ({len(known)} found):")
    for r in known:
        print(f"  grounding={r['grounding']}  {r['question'][:65]}")
        for claim in (r["unsupported"] or [])[:2]:
            print(f"      unsupported: {claim[:80]}")

    # The decisive comparison: do hallucinations sit below correct answers?
    correct_ish = [
        r["grounding"]
        for r in results
        if not r["is_known_hallucination"] and r["grounding"] is not None
    ]
    hallu = [r["grounding"] for r in known if r["grounding"] is not None]

    print()
    if hallu and correct_ish:
        print(f"hallucination scores: {sorted(hallu)}")
        below = sorted(correct_ish)[: max(1, len(correct_ish) // 20)]
        print(f"bottom 5% of other answers: {[round(s, 2) for s in below]}")
        print()
        if max(hallu) < min(correct_ish):
            print(
                "SEPARABLE — a threshold between them catches hallucinations "
                "with no false positives."
            )
        else:
            overlap = sum(1 for s in correct_ish if s <= max(hallu))
            print(
                f"OVERLAPPING — {overlap} correct answers score at or below the "
                f"worst hallucination. A threshold there would refuse them too."
            )

    out = ROOT / "eval" / "results" / "grounding_distribution.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    asyncio.run(main())
