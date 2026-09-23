"""Measure router classification accuracy against the golden dataset.

Every golden question carries its true category, so router accuracy is directly
measurable — separately from whether the system answers correctly. That
separation matters: a wrong answer might be a misroute or a retrieval failure,
and those need different fixes. Without this you would be guessing which.

The sql route has no golden questions yet, so it cannot be scored here. Its
recall is measurable only in reverse: how many non-sql questions get wrongly
routed to it, which this does catch.

Usage:
    python scripts/router_accuracy.py
    python scripts/router_accuracy.py --limit 40
"""

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agents.router import classify, keyword_route  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "eval" / "golden" / "golden.jsonl"

# Golden categories map onto routes, except unanswerable — those span every
# question shape and are defined by what is absent from the corpus, not by
# how they should be retrieved. Excluded rather than scored against a route
# they do not have.
CATEGORY_TO_ROUTE = {
    "lookup": "simple",
    "table": "simple",  # collapsed — see ROUTES in router.py
    "multihop": "multihop",
}

CONCURRENCY = 4


async def classify_one(sem, record: dict) -> dict:
    async with sem:
        route, _ = await classify(record["question"])
        return {
            "question": record["question"],
            "expected": CATEGORY_TO_ROUTE[record["category"]],
            "actual": route,
            "by_keyword": keyword_route(record["question"]) is not None,
        }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    records = [json.loads(x) for x in GOLDEN.read_text().splitlines() if x.strip()]
    records = [r for r in records if r["category"] in CATEGORY_TO_ROUTE]
    if args.limit:
        records = records[: args.limit]

    print(f"classifying {len(records)} questions (unanswerable excluded — no natural route)\n")

    sem = asyncio.Semaphore(CONCURRENCY)
    results = await asyncio.gather(*(classify_one(sem, r) for r in records))

    correct = sum(1 for r in results if r["expected"] == r["actual"])
    by_keyword = sum(1 for r in results if r["by_keyword"])

    print(f"overall: {correct}/{len(results)} = {correct / len(results):.2f}")
    print(f"resolved by keyword (no LLM call): {by_keyword}/{len(results)}\n")

    # Per-expected-route accuracy. A route that is never predicted is worse
    # than one that is sometimes wrong — it means that path is dead.
    print(f"{'expected':<12}{'n':>5}{'correct':>9}{'acc':>7}   predicted as")
    print("-" * 62)
    for expected in ["simple", "table", "multihop"]:
        rows = [r for r in results if r["expected"] == expected]
        if not rows:
            continue
        ok = sum(1 for r in rows if r["actual"] == expected)
        preds = Counter(r["actual"] for r in rows)
        spread = ", ".join(f"{k}:{v}" for k, v in preds.most_common())
        print(f"{expected:<12}{len(rows):>5}{ok:>9}{ok / len(rows):>7.2f}   {spread}")

    wrong_sql = [r for r in results if r["actual"] == "sql"]
    if wrong_sql:
        print(
            f"\n{len(wrong_sql)} questions wrongly routed to sql "
            f"(no feature-gate data will answer these):"
        )
        for r in wrong_sql[:5]:
            print(f"  [{r['expected']}] {r['question'][:70]}")

    print("\nmisroutes:")
    for r in results:
        if r["expected"] != r["actual"]:
            src = "kw" if r["by_keyword"] else "llm"
            print(f"  {r['expected']} -> {r['actual']} ({src})  {r['question'][:60]}")


if __name__ == "__main__":
    asyncio.run(main())
