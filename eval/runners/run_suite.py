"""Run the full golden dataset against a pipeline and report scores.

This is the artefact the whole project is built around. Every claim about
accuracy — in a LinkedIn post, on a sales call, in CI — traces back to a run of
this script.

Usage:
    python -m eval.runners.run_suite --pipeline v0
    python -m eval.runners.run_suite --pipeline v0 --limit 20     # cheap trial
    python -m eval.runners.run_suite --pipeline v0 --category table
    python -m eval.runners.run_suite --compare                     # v0 vs v1
    python -m eval.runners.run_suite --pipeline v1 --fail-under 0.85   # for CI

Cost: each question costs one generation call plus up to four judge calls.
A full 150-question run is roughly 750 LLM calls. Use --limit while iterating.

Results are written to eval/results/<pipeline>_<timestamp>.json with per-question
detail, so a score can always be traced back to the specific answer that produced
it. An aggregate you cannot drill into is not evidence.
"""

import argparse
import asyncio
import json
import re
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.agents.router import route_and_answer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from eval.runners.metrics import score_one  # noqa: E402
from src.common.db import close_pool, get_conn, open_pool  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
GOLDEN = ROOT / "eval" / "golden" / "golden.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"

CATEGORIES = ["lookup", "table", "multihop", "unanswerable"]

# Concurrency. Each question fires several LLM calls; too many at once and you
# hit rate limits, too few and a 150-question run takes an hour.
CONCURRENCY = 2

# Gold source ids were labelled under v0 chunking. v1 re-chunked and reassigned
# ids from a disjoint range, so id equality can never match across pipelines —
# it silently reports 0.00. Compare chunk *content* instead.
GOLD_TEXTS: dict[int, str] = {}
OVERLAP_THRESHOLD = 0.5


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9_.\-/]+", s.lower()))


def _overlaps(gold: str, retrieved: str) -> bool:
    g = _tokens(gold)
    if not g:
        return False
    return len(g & _tokens(retrieved)) / len(g) >= OVERLAP_THRESHOLD


def load_golden(category: str | None, limit: int | None) -> list[dict]:
    if not GOLDEN.exists():
        raise SystemExit(f"{GOLDEN} not found — verify candidates first")
    records = [json.loads(x) for x in GOLDEN.read_text().splitlines() if x.strip()]
    if category:
        records = [r for r in records if r["category"] == category]
    if limit:
        records = records[:limit]
    if not records:
        raise SystemExit("no golden records matched")
    return records


# A blip in network connectivity mid-run should not silently drop a question
# from the suite — that skews accuracy by whatever the network happened to
# lose, and differently on every run (a prior run dropped 30/131 questions,
# all from one category, because a connection error partway through the run
# was treated the same as an out-of-scope question). Retry transient errors
# a few times with backoff before letting the question fail for real.
TRANSIENT_ERRORS = (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)


@retry(
    retry=retry_if_exception_type(TRANSIENT_ERRORS),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=1, min=1, max=20),
    reraise=True,
)
async def answer_one(sem: asyncio.Semaphore, golden: dict, pipeline: str) -> dict:
    """Retrieve, generate, and score one question.

    The DB connection is acquired and released inside the semaphore so it is not
    held across the slow LLM calls — otherwise the pool would be the bottleneck.
    Retried as a whole on transient network errors (see TRANSIENT_ERRORS above);
    a re-attempt just redoes the same idempotent work.
    """
    async with sem:
        started = time.perf_counter()

        # Retrieval happens inside route_and_answer now (the router picks
        # top_k per question type) — this used to call hybrid_search/
        # generate_answer directly, before the router existed.
        state = await route_and_answer(
            golden["question"],
            tenant_id=1,
            pipeline=pipeline,
            product=golden.get("product"),
            version=golden.get("version"),
        )
        answer = state["answer"]
        chunks = state.get("chunks", [])
        usage = state.get("usage", {})
        latency_ms = int((time.perf_counter() - started) * 1000)

        scores = await score_one(
            question=golden["question"],
            expected=golden["expected_answer"],
            answer=answer,
            contexts=[c["content"] for c in chunks],
            retrieved_ids=[c["chunk_id"] for c in chunks],
            category=golden["category"],
        )

        # Did retrieval return the chunk the question was written from? This is
        # a direct recall check that needs no LLM judgement, and it is often the
        # clearest explanation for why an answer was wrong.
        expected_ids = golden.get("source_chunk_ids") or []
        retrieved_ids = [c["chunk_id"] for c in chunks]
        if not expected_ids:
            source_retrieved = None
        elif any(i in retrieved_ids for i in expected_ids):
            source_retrieved = True  # same-pipeline fast path
        else:
            golds = [GOLD_TEXTS[i] for i in expected_ids if i in GOLD_TEXTS]
            source_retrieved = (
                any(_overlaps(g, c["content"]) for g in golds for c in chunks) if golds else None
            )

        return {
            "question": golden["question"],
            "category": golden["category"],
            "subcategory": golden.get("subcategory"),
            "product": golden.get("product"),
            "version": golden.get("version"),
            "expected_answer": golden["expected_answer"],
            "actual_answer": answer,
            "expected_chunk_ids": expected_ids,
            "retrieved_chunk_ids": retrieved_ids,
            "source_retrieved": source_retrieved,
            "latency_ms": latency_ms,
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            **scores,
            "route": state.get("route"),
        }


def mean(values: list) -> float | None:
    """Ignores None. A metric that does not apply to a question (faithfulness on
    a refusal, precision on an unanswerable) must not be counted as zero — that
    would penalise correct behaviour."""
    vals = [v for v in values if v is not None]
    return sum(vals) / len(vals) if vals else None


def fmt(value, width: int = 8) -> str:
    if value is None:
        return "n/a".rjust(width)
    if isinstance(value, float):
        return f"{value:.2f}".rjust(width)
    return str(value).rjust(width)


def aggregate(rows: list[dict]) -> dict:
    return {
        "n": len(rows),
        "accuracy": mean([r["answer_correct"] for r in rows]),
        "faithfulness": mean([r["faithfulness"] for r in rows]),
        "precision": mean([r["context_precision"] for r in rows]),
        "recall": mean([r["context_recall"] for r in rows]),
        "citation": mean([r["citation_accuracy"] for r in rows]),
        "refusal": mean([r["refusal_correct"] for r in rows]),
        "source_hit": mean([r["source_retrieved"] for r in rows]),
        "p95_latency": sorted(r["latency_ms"] for r in rows)[int(len(rows) * 0.95) - 1]
        if rows
        else None,
    }


def print_report(results: list[dict], pipeline: str, elapsed: float) -> dict:
    header = (
        f"{'category':<14}{'n':>5}{'acc':>8}{'faith':>8}{'prec':>8}"
        f"{'recall':>8}{'cite':>8}{'refuse':>8}{'src_hit':>9}"
    )
    print("\n" + "=" * len(header))
    print(f"pipeline: {pipeline}   questions: {len(results)}   elapsed: {elapsed:.0f}s")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    summary = {}
    for cat in CATEGORIES:
        rows = [r for r in results if r["category"] == cat]
        if not rows:
            continue
        agg = aggregate(rows)
        summary[cat] = agg
        print(
            f"{cat:<14}{agg['n']:>5}{fmt(agg['accuracy'])}{fmt(agg['faithfulness'])}"
            f"{fmt(agg['precision'])}{fmt(agg['recall'])}{fmt(agg['citation'])}"
            f"{fmt(agg['refusal'])}{fmt(agg['source_hit'], 9)}"
        )

    print("-" * len(header))
    overall = aggregate(results)
    summary["overall"] = overall
    print(
        f"{'OVERALL':<14}{overall['n']:>5}{fmt(overall['accuracy'])}"
        f"{fmt(overall['faithfulness'])}{fmt(overall['precision'])}"
        f"{fmt(overall['recall'])}{fmt(overall['citation'])}"
        f"{fmt(overall['refusal'])}{fmt(overall['source_hit'], 9)}"
    )

    tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in results)
    print(f"\np95 latency: {overall['p95_latency']}ms   generation tokens: {tokens:,}")

    # Failures are more informative than the aggregate. Surface the worst.
    failures = [r for r in results if not r["answer_correct"]]
    if failures:
        print(f"\n{len(failures)} failures. Most common cause:")
        missed_source = [r for r in failures if r["source_retrieved"] is False]
        print(f"  source chunk not retrieved: {len(missed_source)}/{len(failures)}")
        print("\nfirst five:")
        for r in failures[:5]:
            flag = "MISSED SOURCE" if r["source_retrieved"] is False else "retrieved ok"
            print(f"  [{flag}] {r['question'][:70]}")
            print(f"      {r['accuracy_reason'][:90]}")

    return summary


async def load_gold_texts(golden: list[dict]) -> None:
    """Gold source ids were labelled under v0 chunking. v1 re-chunked and
    reassigned ids from a disjoint range, so id equality never matches across
    pipelines — src_hit silently reported 0.00. Preload the texts so retrieval
    can be scored by content instead."""
    ids = sorted({i for g in golden for i in (g.get("source_chunk_ids") or [])})
    if not ids:
        return
    async with get_conn() as conn:
        cur = await conn.execute("SELECT id, content FROM chunks WHERE id = ANY(%s)", (ids,))
        rows = await cur.fetchall()
    GOLD_TEXTS.update({r[0]: r[1] for r in rows})
    print(f"loaded {len(GOLD_TEXTS)}/{len(ids)} gold chunk texts")


async def run(
    pipeline: str, category: str | None, limit: int | None
) -> tuple[list[dict], dict, float]:
    golden = load_golden(category, limit)
    print(f"running {len(golden)} questions against {pipeline} (concurrency {CONCURRENCY})...")

    started = time.perf_counter()
    sem = asyncio.Semaphore(CONCURRENCY)
    await open_pool()
    try:
        await load_gold_texts(golden)
        results = await asyncio.gather(
            *(answer_one(sem, g, pipeline) for g in golden),
            return_exceptions=True,
        )
        failed = [(g, r) for g, r in zip(golden, results, strict=True) if isinstance(r, Exception)]
        results = [r for r in results if not isinstance(r, Exception)]
        if failed:
            print(f"warning: {len(failed)} questions errored after retries and were skipped")
            for g, exc in failed:
                print(f"  [{g['category']}] {g['question'][:70]}")
                print(f"      {type(exc).__name__}: {exc}")

    finally:
        await close_pool()
    elapsed = time.perf_counter() - started

    summary = print_report(list(results), pipeline, elapsed)
    return list(results), summary, elapsed


def save(results: list[dict], summary: dict, pipeline: str, elapsed: float) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{pipeline}_{stamp}.json"
    path.write_text(
        json.dumps(
            {
                "pipeline": pipeline,
                "timestamp": stamp,
                "elapsed_seconds": round(elapsed, 1),
                "summary": summary,
                "results": results,
            },
            indent=2,
        )
    )
    return path


def print_comparison(s0: dict, s1: dict) -> None:
    print("\n" + "=" * 60)
    print("v0 vs v1")
    print("=" * 60)
    print(f"{'metric':<16}{'v0':>10}{'v1':>10}{'delta':>10}")
    print("-" * 60)
    for key in [
        "accuracy",
        "faithfulness",
        "precision",
        "recall",
        "citation",
        "refusal",
        "source_hit",
    ]:
        a, b = s0["overall"].get(key), s1["overall"].get(key)
        if a is None or b is None:
            continue
        delta = b - a
        print(f"{key:<16}{a:>10.2f}{b:>10.2f}{delta:>+10.2f}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pipeline", default="v0", choices=["v0", "v1"])
    parser.add_argument("--category", choices=CATEGORIES)
    parser.add_argument("--limit", type=int, help="first N questions only")
    parser.add_argument(
        "--compare", action="store_true", help="run both pipelines and show the delta"
    )
    parser.add_argument(
        "--fail-under", type=float, help="exit 1 if overall accuracy is below this (for CI)"
    )
    args = parser.parse_args()

    if args.compare:
        r0, s0, e0 = await run("v0", args.category, args.limit)
        save(r0, s0, "v0", e0)
        r1, s1, e1 = await run("v1", args.category, args.limit)
        save(r1, s1, "v1", e1)
        print_comparison(s0, s1)
        return

    results, summary, elapsed = await run(args.pipeline, args.category, args.limit)
    path = save(results, summary, args.pipeline, elapsed)
    print(f"\nsaved: {path}")

    if args.fail_under is not None:
        acc = summary["overall"]["accuracy"] or 0.0
        if acc < args.fail_under:
            print(f"\nFAIL: accuracy {acc:.3f} below threshold {args.fail_under}")
            sys.exit(1)
        print(f"\nPASS: accuracy {acc:.3f} >= {args.fail_under}")


if __name__ == "__main__":
    asyncio.run(main())
