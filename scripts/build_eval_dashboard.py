"""Generate a static eval dashboard from saved run results.

Reads eval/results/*.json and writes a self-contained HTML page. No build
step, no framework, data embedded as JSON. Regenerate after any eval run:

    python -m scripts.build_eval_dashboard
    python -m scripts.build_eval_dashboard --v0 <file> --v1 <file>

The page exists because an aggregate nobody can drill into is not evidence.
Every number here traces back to a specific run file and a specific answer.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "eval" / "results"
NOTES = ROOT / "eval" / "dashboard_notes.json"
OUT = ROOT / "eval" / "dashboard.html"

CATEGORIES = ["lookup", "table", "multihop", "unanswerable"]


def latest(pipeline: str) -> Path:
    files = sorted(RESULTS.glob(f"{pipeline}_*.json"))
    if not files:
        raise SystemExit(f"no results for {pipeline}")
    return files[-1]


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def tokens(run: dict) -> int:
    return sum(r["prompt_tokens"] + r["completion_tokens"] for r in run["results"])


def failures(run: dict) -> dict:
    bad = [r for r in run["results"] if not r["answer_correct"]]
    return {
        "total": len(bad),
        "missed_source": sum(1 for r in bad if r["source_retrieved"] is False),
        "retrieved_wrong": sum(1 for r in bad if r["source_retrieved"] is True),
        "no_source_label": sum(1 for r in bad if r["source_retrieved"] is None),
        "items": [
            {
                "category": r["category"],
                "question": r["question"],
                "expected": r["expected_answer"],
                "actual": r["actual_answer"],
                "reason": r["accuracy_reason"],
                "source_retrieved": r["source_retrieved"],
                "route": r.get("route"),
            }
            for r in bad
        ],
    }


def variance(
    pipeline: str, expected_n: int = 131, since: str = "20260902", limit: int = 6
) -> list[dict]:
    """Repeated full-suite runs of the current configuration.

    The spread is the noise floor: no delta smaller than it means anything.

    Two filters. n == expected_n drops category subsets and runs against
    other models. The date floor drops runs made before the harness metric
    fixes (src_hit comparing stale chunk ids, faithfulness penalising correct
    refusals) — those numbers came from a different instrument and mixing
    them in would inflate the apparent spread.
    """
    out = []
    for p in sorted(RESULTS.glob(f"{pipeline}_*.json")):
        stamp = p.stem.split("_", 1)[1]
        if stamp < since:
            continue
        try:
            o = load(p).get("summary", {}).get("overall") or {}
        except Exception:
            continue
        if o.get("n") == expected_n and o.get("accuracy") is not None:
            out.append({"run": p.stem, "n": o["n"], "accuracy": o["accuracy"]})
    return out[-limit:]


def build(v0_path: Path, v1_path: Path) -> dict:
    v0, v1 = load(v0_path), load(v1_path)
    notes = json.loads(NOTES.read_text()) if NOTES.exists() else {}
    return {
        "generated": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "v0": {
            "file": v0_path.name,
            "summary": v0["summary"],
            "tokens": tokens(v0),
            "failures": failures(v0),
        },
        "v1": {
            "file": v1_path.name,
            "summary": v1["summary"],
            "tokens": tokens(v1),
            "failures": failures(v1),
        },
        "variance": variance("v1"),
        "notes": notes,
        "categories": CATEGORIES,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v0")
    ap.add_argument("--v1")
    args = ap.parse_args()

    data = build(
        Path(args.v0) if args.v0 else latest("v0"),
        Path(args.v1) if args.v1 else latest("v1"),
    )
    template = (ROOT / "scripts" / "dashboard_template.html").read_text()
    OUT.write_text(template.replace("__DATA__", json.dumps(data)))
    print(f"wrote {OUT}  ({OUT.stat().st_size:,} bytes)")
    print(f"  v0: {data['v0']['file']}  acc={data['v0']['summary']['overall']['accuracy']:.3f}")
    print(f"  v1: {data['v1']['file']}  acc={data['v1']['summary']['overall']['accuracy']:.3f}")


if __name__ == "__main__":
    main()
