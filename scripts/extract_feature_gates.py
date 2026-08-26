"""Extract Kubernetes feature gates into a structured table.

This exists to give the router a genuinely different retrieval path. Aggregate
questions — "how many gates reached stable in 1.29", "which were beta in 1.24
and stable by 1.31" — are ones RAG answers badly and SQL answers trivially. If
the router works, it sends those here instead of to vector search.

Two source formats, because Kubernetes restructured the page between releases:

  1.24  a single feature-gates.md with a markdown table, 495 rows
  1.31  ~300 individual files, one per gate, with structured YAML frontmatter

The 1.31 format is cleaner but uses different vocabulary — "stable" where 1.24
says "GA". Both are normalised on the way in, or cross-version queries would
silently miss half their matches.

Usage:
    python scripts/extract_feature_gates.py
    python scripts/extract_feature_gates.py --dry-run
"""

import argparse
import asyncio
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.common.db import close_pool, get_conn, open_pool  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "kubernetes"

# 1.24 table rows: | `APIListChunking` | `true` | Beta | 1.9 | |
# The Until column is frequently empty for gates still in that stage, so it is
# optional here — requiring a value there was why the first attempt matched zero
# rows out of 495.
TABLE_ROW = re.compile(
    r"^\|\s*`?([A-Za-z][\w]*)`?\s*\|"
    r"\s*`?(true|false|-)`?\s*\|"  # default may be '-' on deprecated gates
    r"\s*(Alpha|Beta|GA|Deprecated|Stable)\s*\|"
    r"\s*([\d.]+)\s*\|"
    r"\s*([\d.]*|-)\s*\|",  # '-' means still current
    re.IGNORECASE | re.MULTILINE,
)

FRONTMATTER = re.compile(r"\A---\s*\n(.*?)\n---", re.DOTALL)

# 1.24 says GA, 1.31 says stable. Same thing. Left unnormalised, a query for
# stage='stable' silently returns only 1.31 rows.
STAGE_MAP = {
    "ga": "stable",
    "stable": "stable",
    "alpha": "alpha",
    "beta": "beta",
    "deprecated": "deprecated",
}


def normalise_stage(raw: str) -> str:
    return STAGE_MAP.get(raw.strip().strip("\"'").lower(), raw.strip().strip("\"'").lower())


def parse_bool(raw: str) -> bool | None:
    v = raw.strip().strip("\"'").lower()
    return {"true": True, "false": False}.get(v)  # '-' falls through to None


def clean(raw: str) -> str:
    """Frontmatter values carry trailing whitespace in these files."""
    return raw.strip().strip("\"'").strip()


def extract_1_24() -> list[dict]:
    """Parse the consolidated markdown table."""
    path = (
        RAW
        / "k8s-1.24"
        / "content"
        / "en"
        / "docs"
        / "reference"
        / "command-line-tools-reference"
        / "feature-gates.md"
    )
    if not path.exists():
        print(f"  missing: {path}")
        return []

    rows = []
    for m in TABLE_ROW.finditer(path.read_text(errors="ignore")):
        name, default, stage, since, until = m.groups()
        rows.append(
            {
                "name": name.strip(),
                "stage": normalise_stage(stage),
                "default_value": parse_bool(default),
                "from_version": since.strip(),
                "to_version": (until.strip() if until.strip() not in ("", "-") else None),
                "doc_version": "1.24",
            }
        )
    return rows


def extract_1_31() -> list[dict]:
    """Parse per-gate YAML frontmatter.

    Deliberately a shallow line parser rather than a YAML dependency: the
    structure is a fixed two-level list and full YAML parsing over 300 files
    buys nothing here.
    """
    base = (
        RAW
        / "k8s-1.31"
        / "content"
        / "en"
        / "docs"
        / "reference"
        / "command-line-tools-reference"
        / "feature-gates"
    )
    if not base.is_dir():
        print(f"  missing: {base}")
        return []

    rows = []
    for path in sorted(base.glob("*.md")):
        if path.name == "index.md":
            continue

        match = FRONTMATTER.match(path.read_text(errors="ignore"))
        if not match:
            continue

        name = None
        current: dict = {}
        in_stages = False

        for line in match.group(1).splitlines():
            stripped = line.strip()

            if stripped.startswith("title:"):
                name = clean(stripped.split(":", 1)[1])
            elif stripped.startswith("stages:"):
                in_stages = True
            elif in_stages and stripped.startswith("- stage:"):
                # A new stage entry closes the previous one.
                if current:
                    rows.append({**current, "name": name, "doc_version": "1.31"})
                current = {"stage": normalise_stage(stripped.split(":", 1)[1])}
            elif in_stages and stripped.startswith("defaultValue:"):
                current["default_value"] = parse_bool(stripped.split(":", 1)[1])
            elif in_stages and stripped.startswith("fromVersion:"):
                current["from_version"] = clean(stripped.split(":", 1)[1])
            elif in_stages and stripped.startswith("toVersion:"):
                current["to_version"] = clean(stripped.split(":", 1)[1]) or None

        if current and name:
            rows.append({**current, "name": name, "doc_version": "1.31"})

    # A stage entry with no fromVersion is malformed; drop it rather than
    # inserting a row that breaks version-range queries.
    return [r for r in rows if r.get("from_version")]


async def load(rows: list[dict]) -> int:
    await open_pool()
    inserted = 0
    try:
        async with get_conn() as conn:
            await conn.execute("DELETE FROM feature_gates")
            for r in rows:
                await conn.execute(
                    """
                    INSERT INTO feature_gates
                        (name, stage, default_value, from_version, to_version,
                         doc_version)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (name, stage, from_version, doc_version) DO NOTHING
                    """,
                    (
                        r["name"],
                        r["stage"],
                        r.get("default_value"),
                        r["from_version"],
                        r.get("to_version"),
                        r["doc_version"],
                    ),
                )
                inserted += 1
            await conn.commit()
    finally:
        await close_pool()
    return inserted


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print("1.24 (markdown table)")
    rows_24 = extract_1_24()
    print(f"  {len(rows_24)} rows")
    for r in rows_24[:3]:
        print("   ", r)

    print("\n1.31 (yaml frontmatter)")
    rows_31 = extract_1_31()
    print(f"  {len(rows_31)} rows")
    for r in rows_31[:3]:
        print("   ", r)

    rows = rows_24 + rows_31
    names = {r["name"] for r in rows}
    stages: dict[str, int] = {}
    for r in rows:
        stages[r["stage"]] = stages.get(r["stage"], 0) + 1

    print(f"\ntotal {len(rows)} rows, {len(names)} distinct gates")
    print(f"stages: {stages}")

    if args.dry_run:
        print("\ndry run — nothing written")
        return

    n = await load(rows)
    print(f"\nloaded {n} rows into feature_gates")


if __name__ == "__main__":
    asyncio.run(main())
