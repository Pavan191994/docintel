# DocIntel

Production-grade document intelligence over technical documentation.
Built twice — a naive baseline (`v0`) and a hardened pipeline (`v1`) — and
evaluated against the same golden dataset so the difference is measurable.

## Why two pipelines
Most RAG demos look fine until they meet real documents. This one ships both
versions side by side with measured accuracy, so the gap between "demo" and
"production" is visible rather than asserted.

## Corpus
PostgreSQL 13 and 16 documentation, Kubernetes 1.24 and 1.31 docs.
Two versions of each — version confusion is the hardest retrieval problem here.

## Quickstart
```bash
cp .env.example .env          # fill in keys
bash scripts/download_corpus.sh
python scripts/subset_pdfs.py
docker compose up -d
```

## Evaluation
```bash
python -m eval.runners.run_suite --version v0
python -m eval.runners.run_suite --version v1
```

## Status
Week 2 — foundation. See build spec for the full plan.
