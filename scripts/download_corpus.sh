#!/usr/bin/env bash
# Downloads the demo corpus. Data is gitignored - run this on any new machine.
set -e
cd "$(dirname "$0")/.."

echo "==> PostgreSQL docs (PDF)"
curl -L -o data/raw/postgres/postgresql-13-A4.pdf \
  https://www.postgresql.org/files/documentation/pdf/13/postgresql-13-A4.pdf
curl -L -o data/raw/postgres/postgresql-16-A4.pdf \
  https://www.postgresql.org/files/documentation/pdf/16/postgresql-16-A4.pdf

echo "==> Kubernetes docs (markdown, two release branches)"
git clone --depth 1 -b release-1.24 https://github.com/kubernetes/website.git data/raw/kubernetes/k8s-1.24
git clone --depth 1 -b release-1.31 https://github.com/kubernetes/website.git data/raw/kubernetes/k8s-1.31
rm -rf data/raw/kubernetes/k8s-1.24/.git data/raw/kubernetes/k8s-1.31/.git

echo "==> Done. Next: python scripts/subset_pdfs.py"
