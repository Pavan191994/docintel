"""Trim PostgreSQL PDFs to the chapters the demo actually needs.
Adjust page ranges after inspecting the table of contents."""
import fitz

RANGES = {
    "postgresql-13-A4.pdf": (480, 1150),
    "postgresql-16-A4.pdf": (500, 1200),
}

for name, (start, end) in RANGES.items():
    src = fitz.open(f"data/raw/postgres/{name}")
    out = fitz.open()
    out.insert_pdf(src, from_page=start, to_page=min(end, src.page_count - 1))
    dest = f"data/raw/postgres/{name.replace('-A4', '-subset')}"
    out.save(dest)
    print(f"{dest}: {out.page_count} pages")
