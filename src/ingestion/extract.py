from pathlib import Path

import pymupdf as fitz


def extract_pdf(path: str) -> list[dict]:
    """Return one record per page. Page numbers matter for citations."""
    doc = fitz.open(path)
    pages = []
    for i, page in enumerate(doc, start=1):
        text = page.get_text("text").strip()
        if text:
            pages.append({"page_number": i, "text": text})
    doc.close()
    return pages


def extract_markdown(path: str) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8", errors="ignore").strip()
    return [{"page_number": None, "text": text}] if text else []


def extract(path: str) -> list[dict]:
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path)
    if suffix in {".md", ".txt"}:
        return extract_markdown(path)
    raise ValueError(f"unsupported file type: {suffix}")