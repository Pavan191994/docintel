"""Metadata extraction for the v1 ingestion pipeline.

Three jobs, all of which the v0 baseline gets wrong:

1. Extract section context (document title and heading hierarchy) so it can be
   stored as a filterable column AND prepended to chunk text before embedding.
   A chunk about max_wal_size embeds better carrying "Server Configuration >
   Write-Ahead Log" than as a bare paragraph.

2. Strip the noise that currently pollutes embeddings — YAML frontmatter and
   Hugo shortcodes in the Kubernetes markdown, repeated page headers in the
   PostgreSQL PDFs. The v0 baseline embeds all of it as body text.

3. Preserve heading structure so the chunker can split on section boundaries
   instead of blindly at 500 tokens.

Note on effective_date: dropped. It belonged to the regulatory-corpus design.
PostgreSQL and Kubernetes docs have no such field, and a column that is null
for every row is worse than no column.
"""

import re

from src.ingestion.pg_headers import PG_RUNNING_HEADERS

# Hugo shortcodes: {{< note >}}, {{% caution %}}, {{< /note >}} etc.
# These are template directives, not content, and they appear in most k8s pages.
SHORTCODE_RE = re.compile(r"\{\{[<%].*?[%>]\}\}", re.DOTALL)

# YAML frontmatter delimited by --- at the very start of a markdown file.
FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)

# Markdown ATX headings. Captures level and text.
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$", re.MULTILINE)

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

# # Derived empirically from the corpus rather than assumed — a frequency count of
# # first lines across pages 400–1400 found these repeating on 5+ pages each.
# # Several are truncated because the header wraps in the PDF; matching on the
# # first line is sufficient.
# PG_RUNNING_HEADERS = (
#     "ECPG — Embedded SQL in C",
#     "libpq — C Library",
#     "Extending SQL",
#     "Server Configuration",
#     "Monitoring Database Activity",
#     "Functions and Operators",
#     "PL/pgSQL — SQL",
#     "The Information Schema",
#     "Full Text Search",
#     "Installation from Source Code",
#     "Installation from Source",
#     "The Rule System",
#     "Server Setup and Operation",
#     "Localization",
#     "Performance Tips",
#     "Client Authentication",
#     "Logical Replication",
#     "High Availability, Load",
#     "Indexes",
#     "Concurrency Control",
#     "Backup and Restore",
#     "Type Conversion",
#     "Routine Database",
#     "Large Objects",
#     "Triggers",
#     "Reliability and the Write-Ahead Log",
#     "Regression Tests",
#     "Database Roles",
#     "Event Triggers",
#     "Parallel Query",
#     "Server Administration",
#     "Managing Databases",
# )

PG_HEADER_RE = re.compile(
    r"^\s*(" + "|".join(re.escape(h) for h in PG_RUNNING_HEADERS) + r")\s*$",
    re.MULTILINE,
)

# Section headings look like "20.5.3. Archiving" — a dotted number followed by
# a short title. Numbered list items ("5. If BC was not specified, and if...")
# are excluded by requiring at least two number levels and a title under ~60 chars.
PG_SECTION_RE = re.compile(r"^(\d+\.\d+(?:\.\d+)*\.)\s+(.{1,60})$", re.MULTILINE)


def parse_frontmatter(text: str) -> tuple[dict, str]:
    """Split YAML frontmatter from markdown body.

    Deliberately a shallow key:value parse rather than a YAML dependency —
    we only need title, weight, and content_type, and full YAML parsing on
    2,000 files is slower for no benefit.
    """
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}, text

    meta: dict[str, str] = {}
    for line in match.group(1).splitlines():
        if ":" not in line or line.startswith((" ", "-", "#")):
            continue
        key, _, value = line.partition(":")
        value = value.strip().strip("\"'")
        if value:
            meta[key.strip()] = value

    return meta, text[match.end() :]


def strip_shortcodes(text: str) -> str:
    """Remove Hugo template directives, leaving the content between them."""
    return SHORTCODE_RE.sub("", text)


def strip_running_headers(text: str) -> tuple[str, str | None]:
    """Remove repeated PDF page headers and return the section they indicate.

    The header is not noise in itself — it tells us which part of the manual a
    chunk belongs to. We move it from the body (where it dilutes the embedding)
    into metadata (where it is useful for filtering and prepending).
    """
    found = PG_HEADER_RE.findall(text)
    section = found[0] if found else None
    return PG_HEADER_RE.sub("", text).strip(), section


def heading_path(text: str, offset: int) -> list[str]:
    """Return the heading hierarchy above a character offset.

    For an offset inside "### Configuring WAL" under "## Write-Ahead Log" under
    "# Server Configuration", returns those three in order. Maintains a stack so
    a level-2 heading correctly pops any deeper headings before it.
    """
    stack: list[tuple[int, str]] = []
    for match in HEADING_RE.finditer(text):
        if match.start() > offset:
            break
        level = len(match.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, match.group(2).strip()))
    return [title for _, title in stack]


def extract_markdown(text: str, path: str) -> dict:
    """Clean a Kubernetes markdown file and pull out its metadata."""
    meta, body = parse_frontmatter(text)
    body = HTML_COMMENT_RE.sub("", strip_shortcodes(body)).strip()

    # Frontmatter title is more reliable than the first heading — many files
    # have no H1, or an H1 that differs from the page title.
    title = meta.get("title")
    if not title:
        first = HEADING_RE.search(body)
        title = first.group(2).strip() if first else path.rsplit("/", 1)[-1]

    return {
        "text": body,
        "doc_title": title,
        "content_type": meta.get("content_type"),
        "weight": meta.get("weight"),
    }


def extract_pdf_page(text: str, doc_title: str) -> dict:
    """Clean one PDF page and pull out its section.

    Two section signals: the running header gives the chapter (e.g. "Server
    Configuration"), and numbered headings in the body give the specific
    subsection (e.g. "20.5.3. Archiving"). The subsection is more useful for
    retrieval, so prefer it when present.
    """
    body, running = strip_running_headers(text)
    numbered = PG_SECTION_RE.search(body)
    subsection = f"{numbered.group(1)} {numbered.group(2)}" if numbered else None
    return {
        "text": body,
        "doc_title": doc_title,
        "section": running,
        "subsection": subsection,
        "content_type": None,
        "weight": None,
    }


def build_section_path(
    doc_title: str | None, headings: list[str], pdf_section: str | None = None
) -> str | None:
    """Compose the human-readable section path stored on the chunk row.

    Deduplicates consecutive repeats — a file titled "Ingress" with an H1 of
    "Ingress" should not produce "Ingress > Ingress".
    """
    parts: list[str] = []
    for candidate in [pdf_section, doc_title, *headings]:
        if candidate and (not parts or parts[-1] != candidate):
            parts.append(candidate)
    return " > ".join(parts) if parts else None


def prepend_context(
    text: str, section_path: str | None, product: str | None, version: str | None
) -> str:
    """Prefix retrieval context onto chunk text before embedding.

    This is the half that improves retrieval rather than filtering. A chunk
    about a parameter embeds closer to a query about that parameter when it
    carries its product, version, and section. Stored alongside the raw text,
    not instead of it — the prefix is for the embedding, the body is what gets
    shown to the LLM and cited.
    """
    header_bits = [b for b in (product, version) if b]
    header = " ".join(header_bits)
    if section_path:
        header = f"{header} | {section_path}" if header else section_path
    return f"{header}\n\n{text}" if header else text
