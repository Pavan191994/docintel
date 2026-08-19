"""Structure-aware chunking for the v1 pipeline.

The v0 baseline splits every 500 tokens regardless of what it cuts through —
mid-sentence, mid-table, mid-code-block. This splits on document structure
instead: heading boundaries first, paragraph boundaries only when a section is
too large to fit.

Two strategies get called "semantic chunking". The other one computes embedding
similarity between consecutive sentences and splits where meaning shifts. That
is the fashionable choice; structural splitting is the correct one here, because
these documents have excellent explicit structure (markdown headings, numbered
PostgreSQL sections) and embedding-based splitting costs an extra pass over
every sentence for no gain on well-organised technical docs.

Four rules, in priority order:
  1. Never split inside a fenced code block or a table — a truncated YAML
     example is worse than no result.
  2. Prefer heading boundaries.
  3. Merge sections below MIN_TOKENS into the next one; a 40-token chunk
     retrieves poorly and dilutes top-k.
  4. Only fall back to token-window splitting inside an oversized section.

Every chunk carries its heading path forward, so a chunk halfway down a long
section still knows which section it belongs to.
"""

import re

import tiktoken

from src.ingestion.metadata import HEADING_RE

_enc = tiktoken.get_encoding("cl100k_base")

# Sections shorter than this get merged forward rather than standing alone.
MIN_TOKENS = 80

# Fenced code blocks: ```yaml ... ``` and indented HTML tables in the k8s docs.
CODE_FENCE_RE = re.compile(r"^```", re.MULTILINE)

# A markdown table row: | a | b | — used to keep tables intact.
TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")


def token_count(text: str) -> int:
    return len(_enc.encode(text))


def _split_blocks(text: str) -> list[str]:
    """Split into paragraph-ish blocks, keeping code fences and tables whole.

    A naive split on blank lines would break a YAML example in half, since
    those routinely contain blank lines.
    """
    lines = text.split("\n")
    blocks: list[str] = []
    current: list[str] = []
    in_fence = False
    in_table = False

    for line in lines:
        if CODE_FENCE_RE.match(line):
            if not in_fence:
                # Fence opening — flush any preceding prose first, so the
                # fenced block starts a clean block of its own. Without this,
                # prose and code share a block and _pack can land a chunk
                # boundary inside the fence.
                if current:
                    blocks.append("\n".join(current))
                    current = []
                in_fence = True
            else:
                # Fence closing — emit the complete fenced block.
                current.append(line)
                blocks.append("\n".join(current))
                current = []
                in_fence = False
                continue
            current.append(line)
            continue

        if in_fence:
            current.append(line)
            continue

        is_table_row = bool(TABLE_ROW_RE.match(line))
        if is_table_row and not in_table:
            if current:
                blocks.append("\n".join(current))
                current = []
            in_table = True
        elif in_table and not is_table_row and line.strip():
            blocks.append("\n".join(current))
            current = []
            in_table = False

        if not line.strip() and not in_table:
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)

    if current:
        blocks.append("\n".join(current))

    return [b.strip() for b in blocks if b.strip()]


def _pack(blocks: list[str], chunk_size: int, overlap: int) -> list[str]:
    """Greedily fill chunks from blocks, with token overlap between them.

    Overlap is taken from the tail of the previous chunk so a fact spanning a
    boundary remains retrievable from both sides — the failure mode that made
    v0's zero-overlap splitting lossy.
    """
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    # True when current[0] is a synthetic overlap tail rather than a real
    # block from _split_blocks. Tracked so a flush can tell whether it has a
    # tail it's still free to drop if keeping it would sever a fence.
    has_tail = False

    def flush() -> None:
        nonlocal current, current_tokens, has_tail
        if not current:
            return
        text = "\n\n".join(current)
        # The tail's own fence parity was checked in isolation when it was
        # carried over, but blocks packed in after it can still combine with
        # it to straddle a fence (e.g. the tail ends mid-fence in a way that
        # only becomes visible once paired with what follows). Re-check the
        # whole chunk right before it's emitted; the tail is the only part
        # we're free to drop, so drop just that and keep the blocks.
        if has_tail and text.count("```") % 2 != 0:
            current = current[1:]
            text = "\n\n".join(current)
        if text:
            chunks.append(text)
        current, current_tokens, has_tail = [], 0, False

    for block in blocks:
        block_tokens = token_count(block)

        if block_tokens > chunk_size:
            flush()
            # Window on line boundaries rather than raw tokens, so a fenced
            # example is never severed mid-line. Also track fence state so a
            # window boundary can never fall inside an open fence — an
            # oversized window is preferable to a severed code block.
            # CODE_FENCE_RE anchors to column 0, but a fence indented under a
            # list item (e.g. "  ```shell") never got recognised as a block
            # boundary by _split_blocks in the first place, which is exactly
            # how it ended up folded into this oversized block — so fence
            # detection here has to tolerate that same indentation.
            lines = block.split("\n")
            buf: list[str] = []
            buf_tokens = 0
            in_fence = False
            for line in lines:
                line_tokens = token_count(line)
                if buf_tokens + line_tokens > chunk_size and buf and not in_fence:
                    chunks.append("\n".join(buf))
                    buf, buf_tokens = [], 0
                buf.append(line)
                buf_tokens += line_tokens
                if line.lstrip().startswith("```"):
                    in_fence = not in_fence
            if buf:
                chunks.append("\n".join(buf))
            continue

        if current_tokens + block_tokens > chunk_size and current:
            flush()
            # Overlap is skipped when the tail would land inside a code fence.
            # A severed YAML example is worse than a lost overlap window.
            if overlap > 0:
                tail = _enc.decode(_enc.encode(chunks[-1])[-overlap:])
                if tail.count("```") % 2 == 0:
                    current, current_tokens, has_tail = [tail], token_count(tail), True

        current.append(block)
        current_tokens += block_tokens

    flush()

    # A trailing chunk of a few tokens retrieves poorly and dilutes top-k.
    # Fold it back into its predecessor rather than emitting it.
    if len(chunks) > 1 and token_count(chunks[-1]) < MIN_TOKENS:
        tail = chunks.pop()
        chunks[-1] = f"{chunks[-1]}\n\n{tail}"

    return chunks


def chunk_markdown(text: str, chunk_size: int = 500, overlap: int = 60) -> list[dict]:
    """Chunk markdown on heading boundaries.

    Returns dicts carrying the heading path, so each chunk knows its section
    even when a section spans several chunks.
    """
    matches = list(HEADING_RE.finditer(text))

    # No headings — treat the whole document as one section.
    if not matches:
        return [
            {"text": c, "headings": []} for c in _pack(_split_blocks(text), chunk_size, overlap)
        ]

    # Build (heading_path, body) sections.
    sections: list[tuple[list[str], str]] = []
    stack: list[tuple[int, str]] = []

    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append(([], preamble))

    for i, match in enumerate(matches):
        level = len(match.group(1))
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, match.group(2).strip()))

        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[match.end() : end].strip()
        if body:
            sections.append(([t for _, t in stack], body))

    # Merge undersized sections forward. A heading with two lines under it is
    # not a useful retrieval unit on its own.
    merged: list[tuple[list[str], str]] = []
    for headings, body in sections:
        if merged and token_count(body) < MIN_TOKENS:
            prev_headings, prev_body = merged[-1]
            merged[-1] = (prev_headings, f"{prev_body}\n\n{body}")
        else:
            merged.append((headings, body))

        # The merge loop only folds backward, so an undersized first section has
        # nothing to merge into. Fold it forward instead.
    if len(merged) > 1 and token_count(merged[0][1]) < MIN_TOKENS:
        headings, body = merged.pop(0)
        next_headings, next_body = merged[0]
        merged[0] = (next_headings, f"{body}\n\n{next_body}")

    out: list[dict] = []
    for headings, body in merged:
        for piece in _pack(_split_blocks(body), chunk_size, overlap):
            out.append({"text": piece, "headings": headings})
    return out


def chunk_pdf_page(text: str, chunk_size: int = 500, overlap: int = 60) -> list[str]:
    """Chunk one PDF page.

    PDF pages have no reliable heading structure once extracted — numbered
    section headings appear inline but do not delimit the page. So this packs
    on paragraph boundaries with overlap, which is still a clear improvement
    over v0's blind token windows.
    """
    return _pack(_split_blocks(text), chunk_size, overlap)
