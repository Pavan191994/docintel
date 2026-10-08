"""Answer generation. Two entry points: buffered and streaming.

The buffered version is what the eval suite uses — it needs the complete answer
and a usage record before it can score anything, so streaming buys it nothing.

The streaming version exists because the LLM call is 83% of end-to-end latency
(3,760ms of 4,517ms on a 4,500-token prompt). Streaming does not make the answer
arrive sooner in total, but it puts the first token on screen in under a second
instead of leaving a spinner for nine. For a demo someone opens from a link,
perceived latency is the thing that matters.
"""

import asyncio
import re
from collections.abc import AsyncIterator

from openai import AsyncOpenAI, RateLimitError

from src.common.settings import settings

_client: AsyncOpenAI | None = None


def get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(
            api_key=settings.llm_api_key or settings.openai_api_key,
            base_url=settings.llm_base_url,
        )
    return _client


SYSTEM_PROMPT = """You answer questions using only the provided context.

Rules:
- Use only information in the context. Never use outside knowledge.
- If the context does not contain the answer, say so plainly.
- Cite the chunk id for each claim, like [chunk 4821].
- Be concise.
- If the question asks about more than one thing, answer every part. Compound
  questions ("X and Y", "A, and what are the options for B") require a complete
  answer to each part, not a thorough answer to the first and a brief mention
  of the second."""


def _format_context(chunks: list[dict]) -> str:
    """Chunk ids are included so the model can cite them and we can verify.

    The section path disambiguates near-identical chunks. Kubernetes API pages
    describe get/create/replace/patch in nearly identical prose, so without the
    path the model cannot tell which operation a chunk documents — it answered a
    "create a LimitRange" question with the replace endpoint. hybrid_search
    already returns section_path under the "section" key; it was simply never
    shown to the model.
    """
    parts = []
    for c in chunks:
        header = f"[chunk {c['chunk_id']}] {c['product']} {c['version']}"
        if c.get("page_number"):
            header += f", page {c['page_number']}"
        if c.get("section"):
            header += f"\nSection: {_clean_path(c['section'])}"
        parts.append(f"{header}\n{c['content']}")
    return "\n\n---\n\n".join(parts)


def _clean_path(p: str) -> str:
    """Trim section paths before they go into the prompt.

    Full paths carry markdown anchor artifacts and a redundant prefix — e.g.
    "LimitRange > Operations {#Operations} > `create` create a LimitRange >
    Parameters". The discriminating part is the tail. With 15 chunks per prompt
    the full paths cost enough tokens to crowd out content, which showed up as
    more omissions on compound questions.
    """
    p = re.sub(r"\s*\{#[^}]*\}", "", p)
    parts = [s.strip() for s in p.split(">") if s.strip()]
    return " > ".join(parts[-2:]) if len(parts) > 2 else " > ".join(parts)


def _messages(question: str, chunks: list[dict]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n\n{_format_context(chunks)}\n\nQuestion: {question}",
        },
    ]


async def generate_answer(
    question: str, chunks: list[dict], max_retries: int = 6
) -> tuple[str, dict]:
    """Buffered generation. Returns (answer, usage).

    Retries on rate limits with exponential backoff: a 150-question eval run
    pushes close to the Tier 1 200k tokens/minute ceiling, and without retry a
    single 429 aborts the whole suite.
    """
    if not chunks:
        return "No relevant content found.", {}

    messages = _messages(question, chunks)

    for attempt in range(max_retries):
        try:
            resp = await get_client().chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                temperature=0,  # deterministic — required for repeatable eval runs
            )
            break
        except RateLimitError:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(2**attempt)

    usage = {
        "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens,
    }
    return resp.choices[0].message.content, usage


async def generate_answer_stream(
    question: str, chunks: list[dict]
) -> AsyncIterator[tuple[str, str | dict]]:
    """Streaming generation.

    Yields ("token", text) for each delta, then ("usage", {...}) once at the end.
    The two-tuple shape lets the caller distinguish content from metadata without
    a separate channel.

    stream_options={"include_usage": True} is required — a streamed response
    omits the usage object otherwise, and the daily budget and cost tracking both
    depend on it. Easy to miss, and it fails silently by reporting zero tokens.
    """
    if not chunks:
        yield "token", "No relevant content found."
        yield "usage", {}
        return

    stream = await get_client().chat.completions.create(
        model=settings.llm_model,
        messages=_messages(question, chunks),
        temperature=0,
        stream=True,
        stream_options={"include_usage": True},
    )

    usage: dict = {}
    async for event in stream:
        # The final event carries usage and has an empty choices list.
        if event.usage is not None:
            usage = {
                "prompt_tokens": event.usage.prompt_tokens,
                "completion_tokens": event.usage.completion_tokens,
            }
        if event.choices:
            delta = event.choices[0].delta.content
            if delta:
                yield "token", delta

    yield "usage", usage
