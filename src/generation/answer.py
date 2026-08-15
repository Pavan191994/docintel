import asyncio

from openai import AsyncOpenAI, RateLimitError

from src.common.settings import settings

_client: AsyncOpenAI | None = None


def get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


SYSTEM_PROMPT = """You answer questions using only the provided context.

Rules:
- Use only information in the context. Never use outside knowledge.
- If the context does not contain the answer, say so plainly.
- Cite the chunk id for each claim, like [chunk 4821].
- Be concise."""


def _format_context(chunks: list[dict]) -> str:
    """Chunk ids are included so the model can cite them and we can verify."""
    parts = []
    for c in chunks:
        header = f"[chunk {c['chunk_id']}] {c['product']} {c['version']}"
        if c.get("page_number"):
            header += f", page {c['page_number']}"
        parts.append(f"{header}\n{c['content']}")
    return "\n\n---\n\n".join(parts)


async def generate_answer(
    question: str, chunks: list[dict], max_retries: int = 6
) -> tuple[str, dict]:
    """Returns (answer, usage). v0: no grounding check, no refusal enforcement.

    Retries on rate limits with exponential backoff. A 150-question eval run
    pushes close to the Tier 1 200k tokens/minute ceiling, and without retry a
    single 429 aborts the whole suite — losing every call already paid for.
    """
    if not chunks:
        return "No relevant content found.", {}

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Context:\n\n{_format_context(chunks)}\n\nQuestion: {question}",
        },
    ]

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
            # 1, 2, 4, 8, 16s — the TPM window refills within a minute
            await asyncio.sleep(2**attempt)

    usage = {
        "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens,
    }
    return resp.choices[0].message.content, usage
