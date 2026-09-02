"""Evaluation metrics for the DocIntel pipelines.

Written in-house rather than using Ragas: as of 0.4.3 Ragas fails to import on
LangChain 1.x (its llms/base.py still imports langchain_community.chat_models
.vertexai, removed in the 1.x reorganisation). Owning these means a stable
dependency surface, a rubric we control, and the ability to explain to a client
exactly how every number is computed.

Two families:

  DETERMINISTIC — pure code, free, reproducible. Run these on every commit.
    citation_accuracy   do cited chunk ids correspond to chunks actually retrieved
    refusal_correct     did the system decline exactly when it should have

  LLM-JUDGED — cost money, non-deterministic at temperature > 0, so we pin to 0.
    answer_accuracy     is the answer factually equivalent to the expected answer
    faithfulness        is every claim in the answer supported by the context
    context_precision   what fraction of retrieved chunks were actually useful
    context_recall      did retrieval find everything needed to answer

The split matters diagnostically: low precision/recall means fix retrieval;
low faithfulness means fix the prompt and guardrails.
"""

import asyncio
import json
import re

from openai import AsyncOpenAI

from src.common.settings import settings

JUDGE_MODEL = "gpt-4o-mini"

CITATION_RE = re.compile(r"\[chunk\s+(\d+)\]", re.IGNORECASE)

REFUSAL_MARKERS = (
    "does not contain",
    "not contain",
    "no information",
    "does not provide",
    "cannot find",
    "not found in",
    "not available in",
    "does not include",
    "unable to find",
    "no relevant",
    "does not mention",
    "not present in",
)


# ---------------------------------------------------------------- deterministic


def cited_ids(answer: str) -> list[int]:
    return [int(m) for m in CITATION_RE.findall(answer)]


def citation_accuracy(answer: str, retrieved_ids: list[int]) -> float | None:
    """Fraction of cited chunk ids that were actually in the retrieved context.

    This exposes the failure observed in v0: the model invents a plausible chunk
    id to satisfy the citation instruction, pointing at a chunk never in context.
    An answer that is factually right with a fabricated citation is arguably worse
    than a wrong answer, because the citation makes it look verifiable.

    Returns None when no citation was made, so refusals do not skew the average.
    """
    cited = cited_ids(answer)
    if not cited:
        return None
    return sum(1 for c in cited if c in retrieved_ids) / len(cited)


def is_refusal(answer: str) -> bool:
    low = answer.lower()
    return any(m in low for m in REFUSAL_MARKERS)


def refusal_correct(answer: str, category: str) -> bool:
    """Unanswerable questions must be refused; every other category must not be."""
    refused = is_refusal(answer)
    return refused if category == "unanswerable" else not refused


# ---------------------------------------------------------------- llm-judged

_client: AsyncOpenAI | None = None


def judge() -> AsyncOpenAI:
    global _client
    if _client is None:
        if not settings.openai_api_key:
            raise SystemExit("OPENAI_API_KEY not set")
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


async def _ask_json(system: str, user: str, max_retries: int = 6) -> dict:
    """Judge calls are pinned to temperature 0 so a rerun produces the same scores.

    Retries on rate limits: at Tier 1 a 150-question suite runs close to the
    200k TPM ceiling, and a single 429 without retry loses the whole run.
    """
    from openai import RateLimitError

    for attempt in range(max_retries):
        try:
            resp = await judge().chat.completions.create(
                model=JUDGE_MODEL,
                temperature=0,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            )
            break
        except RateLimitError:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(2**attempt)  # 1, 2, 4, 8, 16, 32s
    else:
        return {}

    raw = resp.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


ACCURACY_PROMPT = """Compare a system's answer to the expected answer.

Return JSON only: {"correct": true|false, "reason": "one short sentence"}

Rules:
- Judge factual equivalence, not wording. Paraphrase is fine.
- The expected answer may be a single word or value (e.g. "Fail", "text", "15s").
  If the system answer states that value, it is CORRECT regardless of the
  surrounding sentence or any citation markers.
- Partial answers that omit the key fact are incorrect.
- Extra correct detail does not make an answer incorrect.

REFUSALS: When the expected answer says the documentation does not contain the
information, the system answer is CORRECT if it states — in any wording — that
the context lacks the information. It remains CORRECT if it additionally
explains what the context does cover, or points to alternatives. It is INCORRECT
only if it supplies the requested information anyway."""


async def answer_accuracy(question: str, expected: str, actual: str) -> tuple[bool, str]:
    data = await _ask_json(
        ACCURACY_PROMPT,
        f"QUESTION: {question}\n\nEXPECTED: {expected}\n\nACTUAL: {actual}",
    )
    if not data:
        return False, "judge returned unparseable output"
    return bool(data.get("correct")), data.get("reason", "")


FAITHFULNESS_PROMPT = """Break the answer into individual factual claims, then
check each claim against the context.

A claim is SUPPORTED only if it can be inferred from the context alone. Do not
use outside knowledge — a claim that is true in the real world but absent from
the context is NOT supported.

Return JSON only:
{"total_claims": N, "supported_claims": N, "unsupported": ["claim text", ...]}

If the answer is a refusal and makes no factual claims, return
{"total_claims": 0, "supported_claims": 0, "unsupported": []}"""


async def faithfulness(answer: str, contexts: list[str]) -> tuple[float | None, list[str]]:
    """Fraction of claims in the answer that the context actually supports.

    This is the metric that catches answering from training knowledge. Returns
    None for refusals, which make no claims and would otherwise score 0/0."""
    if not contexts:
        return None, []
    ctx = "\n\n---\n\n".join(contexts)
    data = await _ask_json(FAITHFULNESS_PROMPT, f"CONTEXT:\n{ctx}\n\nANSWER: {answer}")
    total = data.get("total_claims", 0)
    if not total:
        return None, []
    return data.get("supported_claims", 0) / total, data.get("unsupported", [])


PRECISION_PROMPT = """For each numbered passage, decide whether it contains
information useful for answering the question.

Return JSON only: {"useful": [1, 3]}  — the numbers of the useful passages only.
Return {"useful": []} if none are useful."""


async def context_precision(question: str, contexts: list[str]) -> float | None:
    """Fraction of retrieved chunks that were actually useful.

    Low precision means retrieval is returning noise, which wastes context
    tokens and gives the model irrelevant material to anchor on."""
    if not contexts:
        return None
    numbered = "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, start=1))
    data = await _ask_json(PRECISION_PROMPT, f"QUESTION: {question}\n\nPASSAGES:\n{numbered}")
    useful = data.get("useful")
    if useful is None:
        return None
    return len(useful) / len(contexts)


RECALL_PROMPT = """Break the expected answer into individual factual claims.
For each, decide whether the context contains the information needed to make it.

Return JSON only:
{"total_claims": N, "covered_claims": N, "missing": ["claim text", ...]}"""


async def context_recall(expected: str, contexts: list[str]) -> tuple[float | None, list[str]]:
    """Did retrieval find everything needed to answer correctly?

    Low recall with high precision means the retriever is too conservative —
    the right chunk exists in the corpus but was not returned."""
    if not contexts:
        return None, []
    ctx = "\n\n---\n\n".join(contexts)
    data = await _ask_json(RECALL_PROMPT, f"CONTEXT:\n{ctx}\n\nEXPECTED ANSWER: {expected}")
    total = data.get("total_claims", 0)
    if not total:
        return None, []
    return data.get("covered_claims", 0) / total, data.get("missing", [])


# ---------------------------------------------------------------- combined


async def score_one(
    question: str,
    expected: str,
    answer: str,
    contexts: list[str],
    retrieved_ids: list[int],
    category: str,
) -> dict:
    """All metrics for a single question. The four judged metrics run
    concurrently — they are independent, and serial execution would make a
    150-question suite unnecessarily slow."""
    is_unanswerable = category == "unanswerable"

    tasks = [answer_accuracy(question, expected, answer), faithfulness(answer, contexts)]
    # Precision and recall are meaningless for unanswerable questions: there is
    # no correct passage to retrieve, so any score would be noise.
    if not is_unanswerable:
        tasks += [context_precision(question, contexts), context_recall(expected, contexts)]

    results = await asyncio.gather(*tasks)

    # (correct, reason), (faith, unsupported) = results[0], results[1]
    # precision = results[2] if not is_unanswerable else None
    (correct, reason), (faith, unsupported) = results[0], results[1]
    # Faithfulness is undefined for unanswerable questions: the correct answer is
    # a refusal, which makes no claims to ground. The judge is instructed to
    # return zero claims here but does not reliably comply — it decomposes the
    # refusal itself into claims and marks them unsupported — so null it here
    # rather than trusting the prompt. refusal_correct already scores this case.
    if is_unanswerable:
        faith, unsupported = None, []
    precision = results[2] if not is_unanswerable else None
    recall_pair = results[3] if not is_unanswerable else (None, [])
    recall, missing = recall_pair

    return {
        "answer_correct": correct,
        "accuracy_reason": reason,
        "faithfulness": faith,
        "unsupported_claims": unsupported,
        "context_precision": precision,
        "context_recall": recall,
        "missing_claims": missing,
        "citation_accuracy": citation_accuracy(answer, retrieved_ids),
        "refusal_correct": refusal_correct(answer, category),
        "refused": is_refusal(answer),
    }
