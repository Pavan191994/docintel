"""Grounding verification: does the retrieved context actually support the answer?

This exists because of one specific failure. Asked for the apiVersion of a
v1beta1 Ingress resource against the Kubernetes 1.31 corpus, the system answered
"networking.k8s.io/v1beta1" and cited a real chunk that genuinely contains that
string — but in 1.31 that API group refers to IPAddress and ServiceCIDR, not
Ingress. Retrieval was correct. The citation was valid. The claim was still
wrong, recalled from training data rather than read from the context.

No retrieval-side check catches that. A similarity threshold would not fire: the
chunk scored well and looks relevant. Citation validation would not fire: the
chunk exists and was retrieved. The only thing that catches it is reading the
answer back against the context and asking whether each claim is actually
supported.

This is the same logic as the faithfulness eval metric, run inline. It returns a
score rather than a verdict so the threshold can be chosen from the observed
distribution instead of guessed.
"""

import json

from openai import AsyncOpenAI

from src.common.settings import settings

CHECK_MODEL = "gpt-4o-mini"

_client: AsyncOpenAI | None = None


def get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


GROUNDING_PROMPT = """Break the answer into individual factual claims, then check
each against the context.

A claim is SUPPORTED only if it can be inferred from the context alone. Do not
use outside knowledge — a claim that is true in the real world but absent from
the context is NOT supported. This is the point of the check: an answer recalled
from training data rather than read from the context must score low even when it
happens to be factually correct elsewhere.

Return JSON only:
{"total_claims": N, "supported_claims": N, "unsupported": ["claim text", ...]}

If the answer is a refusal and makes no factual claims, return
{"total_claims": 0, "supported_claims": 0, "unsupported": []}"""


async def grounding_score(answer: str, contexts: list[str]) -> tuple[float | None, list[str]]:
    """Fraction of claims in the answer that the context supports.

    Returns None when the answer makes no claims — a refusal has nothing to
    ground, and scoring it 0/0 would penalise correct behaviour.
    """
    if not contexts or not answer.strip():
        return None, []

    ctx = "\n\n---\n\n".join(contexts)
    resp = await get_client().chat.completions.create(
        model=CHECK_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": GROUNDING_PROMPT},
            {"role": "user", "content": f"CONTEXT:\n{ctx}\n\nANSWER: {answer}"},
        ],
    )

    raw = resp.choices[0].message.content.strip()
    raw = raw.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None, []

    total = data.get("total_claims", 0)
    if not total:
        return None, []
    return data.get("supported_claims", 0) / total, data.get("unsupported", [])
