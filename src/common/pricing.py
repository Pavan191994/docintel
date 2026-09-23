"""Token prices, kept in one place and applied at read time.

usage_log stores tokens, never cost. Prices change, and a self-hosted model
priced per GPU-hour has no per-token price at all — computing cost when the
dashboard is read means history is not frozen at whatever the rate was on the
day a query ran.

Input and output are priced separately because the gap is large: output is
typically several times the input rate, and RAG is input-heavy (a ~2,400 token
prompt for a ~30 token answer), so a blended rate would misstate cost.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelPrice:
    """USD per 1M tokens."""

    input: float
    output: float


PRICES: dict[str, ModelPrice] = {
    "gpt-4o-mini": ModelPrice(input=0.15, output=0.60),  # fill in
    "gpt-4o": ModelPrice(input=2.5, output=10.0),  # fill in
    # A self-hosted model costs GPU-hours, not tokens. Zero here is honest for
    # per-token accounting; infrastructure cost is tracked separately.
    "cache": ModelPrice(input=0.0, output=0.0),
}

DEFAULT_PRICE = ModelPrice(input=0.0, output=0.0)

# Rough conversion for display. Not a live rate — the dashboard shows both
# currencies so the underlying USD figure is always visible.
USD_TO_INR = 88.0


def cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    p = PRICES.get(model, DEFAULT_PRICE)
    return (prompt_tokens * p.input + completion_tokens * p.output) / 1_000_000


def cost_inr(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    return cost_usd(model, prompt_tokens, completion_tokens) * USD_TO_INR
