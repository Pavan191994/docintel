"""Daily LLM call budget and usage recording.

The OpenAI spend cap protects the wallet; this protects availability. Without it,
a burst of traffic could exhaust the API balance and take the public demo down
at exactly the wrong moment.
"""

from src.common.pricing import USD_TO_INR, cost_usd


async def queries_today(conn) -> int:
    """Count LLM calls since midnight UTC. Meta-router answers never reach here,
    so greetings and corpus questions do not consume budget. Cached hits do
    reach here (for the hit-rate number) but spend no tokens, so they are
    excluded too — counting them against the ceiling would let a burst of
    free cache hits crowd out real queries."""
    cur = await conn.execute(
        """
        SELECT COUNT(*) FROM usage_log
        WHERE created_at >= date_trunc('day', now()) AND NOT cached
        """
    )
    return (await cur.fetchone())[0]


async def record_usage(
    conn,
    tenant_id: int,
    pipeline: str,
    model: str,
    usage: dict,
    latency_ms: int,
    cached: bool = False,
    route: str | None = None,
) -> None:
    await conn.execute(
        """
        INSERT INTO usage_log
            (tenant_id, pipeline, model, prompt_tokens, completion_tokens,
             latency_ms, cached, route)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (
            tenant_id,
            pipeline,
            model,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            latency_ms,
            cached,
            route,
        ),
    )
    await conn.commit()


def add_usage(*usages: dict | None) -> dict:
    """Sum token usage across every LLM call in one request. The router's
    classifier and the SQL agent's query generation are real calls with real
    cost; recording only the final answer understates both routes."""
    total = {"prompt_tokens": 0, "completion_tokens": 0}
    for u in usages:
        if u:
            total["prompt_tokens"] += u.get("prompt_tokens", 0)
            total["completion_tokens"] += u.get("completion_tokens", 0)
    return total


def _shape(rows: list, days: int, latency: dict) -> dict:
    """Turn grouped rows into dashboard figures.

    Two cost-per-query numbers, not one. The blended figure is what queries
    actually cost; the uncached figure is what they would cost without the
    cache. Reporting only the blended number would let a high hit rate make
    the underlying system look cheaper than it is.

    latency is computed by the caller, not here: it needs p50/p95 across all
    rows in a cached/uncached bucket, and this function only sees rows already
    grouped by (model, route, cached) — a p95 of those group averages would not
    be a real p95.
    """
    total_q = total_hits = 0
    total_prompt = total_completion = 0
    uncached_q = 0
    uncached_cost = 0.0
    by_route: dict[str, dict] = {}
    by_model: dict[str, dict] = {}

    for model, route, cached, queries, prompt, completion in rows:
        prompt = prompt or 0
        completion = completion or 0
        cost = cost_usd(model, prompt, completion)

        total_q += queries
        total_prompt += prompt
        total_completion += completion
        if cached:
            total_hits += queries
        else:
            uncached_q += queries
            uncached_cost += cost

        r = by_route.setdefault(route or "unknown", {"queries": 0, "tokens": 0, "cost_usd": 0.0})
        r["queries"] += queries
        r["tokens"] += prompt + completion
        r["cost_usd"] += cost

        m = by_model.setdefault(model, {"queries": 0, "tokens": 0, "cost_usd": 0.0})
        m["queries"] += queries
        m["tokens"] += prompt + completion
        m["cost_usd"] += cost

    total_cost = sum(m["cost_usd"] for m in by_model.values())

    for bucket in (by_route, by_model):
        for v in bucket.values():
            v["cost_inr"] = v["cost_usd"] * USD_TO_INR
            v["cost_per_query_inr"] = v["cost_inr"] / v["queries"] if v["queries"] else 0.0

    return {
        "window_days": days,
        "queries": total_q,
        "cache_hits": total_hits,
        "cache_hit_rate": total_hits / total_q if total_q else 0.0,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "total_cost_usd": total_cost,
        "total_cost_inr": total_cost * USD_TO_INR,
        # Blended: what queries actually cost, cache included.
        "cost_per_query_inr": (total_cost * USD_TO_INR / total_q) if total_q else 0.0,
        # Uncached: what a query costs when it reaches the model.
        "cost_per_uncached_query_inr": (
            uncached_cost * USD_TO_INR / uncached_q if uncached_q else 0.0
        ),
        "by_route": by_route,
        "by_model": by_model,
        "latency": latency,
    }


async def stats(conn, days: int = 7) -> dict:
    """Aggregates for the cost dashboard.

    Cost is computed here from stored tokens rather than read from a column:
    prices change, and a self-hosted model has no per-token price at all.
    """
    cur = await conn.execute(
        """
        SELECT model, route, cached,
               COUNT(*)                     AS queries,
               SUM(prompt_tokens)           AS prompt_tokens,
               SUM(completion_tokens)       AS completion_tokens
        FROM usage_log
        WHERE created_at >= now() - make_interval(days => %s)
        GROUP BY model, route, cached
        """,
        (days,),
    )
    rows = await cur.fetchall()

    # A p95 of these groups' averages would not be a real p95 — the true
    # percentile needs every row in a cached/uncached bucket, computed
    # separately here rather than folded into the query above.
    cur2 = await conn.execute(
        """
        SELECT cached,
               COUNT(*),
               PERCENTILE_CONT(0.5)  WITHIN GROUP (ORDER BY latency_ms) AS p50,
               PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms) AS p95
        FROM usage_log
        WHERE created_at >= now() - make_interval(days => %s)
        GROUP BY cached
        """,
        (days,),
    )
    latency = {
        ("cached" if c else "uncached"): {"n": n, "p50_ms": int(p50 or 0), "p95_ms": int(p95 or 0)}
        for c, n, p50, p95 in await cur2.fetchall()
    }
    return _shape(rows, days, latency)
