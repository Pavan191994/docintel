"""Daily LLM call budget and usage recording.

The OpenAI spend cap protects the wallet; this protects availability. Without it,
a burst of traffic could exhaust the API balance and take the public demo down
at exactly the wrong moment.
"""


async def queries_today(conn) -> int:
    """Count LLM calls since midnight UTC. Meta-router answers never reach here,
    so greetings and corpus questions do not consume budget."""
    cur = await conn.execute(
        "SELECT COUNT(*) FROM usage_log WHERE created_at >= date_trunc('day', now())"
    )
    return (await cur.fetchone())[0]


async def record_usage(
    conn, tenant_id: int, pipeline: str, model: str, usage: dict, latency_ms: int
) -> None:
    await conn.execute(
        """
        INSERT INTO usage_log
            (tenant_id, pipeline, model, prompt_tokens, completion_tokens, latency_ms)
        VALUES (%s, %s, %s, %s, %s, %s)
        """,
        (
            tenant_id,
            pipeline,
            model,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            latency_ms,
        ),
    )
    await conn.commit()
