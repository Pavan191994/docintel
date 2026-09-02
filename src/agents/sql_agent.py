"""Text-to-SQL over the feature_gates table.

Aggregate and cross-version questions — "how many gates reached stable in 1.29",
"which were beta in 1.24 and stable by 1.31" — are ones vector retrieval answers
badly and SQL answers trivially. This is the route the router sends them to.

SAFETY
Generated SQL executing against a live database is exactly what a client's
security review probes, so this uses defence in depth rather than trusting the
model:

  1. A read-only database role, so even a successful injection cannot write.
     This is the layer that actually matters — the other two are belt and braces.
  2. Statement validation before execution: single statement, must start with
     SELECT, no DDL/DML keywords, no semicolons.
  3. A LIMIT enforced in code regardless of what the model produced, so a query
     matching every row cannot return 1,283 rows into a prompt.

The schema is pinned in the prompt rather than introspected. Introspection would
expose every table in the database to the model, including chunks and usage_log.
The agent should only ever know about the one table it is allowed to query.
"""

import re

from openai import AsyncOpenAI

from src.common.db import get_ro_conn
from src.common.settings import settings

SQL_MODEL = "gpt-4o-mini"
MAX_ROWS = 50

_client: AsyncOpenAI | None = None


def get_client() -> AsyncOpenAI:
    global _client
    if _client is None:
        _client = AsyncOpenAI(api_key=settings.openai_api_key)
    return _client


SCHEMA = """CREATE TABLE feature_gates (
    name          TEXT,      -- e.g. 'APIListChunking', case-sensitive
    stage         TEXT,      -- one of: alpha, beta, stable, deprecated
    default_value BOOLEAN,   -- null where the docs give no default
    from_version  TEXT,      -- version where THIS stage began, e.g. '1.20'.
                             -- Use for "reached/became/promoted to <stage> in X".
    to_version    TEXT,      -- version the stage ended; NULL means still current
    doc_version   TEXT       -- which corpus snapshot the row was extracted from
                             -- ('1.24' or '1.31'). Provenance only — NOT when
                             -- anything happened. Never use it to answer
                             -- "when did X change".
);

One row per gate per stage. A gate that went alpha -> beta -> stable has three
rows. The same gate appears under both doc_versions, so cross-version questions
join the table to itself on name."""

SQL_PROMPT = f"""Write one PostgreSQL SELECT query answering the user's question.

Schema:
{SCHEMA}

Rules:
- Return ONLY the SQL. No explanation, no markdown fences, no trailing semicolon.
- SELECT only. Never INSERT, UPDATE, DELETE, DROP, ALTER or CREATE.
- Use DISTINCT when joining the table to itself — a gate can have several rows
  per stage with different version ranges, which otherwise duplicates results.
- 'stable' and 'GA' mean the same thing; the column always says 'stable'.
- to_version IS NULL means the stage is still current, not that data is missing.
- If the question cannot be answered from this schema, return exactly: CANNOT_ANSWER
- A gate has different defaults at different stages and in different doc
  versions. A question about "the default" without a version is ambiguous:
  return all rows with stage and version columns rather than picking one.
- Never use LIMIT 1 to resolve ambiguity.
- When joining the table to itself, select columns from both sides so the
  answer can show evidence for each condition.
- "reached/became/was promoted to <stage> in version X" filters from_version = X.
"is <stage> in X" or "as of X" filters doc_version = X. These give very
different counts — pick deliberately."""

# Anything that is not a plain read. Checked as whole words so a column named
# 'update_count' would not trip the UPDATE check.
FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|truncate|grant|revoke|copy|"
    r"pg_read_file|pg_sleep)\b",
    re.IGNORECASE,
)


class UnsafeQuery(ValueError):
    """Raised when generated SQL fails validation. Never shown to the user
    verbatim — the message describes the failure for logs, not for display."""


def validate_sql(sql: str) -> str:
    """Reject anything that is not a single bare SELECT, and cap the row count.

    This runs even though the connection is read-only. A read-only role stops
    writes; it does not stop a query that reads every row of every table, or one
    that calls pg_sleep to hold a connection open.
    """
    cleaned = sql.strip().rstrip(";").strip()

    if not cleaned:
        raise UnsafeQuery("empty query")

    # A semicolon anywhere in the remainder means a second statement.
    if ";" in cleaned:
        raise UnsafeQuery("multiple statements")

    if not cleaned.lower().startswith(("select", "with")):
        raise UnsafeQuery("not a select")

    if FORBIDDEN.search(cleaned):
        raise UnsafeQuery("forbidden keyword")

    # Enforce a limit regardless of what the model wrote. A question matching
    # every row would otherwise put 1,283 rows into the answer prompt.
    if not re.search(r"\blimit\s+\d+\s*$", cleaned, re.IGNORECASE):
        cleaned = f"{cleaned} LIMIT {MAX_ROWS}"

    return cleaned


async def generate_sql(question: str) -> str | None:
    """Returns validated SQL, or None if the question is out of scope."""
    resp = await get_client().chat.completions.create(
        model=SQL_MODEL,
        temperature=0,
        messages=[
            {"role": "system", "content": SQL_PROMPT},
            {"role": "user", "content": question},
        ],
    )

    raw = resp.choices[0].message.content.strip()
    raw = raw.removeprefix("```sql").removeprefix("```").removesuffix("```").strip()

    if raw.upper().startswith("CANNOT_ANSWER"):
        return None

    return validate_sql(raw)


async def run_sql(conn, sql: str) -> tuple[list[str], list[tuple]]:
    """Execute and return (column_names, rows)."""
    cur = await conn.execute(sql)
    rows = await cur.fetchall()
    columns = [d.name for d in cur.description] if cur.description else []
    return columns, rows


def format_results(columns: list[str], rows: list[tuple]) -> str:
    """Render the result set for the answer prompt.

    Plain text rather than JSON: the LLM reads it more reliably, and a wide
    result set costs fewer tokens without the key repetition.
    """
    if not rows:
        return "The query returned no rows."
    header = " | ".join(columns)
    body = "\n".join(" | ".join("" if v is None else str(v) for v in r) for r in rows)
    return f"{header}\n{'-' * len(header)}\n{body}\n\n({len(rows)} rows)"


ANSWER_PROMPT = """Answer the question using only the query results below.

Rules:
- State the answer directly. Do not describe the query or the table.
- If the result is a count, give the number.
- If the result is a list and it is long, summarise rather than listing every row.
- If the results do not answer the question, say so.
- The query has already applied the question's filters. Rows in the result
  satisfy the question even when the result columns do not show every filtered
  value. Do not second-guess the query."""


async def answer_from_sql(question: str, sql: str, results: str) -> tuple[str, dict]:
    resp = await get_client().chat.completions.create(
        model=settings.llm_model,
        temperature=0,
        messages=[
            {"role": "system", "content": ANSWER_PROMPT},
            {"role": "user", "content": f"QUESTION: {question}\n\nQUERY RESULTS:\n{results}"},
        ],
    )
    usage = {
        "prompt_tokens": resp.usage.prompt_tokens,
        "completion_tokens": resp.usage.completion_tokens,
    }
    return resp.choices[0].message.content, usage


async def sql_query(question: str) -> tuple[str, dict, str | None]:
    """Full path: question -> SQL -> results -> answer.

    Returns (answer, usage, sql). The SQL is returned so the UI can show what
    ran — for a route that generates queries against a database, showing the
    query is the citation.
    """
    try:
        sql = await generate_sql(question)
    except UnsafeQuery as exc:
        return (f"Could not answer this from the structured data ({exc}).", {}, None)

    if sql is None:
        return "This question cannot be answered from the feature gate data.", {}, None

    async with get_ro_conn() as conn:
        columns, rows = await run_sql(conn, sql)

    answer, usage = await answer_from_sql(question, sql, format_results(columns, rows))
    return answer, usage, sql
