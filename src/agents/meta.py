"""Handle questions about the system itself, before retrieval.

These are answered from the database, not from the LLM, so they cannot
hallucinate and they never enter the eval path.
"""

GREETINGS = {
    "hi",
    "hello",
    "hey",
    "yo",
    "hola",
    "namaste",
    "good morning",
    "good evening",
    "good afternoon",
}

CAPABILITY_HINTS = (
    "what can you do",
    "what are your capabilities",
    "how do you work",
    "who are you",
    "what do you do",
    "what is this system",
    "what is this tool",
)

CORPUS_HINTS = (
    "what documents do you",
    "which documents do you",
    "what documents are",
    "which documents are",
    "what do you have",
    "what is in your corpus",
    "what is your corpus",
    "what sources do you",
    "what data do you have",
    "list documents",
    "list your documents",
    "what products do you",
    "which versions do you",
)


def classify(question: str) -> str | None:
    """Return a meta-intent, or None if this is a normal document question."""
    q = question.lower().strip().rstrip("?!.")
    if q in GREETINGS:
        return "greeting"
    if any(h in q for h in CORPUS_HINTS):
        return "corpus"
    if any(h in q for h in CAPABILITY_HINTS):
        return "capability"
    return None


async def answer_meta(conn, intent: str, tenant_id: int, pipeline: str) -> str:
    if intent == "greeting":
        return (
            "Hello. I answer questions about the documentation loaded into this system, "
            "and I cite the exact chunk each answer comes from.\n\n"
            "Ask me what documents I have, or try a question like "
            "*What is the default value of max_wal_size?*"
        )

    if intent == "capability":
        return (
            "I answer questions from a fixed document corpus using retrieval-augmented "
            "generation.\n\n"
            "**What I do**\n"
            "- Search the loaded documents for passages relevant to your question\n"
            "- Answer using only those passages, with a citation for each claim\n"
            "- Filter by product and version, so you can scope a question to one release\n"
            "- Tell you when the documents don't contain the answer\n\n"
            "**What I don't do**\n"
            "- Answer from general knowledge outside these documents\n"
            "- Browse the web\n\n"
            "Two pipelines are available: **v0** is a deliberately naive baseline, "
            "**v1** is the hardened version. Switch between them to compare."
        )

    # corpus — read the real inventory rather than describing it from memory
    cur = await conn.execute(
        """
        SELECT product, version, COUNT(DISTINCT document_id) AS docs, COUNT(*) AS chunks
        FROM chunks
        WHERE tenant_id = %s AND pipeline = %s
        GROUP BY product, version
        ORDER BY product, version
        """,
        (tenant_id, pipeline),
    )
    rows = await cur.fetchall()
    if not rows:
        return "No documents are currently loaded."

    lines = [f"- **{r[0]} {r[1]}** — {r[2]} document(s), {r[3]:,} chunks" for r in rows]
    total = sum(r[3] for r in rows)
    return (
        "I have the following loaded:\n\n"
        + "\n".join(lines)
        + f"\n\n{total:,} searchable chunks in total. "
        "Two versions of each product are included deliberately — near-identical "
        "wording across versions is the hardest retrieval problem here."
    )
