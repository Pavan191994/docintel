from src.embeddings.embedder import embed_texts


async def dense_search(conn, question: str, tenant_id: int, pipeline: str,
                       top_k: int = 5, product: str | None = None,
                       version: str | None = None) -> list[dict]:
    """v0 retrieval: dense-only, no reranking, no threshold."""
    query_vec = str(embed_texts([question])[0])

    sql = """
        SELECT id, content, page_number, section, product, version,
               1 - (embedding <=> %s::vector) AS similarity
        FROM chunks
        WHERE tenant_id = %s AND pipeline = %s AND embedding IS NOT NULL
    """
    params: list = [query_vec, tenant_id, pipeline]

    if product:
        sql += " AND product = %s"
        params.append(product)
    if version:
        sql += " AND version = %s"
        params.append(version)

    # ORDER BY must use the raw distance expression or the HNSW index is skipped.
    sql += " ORDER BY embedding <=> %s::vector LIMIT %s"
    params += [query_vec, top_k]

    cur = await conn.execute(sql, params)
    rows = await cur.fetchall()
    return [
        {"chunk_id": r[0], "content": r[1], "page_number": r[2], "section": r[3],
         "product": r[4], "version": r[5], "similarity": float(r[6])}
        for r in rows
    ]