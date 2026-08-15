import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile

from src.agents.meta import answer_meta, classify
from src.api.schemas import Citation, QueryRequest, QueryResponse, UploadResponse
from src.common.db import close_pool, get_conn, open_pool
from src.common.settings import settings
from src.generation.answer import generate_answer
from src.retrieval.dense import dense_search


@asynccontextmanager
async def lifespan(app: FastAPI):
    await open_pool()
    Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
    yield
    await close_pool()


app = FastAPI(title="DocIntel", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health():
    async with get_conn() as conn:
        cur = await conn.execute("SELECT 1")
        await cur.fetchone()
    return {"status": "ok", "pipeline": settings.pipeline_version}


async def _tenant_id(conn, slug: str) -> int:
    cur = await conn.execute("SELECT id FROM tenants WHERE slug = %s", (slug,))
    row = await cur.fetchone()
    if not row:
        raise HTTPException(404, f"unknown tenant: {slug}")
    return row[0]


@app.post("/upload", response_model=UploadResponse)
async def upload(
    file: UploadFile = File(...),
    tenant_slug: str = Form("demo"),
    product: str | None = Form(None),
    version: str | None = Form(None),
):
    if not file.filename.lower().endswith((".pdf", ".md", ".txt")):
        raise HTTPException(400, "only .pdf, .md, .txt supported")

    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, f"file exceeds {settings.max_upload_mb}MB")

    dest = Path(settings.upload_dir) / f"{uuid.uuid4().hex}_{file.filename}"
    dest.write_bytes(data)

    async with get_conn() as conn:
        tid = await _tenant_id(conn, tenant_slug)
        cur = await conn.execute(
            """
            INSERT INTO documents (tenant_id, title, source_path, product, version, doc_type)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (tenant_id, source_path) DO UPDATE SET title = EXCLUDED.title
            RETURNING id
            """,
            (tid, file.filename, str(dest), product, version, dest.suffix.lstrip(".")),
        )
        doc_id = (await cur.fetchone())[0]

    return UploadResponse(
        document_id=doc_id,
        title=file.filename,
        tenant_slug=tenant_slug,
        status="stored",
    )


@app.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest):
    started = time.perf_counter()
    pipeline = req.pipeline or settings.pipeline_version

    intent = classify(req.question)

    async with get_conn() as conn:
        tid = await _tenant_id(conn, req.tenant_slug)

        if intent:
            answer = await answer_meta(conn, intent, tid, pipeline)
            return QueryResponse(
                answer=answer,
                citations=[],
                pipeline=pipeline,
                latency_ms=int((time.perf_counter() - started) * 1000),
            )
        chunks = await dense_search(
            conn,
            req.question,
            tid,
            pipeline,
            top_k=req.top_k,
            product=req.product,
            version=req.version,
        )

    # async with get_conn() as conn:
    #     tid = await _tenant_id(conn, req.tenant_slug)
    #     chunks = await dense_search(
    #         conn, req.question, tid, pipeline,
    #         top_k=req.top_k, product=req.product, version=req.version,
    #     )

    answer, usage = await generate_answer(req.question, chunks)

    return QueryResponse(
        answer=answer,
        citations=[
            Citation(
                chunk_id=c["chunk_id"],
                document_title=f"{c['product']} {c['version']}",
                page_number=c.get("page_number"),
                product=c.get("product"),
                version=c.get("version"),
                snippet=c["content"][:200],
            )
            for c in chunks
        ],
        pipeline=pipeline,
        latency_ms=int((time.perf_counter() - started) * 1000),
    )
