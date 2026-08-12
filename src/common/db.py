from contextlib import asynccontextmanager

from psycopg_pool import AsyncConnectionPool

from src.common.settings import settings

_pool: AsyncConnectionPool | None = None


async def open_pool() -> None:
    global _pool
    _pool = AsyncConnectionPool(settings.database_url, min_size=1, max_size=10, open=False)
    await _pool.open()
    await _pool.wait()


async def close_pool() -> None:
    if _pool:
        await _pool.close()


@asynccontextmanager
async def get_conn():
    if _pool is None:
        raise RuntimeError("pool not initialised")
    async with _pool.connection() as conn:
        yield conn