from contextlib import asynccontextmanager

from psycopg_pool import AsyncConnectionPool

from src.common.settings import settings

_pool: AsyncConnectionPool | None = None

_pool_ro: AsyncConnectionPool | None = None


async def open_pool() -> None:
    global _pool, _pool_ro
    _pool = AsyncConnectionPool(settings.database_url, min_size=1, max_size=10, open=False)
    await _pool.open()
    await _pool.wait()

    # Separate pool for generated SQL. Small, because the SQL route is a
    # fraction of traffic and a runaway query should not exhaust connections
    # the main path needs.
    if settings.database_url_ro:
        _pool_ro = AsyncConnectionPool(settings.database_url_ro, min_size=1, max_size=3, open=False)
        await _pool_ro.open()
        await _pool_ro.wait()


async def close_pool() -> None:
    if _pool:
        await _pool.close()


@asynccontextmanager
async def get_conn():
    if _pool is None:
        raise RuntimeError("pool not initialised")
    async with _pool.connection() as conn:
        yield conn


@asynccontextmanager
async def get_ro_conn():
    """Read-only connection for generated SQL. Falls back to nothing rather
    than to the privileged pool — a missing RO config should fail loudly."""
    if _pool_ro is None:
        raise RuntimeError("DATABASE_URL_RO not configured")
    async with _pool_ro.connection() as conn:
        yield conn
