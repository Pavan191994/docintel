import asyncio

from src.common.db import close_pool, get_conn, open_pool
from src.retrieval.dense import dense_search


async def main():
    await open_pool()
    async with get_conn() as conn:
        for r in await dense_search(conn, 'What is the default value of max_wal_size?', 1, 'v0'):
            print(f"{r['similarity']:.3f}  {r['product']} {r['version']}  p{r['page_number']}")
            print('   ', r['content'][:150].replace(chr(10),' '), '\n')
    await close_pool()

asyncio.run(main())