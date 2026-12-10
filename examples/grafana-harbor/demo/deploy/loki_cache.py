"""A small shared cache between Grafana and Loki, so many viewers cost about as much as one.

Every viewer watches the same race, but each browser asks Loki for "the last hour, ending now" with
its own `now`. This rounds query times down to BUCKET seconds and answers repeats from memory for
that long, and viewers asking the same thing at once share one request to Loki.
"""

import asyncio
import os
import time

from aiohttp import ClientSession, web

UPSTREAM = os.environ.get("UPSTREAM", "http://backend:3100")
BUCKET = int(os.environ.get("BUCKET", "5"))
CACHED = ("/loki/api/v1/query_range", "/loki/api/v1/query")
TIME_PARAMS = ("start", "end", "time")

cache: dict[tuple, tuple[float, int, str, bytes]] = {}
pending: dict[tuple, asyncio.Future] = {}
counts = {"hit": 0, "shared": 0, "miss": 0, "passed": 0}
seen: list = []


def rounded(value: str) -> str:
    """Round a Loki timestamp (ns, or seconds with a fraction) down to the bucket."""
    try:
        if "." in value or len(value) <= 12:
            return str(int(float(value)) // BUCKET * BUCKET)
        step = BUCKET * 1_000_000_000
        return str(int(value) // step * step)
    except ValueError:
        return value  # RFC 3339 and the like: leave as is


async def fetch(session: ClientSession, request: web.Request, params: list[tuple[str, str]]):
    async with session.get(UPSTREAM + request.path, params=params) as r:
        return r.status, r.content_type, await r.read()


async def handle(request: web.Request) -> web.Response:
    session = request.app["session"]
    params = [(k, rounded(v) if k in TIME_PARAMS else v) for k, v in request.query.items()]
    if os.environ.get("DEBUG") and len(seen) < 5:
        seen.append((request.method, request.path_qs[:300]))
        print(seen[-1], flush=True)
    if request.method != "GET" or request.path not in CACHED:
        counts["passed"] += 1
        async with session.request(
            request.method,
            UPSTREAM + request.path_qs,
            data=await request.read(),
            headers={k: v for k, v in request.headers.items() if k.lower() not in ("host", "content-length")},
        ) as r:
            return web.Response(status=r.status, body=await r.read(), content_type=r.content_type)
    key = (request.path, tuple(sorted(params)))
    now = time.monotonic()
    if (hit := cache.get(key)) and hit[0] > now:
        counts["hit"] += 1
        status, ctype, body = hit[1:]
    elif key in pending:
        counts["shared"] += 1
        status, ctype, body = await asyncio.shield(pending[key])
    else:
        counts["miss"] += 1
        pending[key] = future = asyncio.get_running_loop().create_future()
        try:
            status, ctype, body = await fetch(session, request, params)
            future.set_result((status, ctype, body))
            if status == 200:
                cache[key] = (now + BUCKET, status, ctype, body)
        except Exception as e:
            future.set_exception(e)
            raise
        finally:
            pending.pop(key, None)
        if len(cache) > 5000:  # drop what's expired
            for k in [k for k, v in cache.items() if v[0] <= now]:
                del cache[k]
    return web.Response(status=status, body=body, content_type=ctype)


async def report():
    while True:
        await asyncio.sleep(60)
        print("last minute:", counts, flush=True)
        counts.update(dict.fromkeys(counts, 0))


async def start(app: web.Application):
    app["session"] = ClientSession()
    task = asyncio.create_task(report())
    yield
    task.cancel()
    await app["session"].close()


app = web.Application()
app.cleanup_ctx.append(start)
app.router.add_route("*", "/{tail:.*}", handle)

if __name__ == "__main__":
    web.run_app(app, port=3100, access_log=None)
