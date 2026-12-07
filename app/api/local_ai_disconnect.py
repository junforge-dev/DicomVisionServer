"""Supervise synchronous AI requests after their HTTP body has been consumed."""
import asyncio
from threading import Event

from starlette.concurrency import run_in_threadpool


async def run_until_disconnect(request, operation):
    cancel = Event()

    async def watch_connection():
        try:
            while (await request.receive())['type'] != 'http.disconnect':
                pass
        except (OSError, RuntimeError):
            pass
        cancel.set()

    watcher = asyncio.create_task(watch_connection())
    worker = asyncio.create_task(run_in_threadpool(operation, cancel))
    try:
        # Cancelling a threadpool await does not stop its child process. Keep
        # supervision alive until the operation releases its own reservation.
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        cancel.set()
        await asyncio.gather(asyncio.shield(worker), return_exceptions=True)
        raise
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
