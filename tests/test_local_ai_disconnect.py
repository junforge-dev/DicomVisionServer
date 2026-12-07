import asyncio
from threading import Event

import pytest
from starlette.requests import Request


@pytest.mark.parametrize('end', ['disconnect', 'server-cancel'])
def test_only_the_ending_request_stops_and_waits_for_its_worker(end):
    from app.api.local_ai_disconnect import run_until_disconnect

    async def exercise():
        channels = [asyncio.Queue(), asyncio.Queue()]
        started = [Event(), Event()]
        cleaned = [Event(), Event()]
        release = Event()

        def work(i, cancel):
            started[i].set()
            try:
                while not cancel.wait(.01):
                    if release.is_set():
                        return 'done'
                return 'stopped'
            finally:
                cleaned[i].set()

        tasks = []
        for i, q in enumerate(channels):
            await q.put({'type': 'http.request', 'body': b'', 'more_body': False})
            request = Request({'type':'http'}, receive=q.get)
            tasks.append(asyncio.create_task(run_until_disconnect(request, lambda event, i=i: work(i, event))))
        try:
            for signal in started:
                assert await asyncio.to_thread(signal.wait, 3)
            if end == 'disconnect':
                await channels[0].put({'type':'http.disconnect'})
                assert await asyncio.wait_for(tasks[0], 3) == 'stopped'
            else:
                tasks[0].cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(tasks[0], 3)
            assert cleaned[0].is_set() and not cleaned[1].is_set()
        finally:
            release.set()
            await asyncio.gather(*tasks, return_exceptions=True)
        assert tasks[1].result() == 'done'

    asyncio.run(exercise())
