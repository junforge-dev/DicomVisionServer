"""The browser may abandon an absolute Stack request before its bytes are needed."""
import asyncio
import json
from threading import Event
from types import SimpleNamespace

from fastapi import FastAPI
import pytest

from app.api.routes import view


@pytest.mark.parametrize("disconnect", ["queued", "sampling", "encoding", "never"])
def test_abandoned_slice_skips_remaining_work_without_canceling_the_next_request(monkeypatch, disconnect):
    app = FastAPI()
    app.include_router(view.router)
    sampled, packed = [], []
    started = Event()
    delivered = Event()
    compress = view.gzip.compress

    def encode(data, **kwargs):
        if disconnect == "encoding":
            started.set()
            assert delivered.wait(3), "disconnect was not observed during compression"
        return compress(data, **kwargs)

    monkeypatch.setattr(view.gzip, "compress", encode)

    def sample(service, payload, workspace_id):
        ident = payload.request_id
        sampled.append(ident)
        if ident == "old" and disconnect == "sampling":
            started.set()
            assert delivered.wait(3), "disconnect was not observed during sampling"

        def pack():
            packed.append(ident)
            if ident == "old" and disconnect == "encoding":
                return ident.encode() * 32768
            return ident.encode()

        return SimpleNamespace(header=SimpleNamespace(frame_id=ident), http_bytes=pack)
    monkeypatch.setattr(view, "request_slice", sample)

    async def request(ident):
        body = json.dumps({"viewId": "stack", "requestId": ident, "sliceIndex": 2}).encode()
        messages = asyncio.Queue()
        messages.put_nowait({"type": "http.request", "body": body, "more_body": False})
        if ident == "old" and disconnect == "queued":
            messages.put_nowait({"type": "http.disconnect"})
        sent = []

        async def receive():
            if messages.empty() and ident == "old" and disconnect in ("sampling", "encoding"):
                assert await asyncio.to_thread(started.wait, 3)
                # Let the disconnect reach the watcher before returning the sampled frame.
                asyncio.get_running_loop().call_soon(delivered.set)
                return {"type": "http.disconnect"}
            return await messages.get()

        async def send(message):
            sent.append(message)

        scope = {"type": "http", "method": "POST", "path": "/view/slice", "query_string": b"",
                 "headers": [(b"content-type", b"application/json"), (b"accept-encoding", b"gzip")]}
        await app(scope, receive, send)
        return sent

    async def exercise():
        first = await request("old")
        second = await request("new")
        assert second[0]["status"] == 200
        assert second[1]["body"] == b"new"
        assert dict(second[0]["headers"])[b"x-slice-frame-id"] == b"new"
        if disconnect == "never":
            assert first[0]["status"] == 200
            assert first[1]["body"] == b"old"
        else:
            assert first[1]["body"] == b""

    asyncio.run(exercise())
    assert sampled == (["new"] if disconnect == "queued" else ["old", "new"])
    assert packed == (["old", "new"] if disconnect in ("never", "encoding") else ["new"])
