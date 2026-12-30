"""A late HTTP import cannot repopulate a released workspace."""
import asyncio
from uuid import uuid4

import httpx
import numpy as np
import pytest

from app.core.workspace import WORKSPACE_HEADER
from app.main import fastapi_app
from app.services.dicom_upload_service import dicom_upload_service
from app.services.series_registry import series_registry
from app.services.workspace_activity import workspace_activity_service as activity
from tests.support.dicom_phantoms import write_ct_series


@pytest.mark.parametrize("stage", ["multipart", "staged"])
@pytest.mark.parametrize("release", [False, True])
def test_upload_spanning_workspace_release_cannot_mix_with_reopened_series(
    stage, release, tmp_path, monkeypatch,
):
    owner = uuid4().hex
    headers = {WORKSPACE_HEADER: owner, "X-DicomVision-Workspace-Lifetime": "session"}
    old = write_ct_series(tmp_path / "old", np.arange(27).reshape(3, 3, 3))
    new = write_ct_series(tmp_path / "new", 100 + np.arange(27).reshape(3, 3, 3))
    uploads = tmp_path / "uploads"
    monkeypatch.setattr(dicom_upload_service, "_upload_root", uploads)

    async def run():
        ready, resume = asyncio.Event(), asyncio.Event()

        async def pause():
            ready.set()
            await asyncio.wait_for(resume.wait(), 5)

        original = dicom_upload_service._save_upload_file

        async def save(*args):
            result = await original(*args)
            if stage == "staged":
                await pause()
            return result

        monkeypatch.setattr(dicom_upload_service, "_save_upload_file", save)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=fastapi_app),
                                     base_url="http://test", headers=headers) as client:
            path = "/api/v1/dicom/upload"
            request = client.build_request("POST", path, files={"files": ("old.dcm", old.paths[0].read_bytes())})
            body = await request.aread()

            async def body_stream():
                yield body[:80]
                if stage == "multipart":
                    await pause()
                yield body[80:]

            pending = asyncio.create_task(client.post(path, content=body_stream(), headers=request.headers))
            try:
                await asyncio.wait_for(ready.wait(), 3)
                if release:
                    for _ in range(2):
                        assert (await client.post("/api/v1/workspace/release")).status_code == 200
                loaded = await client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(new.paths[0].parent)})
                assert loaded.status_code == 200
                current = loaded.json()["seriesList"][0]["seriesId"]
            finally:
                resume.set()
                response = await pending
            assert len(series_registry.list_all(owner)) == (1 if release else 2)
            assert response.status_code == (409 if release else 200)
            assert series_registry.get(current, owner).instances[0].path == new.paths[0]
            if release:
                assert not any(uploads.glob("*/*.dcm"))

    try:
        asyncio.run(run())
    finally:
        activity.release(owner)


def test_explicit_release_defers_only_same_workspace_reconnect(monkeypatch):
    from threading import Event
    from app.main import sio

    owner, other = uuid4().hex, uuid4().hex
    auth = {"workspaceId": owner, "workspaceLifetime": "session"}
    headers = {WORKSPACE_HEADER: owner, "X-DicomVision-Workspace-Lifetime": "session"}
    started, finish = Event(), Event()
    callbacks = sio.handlers["/"]
    original = activity._release
    events = {}

    async def emit(event, payload, *, to):
        if event == "connected":
            events[to] = payload["workspaceGeneration"]

    def blocked(key):
        if key == owner:
            started.set()
            assert finish.wait(5)
        return original(key)

    monkeypatch.setattr(sio, "emit", emit)
    monkeypatch.setattr(activity, "_release", blocked)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=fastapi_app), base_url="http://test") as client:
            await callbacks["connect"]("before-release", {}, auth)
            await callbacks["disconnect"]("before-release")
            await callbacks["connect"]("resumed", {}, auth)
            await callbacks["disconnect"]("resumed")
            assert events["before-release"] == events["resumed"]
            releasing = asyncio.create_task(client.post("/api/v1/workspace/release", headers=headers))
            try:
                assert await asyncio.to_thread(started.wait, 3)
                reconnect = asyncio.create_task(callbacks["connect"]("reopened", {}, auth))
                await asyncio.sleep(0)
                assert not reconnect.done()
                peer = await client.get("/api/v1/workspace/stats", headers={WORKSPACE_HEADER: other})
                assert peer.status_code == 200 and peer.json()["workspaceId"] == other
            finally:
                finish.set()
                assert (await releasing).status_code == 200
            await reconnect
            await callbacks["disconnect"]("reopened")
            assert events["reopened"] != events["before-release"]

    try:
        asyncio.run(run())
    finally:
        finish.set()
        activity.release(owner)
        activity.release(other)
