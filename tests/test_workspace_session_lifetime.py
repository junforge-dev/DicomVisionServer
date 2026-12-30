"""Only a newly declared, completely idle browser session may be reclaimed."""
import asyncio
from concurrent.futures import Future
from threading import Event
from uuid import uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.core.workspace import WORKSPACE_HEADER
from app.main import fastapi_app, sio
from app.schemas.dicom import LoadFolderRequest
from app.services import workspace_activity
from app.services.series_registry import series_registry
from app.services.workspace_activity import workspace_activity_service as activity
from tests.support.dicom_phantoms import write_ct_series


URL = "/api/v1/workspace/stats"
LIFETIME = "X-DicomVision-Workspace-Lifetime"


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(workspace_activity, "monotonic", lambda: now[0])
    return now


@pytest.fixture
def owner(clock):
    key = "optin-" + uuid4().hex
    yield key
    activity.release(key)


def visit(owner, lifetime="session"):
    headers = {WORKSPACE_HEADER: owner}
    if lifetime is not None:
        headers[LIFETIME] = lifetime
    reply = TestClient(fastapi_app).get(URL, headers=headers)
    assert reply.status_code == 200
    assert reply.json()["workspaceId"] == owner


def seen(owner):
    return activity.stats(owner)["lastSeenAt"] is not None


@pytest.mark.parametrize("order", [
    (None, "session"), ("session", None, "session"), ("user", "session"), ("session", "SESSION"),
])
def test_http_persistent_owner_never_downgrades(owner, clock, order):
    for marker in order:
        visit(owner, marker)
    clock[0] += 10_000
    activity.collect_idle(1800)
    assert seen(owner)


def test_passive_images_only_renew_and_expiry_is_not_the_upload_file_timer(owner, clock):
    client = TestClient(fastapi_app)
    visit(owner)
    clock[0] += 1799
    assert client.get(URL, params={"workspaceId": owner}).status_code == 200
    clock[0] += 1799
    activity.collect_idle(1800)
    assert seen(owner)
    clock[0] += 2
    activity.collect_idle(0)
    assert seen(owner)
    activity.collect_idle(1800)
    assert not seen(owner)
    assert owner not in activity._leases
    assert owner not in activity._release_locks
    # A query-only owner never opts in, even with a stray lifetime header.
    assert client.get(URL, params={"workspaceId": owner}, headers={LIFETIME: "session"}).status_code == 200
    visit(owner)
    clock[0] += 1801
    activity.collect_idle(1800)
    assert seen(owner)


def test_uncertain_ownership_is_retained_without_logging_identifiers(owner, clock, monkeypatch, caplog):
    def unavailable(key):
        raise RuntimeError(key)

    monkeypatch.setattr(workspace_activity, "_registered", unavailable)
    visit(owner)
    clock[0] += 3600
    activity.collect_idle(60)
    assert seen(owner)
    assert owner not in caplog.text


def test_aborted_request_does_not_strand_a_session(owner, clock):
    from app.api.workspace import WorkspaceLeaseMiddleware

    visit(owner)

    async def cancelled(scope, receive, send):
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(WorkspaceLeaseMiddleware(cancelled)({
            "type": "http", "method": "POST", "root_path": "/viewer", "path": "/viewer/api/v1/dicom/upload",
            "headers": [(WORKSPACE_HEADER.lower().encode(), owner.encode()), (LIFETIME.lower().encode(), b"session")],
        }, None, None))
    clock[0] += 3600
    activity.collect_idle(60)
    assert not seen(owner)


def test_default_workspace_is_never_transient(clock):
    tracker = workspace_activity.WorkspaceActivityService()
    key = asyncio.run(tracker.enter("default", session=True))
    tracker.touch(key)
    tracker.leave(key)
    clock[0] += 3600
    assert tracker.collect_idle(60) == 0
    assert "default" not in tracker._leases


def test_already_registered_source_before_first_marked_request(owner, clock, tmp_path):
    image = write_ct_series(tmp_path, np.arange(27).reshape(3, 3, 3))
    originals = [p.read_bytes() for p in image.paths]
    sid = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)), owner).series_id
    visit(owner)
    clock[0] += 3600
    activity.collect_idle(60)
    assert series_registry.get(sid, workspace_id=owner)
    assert [p.read_bytes() for p in image.paths] == originals


def test_real_release_of_temporary_registration_never_deletes_user_files(owner, clock, tmp_path):
    image = write_ct_series(tmp_path, np.arange(27).reshape(3, 3, 3))
    originals = [p.read_bytes() for p in image.paths]
    visit(owner)
    series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)), owner)
    project = tmp_path / "project.dvs"
    project.write_bytes(b"saved")
    clock[0] += 3600
    activity.collect_idle(60)
    assert not series_registry.list_all(workspace_id=owner)
    assert [p.read_bytes() for p in image.paths] == originals
    assert project.read_bytes() == b"saved"


@pytest.mark.parametrize("other_lifetime", ["session", None])
def test_two_sockets_reconnect_and_persistent_upgrade(owner, clock, monkeypatch, other_lifetime):
    socket = sio.handlers["/"]

    async def emit(*args, **kwargs):
        pass

    monkeypatch.setattr(sio, "emit", emit)

    async def connect(sid, marker="session"):
        auth = {"workspaceId": owner}
        if marker:
            auth["workspaceLifetime"] = marker
        await socket["connect"](sid, {}, auth)

    async def run():
        await connect("first")
        await connect("second")
        await socket["disconnect"]("first")
        clock[0] += 3600
        activity.collect_idle(1800)
        assert seen(owner)
        await socket["disconnect"]("second")
        clock[0] += 1700
        await connect("rebound", other_lifetime)
        await socket["disconnect"]("rebound")
        clock[0] += 1799
        activity.collect_idle(1800)
        assert seen(owner)
        clock[0] += 1
        activity.collect_idle(1800)
        assert seen(owner) is (other_lifetime is None)

    asyncio.run(run())


def test_ongoing_stream_and_detached_job_each_receive_full_grace(owner, clock):
    from app.api.workspace import WorkspaceLeaseMiddleware

    visit(owner)
    job = Future()

    async def stream(scope, receive, send):
        clock[0] += 3600
        assert activity.collect_idle(60) == 0
        activity.protect(owner, job)
        assert seen(owner)

    async def run():
        await WorkspaceLeaseMiddleware(stream)({
            "type": "http", "method": "POST", "path": "/api/v1/dicom/upload",
            "headers": [(WORKSPACE_HEADER.lower().encode(), owner.encode()), (LIFETIME.lower().encode(), b"session")],
        }, None, None)

    asyncio.run(run())
    clock[0] += 3600
    activity.collect_idle(60)
    assert seen(owner)
    job.set_result(None)
    clock[0] += 59
    activity.collect_idle(60)
    assert seen(owner)
    clock[0] += 1
    activity.collect_idle(60)
    assert not seen(owner)


@pytest.mark.parametrize("job", ["local", "statistics"])
def test_busy_workspace_gets_a_new_idle_window(owner, clock, monkeypatch, job):
    from app.services.local_ai import jobs
    from app.services.segmentation.statistics import mask_statistics

    visit(owner)
    busy = {owner}
    if job == "local":
        monkeypatch.setattr(jobs, "has_pending_workspace_job", busy.__contains__)
    else:
        monkeypatch.setattr(mask_statistics, "workspace_busy", busy.__contains__)
    clock[0] += 3600
    activity.collect_idle(60)
    assert seen(owner)
    busy.clear()
    clock[0] += 59
    activity.collect_idle(60)
    assert seen(owner)
    clock[0] += 1
    activity.collect_idle(60)
    assert not seen(owner)


@pytest.mark.parametrize("kind", ["metadata", "tag", "wado", "dimse"])
def test_queued_job_then_running_job_remain_pinned_after_disconnect(
    owner, clock, kind, monkeypatch, tmp_path,
):
    from app.schemas.dicom import DicomDeidentifyRequest, DicomTagModifyRequest
    from app.services.dicom_deidentify_job_service import DicomDeidentifyJobService
    from app.services.dicom_tag_job_service import DicomTagModifyJobService
    from app.services.pacs_dimse_job_service import PacsDimseDownloadJobService
    from app.services.pacs_wado_job_service import PacsWadoDownloadJobService

    service = {
        "metadata": lambda: DicomDeidentifyJobService(temp_root=tmp_path),
        "tag": lambda: DicomTagModifyJobService(temp_root=tmp_path),
        "wado": lambda: PacsWadoDownloadJobService(cache_root=tmp_path, start_cleanup_worker=False),
        "dimse": lambda: PacsDimseDownloadJobService(cache_root=tmp_path, start_cleanup_worker=False),
    }[kind]()
    visit(owner)
    start, running, finish = Event(), Event(), Event()
    payload = object()
    if kind in {"metadata", "tag"}:
        folder = tmp_path / "source"
        write_ct_series(folder, np.arange(27).reshape(3, 3, 3))
        sid = series_registry.load_folder(LoadFolderRequest(folderPath=str(folder)), owner).series_id
        payload = (DicomDeidentifyRequest(seriesId=sid, fieldKeys=["datesAndTimes"]) if kind == "metadata"
                   else DicomTagModifyRequest(seriesId=sid, tagPath=["00100020"], value="edited"))

    def work(*_):
        running.set()
        assert finish.wait(5)

    # Use the production scheduling and callback, replacing only the actual
    # network or disk activity so the boundary can be observed deterministically.
    monkeypatch.setattr(service, "_run_job", work)
    from concurrent.futures import ThreadPoolExecutor

    service._executor.shutdown(wait=True)
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(service, "_executor", executor)
        executor.submit(start.wait, 5)
        try:
            service.create_job(payload, workspace_id=owner)
            clock[0] += 3600
            activity.collect_idle(60)
            assert not running.is_set() and seen(owner)
            start.set()
            assert running.wait(2)
            clock[0] += 3600
            activity.collect_idle(60)
            assert seen(owner)
        finally:
            start.set()
            finish.set()
    clock[0] += 59
    activity.collect_idle(60)
    assert seen(owner)
    clock[0] += 1
    activity.collect_idle(60)
    assert not seen(owner)


def test_expiry_cannot_release_a_connection_admitted_during_teardown(owner, clock, monkeypatch):
    visit(owner)
    started, proceed = Event(), Event()
    original = activity._release

    def blocked(key):
        if key == owner:
            started.set()
            assert proceed.wait(5)
        return original(key)

    monkeypatch.setattr(activity, "_release", blocked)
    clock[0] += 3600

    async def run():
        collector = asyncio.create_task(asyncio.to_thread(activity.collect_idle, 60))
        assert await asyncio.to_thread(started.wait, 3)
        waiting = asyncio.create_task(activity.enter(owner, session=False))
        try:
            await asyncio.sleep(0)
            assert not waiting.done()
            other = await activity.enter("unrelated", session=True)
            activity.leave(other)
        finally:
            proceed.set()
        assert await collector == 1
        assert await waiting == owner
        activity.touch(owner)
        activity.leave(owner)

    asyncio.run(run())
    clock[0] += 3600
    activity.collect_idle(60)
    assert seen(owner)
