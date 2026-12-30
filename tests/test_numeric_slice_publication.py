"""Check the live view after the optional HTTP encoders have finished."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

from fastapi.testclient import TestClient
import numpy as np
from pydicom import dcmread
import pytest

from app.api.routes import view as route
from app.core.workspace import WORKSPACE_HEADER
from app.main import fastapi_app
from app.schemas.dicom import LoadFolderRequest
from app.services.series_registry import series_registry
from app.services.slice_service import NumericSlice
from app.services.view_registry import view_registry
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


@pytest.fixture
def client():
    _clear_viewer_state()
    try:
        yield TestClient(fastapi_app)
    finally:
        _clear_viewer_state()


@pytest.mark.parametrize("kind", ["Stack", "AX"])
@pytest.mark.parametrize("coding", ["identity", "gzip"])
@pytest.mark.parametrize("edit, expected", [("replace", 409), ("restore", 409), ("close", 404), ("same", 200)])
def test_source_revision_after_encoding(client, tmp_path, monkeypatch, kind, coding, edit, expected):
    files = write_ct_series(tmp_path, np.zeros((3, 137, 149), dtype="<i2")).paths
    def register():
        return series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list[0].series_id
    sid = register()
    view = create_view(sid, kind)
    payload = dict(protocol="slice-v1", viewId=view.view_id)
    if kind == "Stack":
        payload["sliceIndex"] = 0

    def fetch():
        return client.post("/api/v1/view/slice", json=payload,
                           headers={WORKSPACE_HEADER: view.workspace_id, "Accept-Encoding": coding})

    initial = fetch()
    assert initial.status_code == 200
    ready, release = Event(), Event()
    original = route.gzip.compress if coding == "gzip" else NumericSlice.http_bytes

    def late(*args, **kwargs):
        encoded = original(*args, **kwargs)
        ready.set()
        assert release.wait(5)
        return encoded

    with monkeypatch.context() as patch, ThreadPoolExecutor(max_workers=1) as pool:
        if coding == "gzip":
            patch.setattr(route, "gzip", SimpleNamespace(compress=late))
        else:
            patch.setattr(NumericSlice, "http_bytes", late)
        pending = pool.submit(fetch)
        try:
            assert ready.wait(5)
            if edit == "close":
                view_registry.delete(view.view_id, view.workspace_id)
            elif edit == "same":
                assert register() == sid
            else:
                data = files[0].read_bytes()
                ds = dcmread(files[0])
                ds.PixelData = (ds.pixel_array + 123).astype("<i2").tobytes()
                ds.save_as(files[0], enforce_file_format=True)
                assert register() == sid
                if edit == "restore":
                    files[0].write_bytes(data)
                    assert register() == sid
        finally:
            release.set()
        result = pending.result()
    assert result.status_code == expected
    if expected == 200:
        assert result.content == initial.content
    else:
        assert "x-slice-frame-id" not in result.headers
        assert str(tmp_path) not in result.text and sid not in result.text
    if edit != "close":
        retry = fetch()
        assert retry.status_code == 200
        assert (initial.headers["x-slice-frame-id"] == retry.headers["x-slice-frame-id"]) == (edit != "replace")
