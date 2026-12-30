"""Check the wire bytes and the decoded payload for absolute slice transfers."""
from random import Random
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from app.api.routes import view


@pytest.mark.parametrize(("coding", "compressed"), [
    ("gzip, deflate, br", True),
    ("br, GZIP; q=0.8", True),
    ("gzip;q=0, *;q=1", False),
    ("identity", False),
    ("*", False),
    ("x-other-gzip", False),
    ("gzip;q=1.1", False),
    ("gzip;q=0.1234", False),
    ("gzip;q=0.5, gzip;q=0", False),
    ("gzip;q=0.1, identity;q=1", False),
    ("", False),
])
def test_stack_slice_negotiates_gzip_without_changing_pixels_or_frame_id(monkeypatch, coding, compressed):
    # Include zeros and arbitrary byte patterns. Content decoding must be
    # lossless for NaNs, sample values, header length and metadata alike.
    raw = bytes(range(256)) * 4096
    frame = SimpleNamespace(header=SimpleNamespace(frame_id="id0"), http_bytes=lambda: raw)
    monkeypatch.setattr(view, "request_slice", lambda *_: frame)
    app = FastAPI()
    app.include_router(view.router)
    with TestClient(app) as client:
        response = client.post("/view/slice", json={"viewId": "a", "sliceIndex": 7},
                               headers={"Accept-Encoding": coding})
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/vnd.dicomvision.slice-v1"
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-slice-frame-id"] == "id0"
    assert response.content == raw
    assert response.headers.get("content-encoding") == ("gzip" if compressed else None)
    assert "accept-encoding" in response.headers["vary"].lower()
    if compressed:
        assert int(response.headers["content-length"]) < len(raw) // 10
    else:
        assert int(response.headers["content-length"]) == len(raw)


@pytest.mark.parametrize(("size", "noisy", "attempted"), [
    (64 * 1024 - 1, False, False),
    (64 * 1024, True, True),
    (5 * 1024 * 1024 + 1, False, False),
])
def test_slice_encoding_skips_out_of_budget_bodies_and_discards_poor_compression(
        monkeypatch, size, noisy, attempted):
    raw = Random(243).randbytes(size) if noisy else bytes(size)
    frame = SimpleNamespace(header=SimpleNamespace(frame_id="id1"), http_bytes=lambda: raw)
    monkeypatch.setattr(view, "request_slice", lambda *_: frame)
    calls = []
    compress = view.gzip.compress

    def record(data, **kwargs):
        calls.append(len(data))
        return compress(data, **kwargs)

    monkeypatch.setattr(view.gzip, "compress", record)
    app = FastAPI()
    app.include_router(view.router)
    with TestClient(app) as client:
        response = client.post("/view/slice", json={"viewId": "a", "sliceIndex": 4},
                               headers={"Accept-Encoding": "gzip"})
    assert response.status_code == 200
    assert response.content == raw
    assert "content-encoding" not in response.headers
    assert calls == ([size] if attempted else [])


@pytest.mark.parametrize(("coding", "size", "status"), [
    ("gzip, identity;q=0", 1024, 200),
    ("gzip, *;q=0", 128 * 1024, 200),
    ("*;q=0.5, identity;q=0", 128 * 1024, 200),
    ("gzip;q=0, identity;q=0", 1024, 406),
    ("br, *;q=0", 1024, 406),
    ("*;q=0.5, gzip;q=0, identity;q=0", 128 * 1024, 406),
    ("gzip, identity;q=0", 5 * 1024 * 1024 + 1, 406),
])
def test_identity_refusal_never_returns_raw_pixels(monkeypatch, coding, size, status):
    raw = Random(52).randbytes(size)
    frame = SimpleNamespace(header=SimpleNamespace(frame_id="id2"), http_bytes=lambda: raw)
    monkeypatch.setattr(view, "request_slice", lambda *_: frame)
    app = FastAPI()
    app.include_router(view.router)
    with TestClient(app) as client:
        response = client.post("/view/slice", json={"viewId": "a", "sliceIndex": 8},
                               headers={"Accept-Encoding": coding})
    assert response.status_code == status
    assert response.headers["cache-control"] == "no-store"
    assert "accept-encoding" in response.headers["vary"].lower()
    if status == 200:
        assert response.headers["content-encoding"] == "gzip"
        assert response.content == raw
    else:
        assert not response.content and "x-slice-frame-id" not in response.headers
