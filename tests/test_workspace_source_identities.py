import hashlib
import os
import shutil
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient

from app.core.workspace import WORKSPACE_HEADER
from app.main import fastapi_app
from app.schemas.dicom import LoadFolderRequest
from app.services import source_identities as identities
from app.services.series_registry import series_registry
from tests.support.dicom_phantoms import write_ct_series


URL = "/api/v1/workspace/source-identities"
client = TestClient(fastapi_app)


def register(folder, workspace="identity-test"):
    return series_registry.load_folder(LoadFolderRequest(folderPath=str(folder)), workspace).series_id


def post(ids, workspace="identity-test"):
    return client.post(URL, json={"seriesIds": ids}, headers={WORKSPACE_HEADER: workspace})


@pytest.fixture
def source(tmp_path):
    folder = tmp_path / "original"
    write_ct_series(folder, np.arange(12).reshape(3, 2, 2), file_order=(2, 0, 1))
    yield folder
    for workspace in ("identity-test", "identity-copy"):
        series_registry.clear(workspace)


def test_identity_is_full_ordered_file_content_not_registration(source, tmp_path):
    first = register(source)
    copy = shutil.copytree(source, tmp_path / "copy")
    second = register(copy, "identity-copy")
    other_dir = tmp_path / "other"
    write_ct_series(other_dir, np.ones((1, 2, 2)))
    other = register(other_dir)
    result = post([other, first])
    assert result.status_code == 200
    entries = result.json()["sources"]
    assert [e["seriesId"] for e in entries] == [other, first]
    # The phantom's physical slice order is files 2, 3, 1, not filename order.
    ordered = [source / f"IM{i:04d}.dcm" for i in (2, 3, 1)]
    expected = hashlib.sha256(b"DicomVision:ordered-dicom-files:v1\0" + b"".join(
        hashlib.sha256(p.read_bytes()).digest() for p in ordered
    )).hexdigest()
    assert entries[1] == {"seriesId": first, "instanceCount": 3, "fingerprint": expected}
    assert post([second], "identity-copy").json()["sources"] == [
        {"seriesId": second, "instanceCount": 3, "fingerprint": expected}
    ]
    assert post([second]).status_code == 404


@pytest.mark.parametrize("warm_cache", [False, True])
def test_changed_file_requires_reload_even_with_same_size_and_mtime(source, warm_cache):
    sid = register(source)
    if warm_cache:
        previous = post([sid]).json()["sources"][0]["fingerprint"]
    path = source / "IM0001.dcm"
    stamp = path.stat()
    with path.open("r+b") as stream:
        stream.seek(-1, os.SEEK_END)
        stream.write(b"\x7f")
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert post([sid]).status_code == 409
    assert register(source) == sid
    refreshed = post([sid])
    assert refreshed.status_code == 200
    if warm_cache:
        assert refreshed.json()["sources"][0]["fingerprint"] != previous
    path.unlink()
    assert post([sid]).status_code == 409


@pytest.mark.parametrize("body", [{}, {"seriesIds": []}, {"seriesIds": ["x"] * 129},
                                 {"seriesIds": [42]}, {"seriesIds": [""]},
                                 {"seriesIds": ["x"], "folderPath": "/tmp"}])
def test_only_explicit_bounded_ids(body):
    assert client.post(URL, json=body).status_code == 422


def test_hashing_is_on_demand_and_cached(source, monkeypatch):
    reads = []
    read = identities._read_digest

    def counted(path, stamp):
        reads.append(path)
        return read(path, stamp)

    monkeypatch.setattr(identities, "_read_digest", counted)
    monkeypatch.setattr(identities, "CHUNK_BYTES", 64)
    sid = register(source)
    assert not reads
    response = post([sid])
    assert response.status_code == 200
    assert len(reads) == 3
    assert post([sid]).json() == response.json()
    assert len(reads) == 3


@pytest.mark.parametrize("limit", ["MAX_INSTANCES", "MAX_BYTES"])
def test_resource_limits_apply_before_hashing(source, monkeypatch, limit):
    sid = register(source)
    monkeypatch.setattr(identities, limit, 2)
    monkeypatch.setattr(identities, "_read_digest", lambda *_: pytest.fail("Exceeded budget before hashing"))
    assert post([sid]).status_code == 413


def test_digest_cache_evicts_without_changing_result(source, monkeypatch):
    sid = register(source)
    monkeypatch.setattr(identities, "_digests", OrderedDict())
    monkeypatch.setattr(identities, "CACHE_ENTRIES", 2)
    result = post([sid])
    assert result.status_code == 200
    assert len(identities._digests) == 2
    assert post([sid]).json() == result.json()


def test_release_stops_further_file_reads(source, monkeypatch):
    sid = register(source)
    read = identities._read_digest
    reads = []

    def release_after_read(path, stamp):
        reads.append(path)
        digest = read(path, stamp)
        series_registry.clear("identity-test")
        return digest

    monkeypatch.setattr(identities, "_read_digest", release_after_read)
    assert post([sid]).status_code == 409
    assert len(reads) == 1
    assert post([sid]).status_code == 404


def test_virtual_and_document_series_are_ineligible(source, tmp_path):
    for i, path in enumerate(sorted(source.iterdir())):
        ds = pydicom.dcmread(path)
        ds.TemporalPositionIdentifier = 1 if i == 0 else 2
        ds.save_as(path)
    parent = register(source)
    phase = next(s for s in series_registry.list_all("identity-test") if s.is_virtual)
    assert post([parent]).status_code == 200
    assert post([parent, phase.series_id]).status_code == 422

    doc = tmp_path / "doc.dcm"
    ds.Modality = "SR"
    ds.SeriesInstanceUID = pydicom.uid.generate_uid()
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = pydicom.uid.BasicTextSRStorage
    del ds.PixelData
    ds.save_as(doc)
    assert post([register(doc)]).status_code == 422


@pytest.mark.parametrize("change", ["registration", "file"])
def test_batch_rechecked_after_last_file(source, monkeypatch, change):
    sid = register(source)
    records = series_registry.get(sid, "identity-test").instances
    read = identities._read_digest

    def change_at_end(path, stamp):
        digest = read(path, stamp)
        if path == records[-1].path:
            if change == "registration":
                assert register(source) == sid
            else:
                records[0].path.unlink()
        return digest

    monkeypatch.setattr(identities, "_read_digest", change_at_end)
    assert post([sid]).status_code == 409


def test_busy_work_is_not_queued_and_slot_is_released(source, monkeypatch):
    sid = register(source)
    copy = register(source, "identity-copy")
    entered, resume = Event(), Event()
    read = identities._read_digest

    def paused(path, stamp):
        entered.set()
        assert resume.wait(5)
        return read(path, stamp)

    monkeypatch.setattr(identities, "_read_digest", paused)
    with ThreadPoolExecutor(max_workers=1) as pool:
        result = pool.submit(post, [sid])
        try:
            assert entered.wait(5)
            assert post([sid]).status_code == 429
            monkeypatch.setattr(identities, "MAX_ACTIVE", 1)
            assert post([copy], "identity-copy").status_code == 429
        finally:
            resume.set()
        assert result.result().status_code == 200
    assert post([copy], "identity-copy").status_code == 200
