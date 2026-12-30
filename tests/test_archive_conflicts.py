"""A second selection must not silently resolve different pixels for one referenced SOP."""

from shutil import copyfile
from zipfile import ZipFile

import pytest
from fastapi.testclient import TestClient
from pydicom import dcmread

from app.api.routes.dicom import dicom_upload_service
from app.main import fastapi_app
from tests.test_retained_upload import current_sources, files, registered, upload  # noqa: F401


def altered(path, root):
    doc = dcmread(path)
    doc.PixelData = bytes(len(doc.PixelData))
    target = root / path.name
    doc.save_as(target, enforce_file_format=True)
    assert target.read_bytes() != path.read_bytes()
    return target


def archive(path, sources):
    with ZipFile(path, "w") as builder:
        for source in sources:
            builder.write(source, source.name)
    return path


def local(path, revision, sequence, expected=200):
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": "owner"})
    try:
        response = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(path)},
                               headers={"X-DicomVision-Registration": f"viewer:{sequence}:{revision}"})
    finally:
        client.close()
    assert response.status_code == expected, response.text[:250]
    return response.json()


def sessions():
    return {path for path in dicom_upload_service._upload_root.glob("*") if path.is_dir()}


@pytest.mark.parametrize("transport", ["zip", "renamed", "local-zip"])
@pytest.mark.parametrize("one_archive", [True, False])
def test_partial_archive_preserves_both_sources_and_full_archive_recovers_id(
    files, tmp_path, transport, one_archive,
):
    def select(paths, revision, seq, expected=200):
        name = "renamed.zip" if transport == "renamed" and seq > 2 else "volume.zip"
        zipped = archive(tmp_path / name, paths)
        if transport == "local-zip":
            return local(zipped, revision, seq, expected)
        return upload([zipped], revision=revision, sequence=seq, expected=expected)

    other = altered(files[-1], tmp_path)
    original = files[-3:]
    if one_archive:
        original += [other.rename(tmp_path / "alternate.dcm")]
    first = select(original, "0", 1)
    sid = first["seriesId"]
    revision = first["registrationRevision"]
    if not one_archive:
        second = select([other], revision, 2)
        revision = second["registrationRevision"]
        assert second["seriesId"] != sid
        assert registered(second["seriesId"]).ambiguous_sop_instance_uids
    assert registered(sid).ambiguous_sop_instance_uids == {dcmread(files[-1]).SOPInstanceUID}
    before = current_sources()
    dirs = sessions()
    for _ in range(2):
        denied = select(files[-2:-1], revision, 3, 409)
        assert denied["detail"] == {"code": "upload-source-conflict"}
        assert current_sources() == before and sessions() == dirs
    # Failed selections do not consume the active registration revision.
    for seq in (3, 4):
        retry = select(original[::-1], revision, seq)
        assert retry["seriesId"] == sid and not retry["retiredMaskSeriesIds"]
        assert not retry["changedSeriesIds"]
        assert [(s["seriesId"], s["instanceCount"]) for s in retry["seriesList"]] == [(sid, len(original))]
        assert current_sources() == before and sessions() == dirs
        revision = retry["registrationRevision"]


@pytest.mark.parametrize("first,second,third", [
    ("direct", "direct", "mixed"), ("mixed", "mixed", "direct"),
    ("direct", "direct", "local"), ("local", "local", "direct"),
    ("local", "local", "local"),
])
def test_an_unrelated_archive_or_local_directory_cannot_clear_a_conflict(
    files, tmp_path, first, second, third,
):
    def select(mode, paths, revision, seq, expected=200):
        root = tmp_path / f"selection-{seq}"
        root.mkdir()
        if mode == "local":
            for source in paths:
                copyfile(source, root / source.name)
            return local(root, revision, seq, expected)
        if mode == "mixed":
            paths = [*paths, archive(root / "another.zip", files[:1])]
        return upload(paths, sequence=seq, revision=revision, expected=expected)

    initial = select(first, files[-3:], "0", 1)
    other = altered(files[-1], tmp_path)
    selection = select(second, [other], initial["registrationRevision"], 2)
    before = current_sources()
    dirs = sessions()
    assert sum(bool(item[1]) for item in before.values()) == 2
    denied = select(third, files[-2:-1], selection["registrationRevision"], 3, 409)
    assert denied["detail"] == {"code": "upload-source-conflict"}
    assert current_sources() == before and sessions() == dirs


def test_rescanning_same_local_directory_after_correction_releases_conflict(files, tmp_path):
    root = tmp_path / "selected"
    root.mkdir()
    for path in files[-3:]:
        copyfile(path, root / path.name)
    extra = altered(files[-1], tmp_path).rename(root / "alternate.dcm")
    first = local(root, "0", 1)
    sid = first["seriesId"]
    assert registered(sid).ambiguous_sop_instance_uids
    extra.unlink()
    corrected = local(root, first["registrationRevision"], 2)
    assert corrected["seriesId"] == sid
    assert not registered(sid).ambiguous_sop_instance_uids
    assert len(registered(sid).instances) == 3
