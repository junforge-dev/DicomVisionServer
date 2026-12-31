from base64 import b64decode
from io import BytesIO
from pathlib import Path

import highdicom as hd
import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydicom.sr.coding import Code
from pydicom.uid import generate_uid

from app.main import fastapi_app
from tests.support.dicom_phantoms import write_ct_series


@pytest.fixture
def phantom(tmp_path):
    k, j, i = np.indices((4, 9, 11))
    ct = write_ct_series(
        tmp_path / "source", 250 * k + 15 * j + i, file_order=(2, 1, 3, 0)
    )
    sources = []
    for path in ct.paths:
        d = pydicom.dcmread(path)
        d.PatientBirthDate = d.PatientSex = d.AccessionNumber = d.StudyTime = (
            d.StudyID
        ) = ""
        d.StudyDate = "20260101"
        d.SeriesNumber = 1
        d.save_as(path, enforce_file_format=True)
        sources.append(d)
    sources.sort(key=lambda d: d.ImagePositionPatient[2])
    masks = np.stack(
        (
            (k == 1) & (j >= 2) & (j <= 4) & (i >= 2) & (i <= 5),
            (k >= 1) & (k <= 2) & (j == 3) & (i >= 4) & (i <= 7),
        ),
        axis=-1,
    )
    code = Code("T-D0050", "SRT", "Tissue")
    seg = hd.seg.Segmentation(
        source_images=sources,
        pixel_array=masks.astype(np.uint8),
        segmentation_type="BINARY",
        segment_descriptions=[
            hd.seg.SegmentDescription(
                n,
                name,
                code,
                code,
                "MANUAL",
                tracking_id=name,
                tracking_uid=generate_uid(),
            )
            for n, name in enumerate(("First", "Second"), 1)
        ],
        series_instance_uid=generate_uid(),
        series_number=42,
        sop_instance_uid=generate_uid(),
        instance_number=1,
        manufacturer="Test",
        manufacturer_model_name="Test",
        software_versions="1",
        device_serial_number="0",
    )
    folder = tmp_path / "seg"
    folder.mkdir()
    seg.save_as(folder / "first.dcm", enforce_file_format=True)
    return tmp_path, seg, masks


@pytest.mark.parametrize("authority", ["1.2.3.4", "1.2.3.5", None])
def test_seg_reference_requires_matching_patient_authority(phantom, authority):
    from fastapi import HTTPException
    from app.schemas.dicom import LoadFolderRequest
    from app.services.dicom_seg_document import _resolve
    from app.services.series_registry import series_registry

    root, _, _ = phantom
    workspace = "seg-issuer"
    for path in root.glob("*/*.dcm"):
        ds = pydicom.dcmread(path)
        ds.IssuerOfPatientID = "local"
        code = authority if ds.Modality == "SEG" else "1.2.3.4"
        if code:
            item = pydicom.Dataset()
            item.UniversalEntityID, item.UniversalEntityIDType = code, "ISO"
            ds.IssuerOfPatientIDQualifiersSequence = [item]
        ds.save_as(path, enforce_file_format=True)
    try:
        series_registry.load_folder(LoadFolderRequest(folderPath=str(root)), workspace_id=workspace)
        doc = next(s for s in series_registry.list_all(workspace) if s.modality == "SEG")
        if authority == "1.2.3.4":
            assert _resolve(doc, 0, workspace)[0].modality == "CT"
        else:
            with pytest.raises(HTTPException) as error:
                _resolve(doc, 0, workspace)
            assert error.value.status_code == 409
    finally:
        series_registry.clear(workspace)


def register(root, workspace):
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": workspace})
    response = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(root)})
    assert response.is_success, response.text
    series = response.json()["seriesList"]
    seg = next(s for s in series if s["modality"] == "SEG")
    return client, f"/api/v1/dicom/seg/{seg['seriesId']}"


def test_seg_open_after_desktop_imports_selected_files_one_by_one(phantom):
    root, _, masks = phantom
    client = TestClient(fastapi_app, headers={"X-DicomVision-Workspace-Id": "seg-files"})
    for path in [*sorted((root / "source").glob("*.dcm")), root / "seg" / "first.dcm"]:
        response = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(path)})
        assert response.is_success, response.text
    sid = response.json()["seriesId"]
    opened = client.get(f"/api/v1/dicom/seg/{sid}/open")
    assert opened.is_success, opened.text
    assert opened.json()["slices"] == masks.shape[0]
    assert [s["voxelCount"] for s in opened.json()["segments"]] == [12, 8]


def test_open_slice_edit_export_and_isolation(phantom):
    root, seg, masks = phantom
    client, url = register(root, "seg-owner")
    result = client.get(url + "/open")
    assert result.status_code == 200, result.text
    doc = result.json()
    rev = doc["revision"]
    assert (doc["slices"], doc["rows"], doc["columns"]) == masks.shape[:3]
    assert [s["voxelCount"] for s in doc["segments"]] == [12, 8]
    assert (
        client.get(
            url + "/open", headers={"X-DicomVision-Workspace-Id": "other"}
        ).status_code
        == 404
    )
    for k in range(4):
        sl = client.get(
            url + "/slice", params={"sliceIndex": k, "revision": rev}
        ).json()
        image = np.array(Image.open(BytesIO(b64decode(sl["imagePngBase64"]))))
        assert image.shape == (9, 11)
        assert abs(int(image[3, 4]) - (250 * k + 15 * 3 + 4 + 1000) * 255 / 2000) < 1.1
        out = np.zeros((9, 11, 2), bool)
        for item in sl["segments"]:
            for r, start, end in item["runs"]:
                out[r, start:end, item["number"] - 1] = True
        np.testing.assert_array_equal(out, masks[k])
    edit = {
        "segmentNumber": 1,
        "sliceIndex": 0,
        "row": 0,
        "start": 1,
        "end": 4,
        "value": True,
    }
    payload = {"instanceIndex": 0, "revision": rev, "edits": [edit]}
    res = client.post(url + "/export", json=payload)
    assert res.status_code == 200, res.text[:200]
    assert res.headers["content-type"] == "application/dicom"
    d = pydicom.dcmread(BytesIO(res.content))
    assert d.SOPInstanceUID != seg.SOPInstanceUID and d.Manufacturer == "DicomVision"
    assert d.SoftwareVersions == fastapi_app.version
    assert [s.TrackingUID for s in d.SegmentSequence] == [
        s.TrackingUID for s in seg.SegmentSequence
    ]
    decoded = hd.seg.Segmentation.from_dataset(d)
    ordered = sorted(
        (
            pydicom.dcmread(p, stop_before_pixels=True)
            for p in (root / "source").glob("*.dcm")
        ),
        key=lambda h: h.ImagePositionPatient[2],
    )
    got = decoded.get_pixels_by_source_instance(
        [h.SOPInstanceUID for h in ordered], assert_missing_frames_are_empty=True
    )
    expected = masks.copy()
    expected[0, 0, 1:4, 0] = True
    np.testing.assert_array_equal(got, expected)
    assert (
        client.post(url + "/export", json={**payload, "revision": "f" * 64}).status_code
        == 409
    )
    assert (
        client.post(
            url + "/export", json={**payload, "edits": [{**edit, "end": 12}]}
        ).status_code
        == 422
    )
    assert (
        client.post(
            url + "/export",
            json={
                **payload,
                "edits": [
                    dict(edit, sliceIndex=1, row=j, start=0, end=11, value=False)
                    for j in range(9)
                ],
            },
        ).status_code
        == 422
    )
    assert client.get(url + "/open").json()["segments"] == doc["segments"]
    Path(ordered[0].filename).touch()
    assert (
        client.get(
            url + "/slice", params={"sliceIndex": 0, "revision": rev}
        ).status_code
        == 409
    )


def test_seg_root_class_conflict_cannot_override_valid_frame_references(phantom):
    from pydicom.uid import MRImageStorage

    root, seg, _ = phantom
    refs = seg.ReferencedSeriesSequence[0].ReferencedInstanceSequence
    refs[0].ReferencedSOPClassUID = MRImageStorage
    seg.save_as(root / "seg" / "first.dcm", enforce_file_format=True)
    client, url = register(root, "seg-conflicting-class")
    assert client.get(url + "/open").status_code == 409


@pytest.mark.parametrize("initially_nested", [False, True])
def test_selecting_multiple_seg_files_keeps_the_first_instance(phantom, initially_nested):
    root, seg, _ = phantom
    workspace = f"seg-selected-files-{initially_nested}"
    if initially_nested:
        client, url = register(root, workspace)
    else:
        client, url = register(root / "seg" / "first.dcm", workspace)
        result = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(root / "source")})
        assert result.is_success
    path = root / "seg" / "second.dcm"
    seg.SOPInstanceUID = seg.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    seg.InstanceNumber = 2
    seg.SegmentSequence[0].SegmentLabel = "Other"
    seg.save_as(path, enforce_file_format=True)
    result = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(path)})
    assert result.is_success
    assert client.get(url + "/open").json()["instanceCount"] == 2
    assert client.get(url + "/open").json()["segments"][0]["label"] == "First"
    assert client.get(url + "/open", params={"instanceIndex": 1}).json()["segments"][0]["label"] == "Other"


def test_multiple_seg_instances_and_wrong_source(phantom):
    root, d, _ = phantom
    d.SOPInstanceUID = d.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    d.InstanceNumber = 2
    d.SegmentSequence[0].SegmentLabel = "Other"
    d.save_as(root / "seg" / "other.dcm", enforce_file_format=True)
    client, url = register(root, "seg-multi")
    a = client.get(url + "/open").json()
    b = client.get(url + "/open", params={"instanceIndex": 1}).json()
    assert (
        a["instanceCount"] == 2
        and b["segments"][0]["label"] == "Other"
        and a["revision"] != b["revision"]
    )
    assert client.get(url + "/open", params={"instanceIndex": 2}).status_code == 422
    d.FrameOfReferenceUID = generate_uid()
    d.save_as(root / "seg" / "other.dcm", enforce_file_format=True)
    client, url = register(root, "seg-wrong-source")
    assert client.get(url + "/open", params={"instanceIndex": 1}).status_code == 409


def test_seg_limits_parallel_access_and_source_reference(phantom, monkeypatch):
    from app.api.routes import dicom_seg as route
    from app.services import dicom_seg_document as service

    root, seg, _ = phantom
    client, url = register(root, "seg-limits")
    doc = client.get(url + "/open").json()
    rev = doc["revision"]
    base = {"instanceIndex": 0, "revision": rev, "edits": []}
    for changes in (
        {"start": -1},
        {"sliceIndex": -1},
        {"value": 1},
        {"segmentNumber": 99},
        {"end": 0},
        {"row": 9},
    ):
        edit = {
            "segmentNumber": 1,
            "sliceIndex": 0,
            "row": 0,
            "start": 0,
            "end": 2,
            "value": True,
        }
        assert (
            client.post(
                url + "/export", json={**base, "edits": [{**edit, **changes}]}
            ).status_code
            == 422
        )
    with monkeypatch.context() as patch:
        patch.setattr(service, "MAX_SLICE_RUNS", 1)
        assert (
            client.get(
                url + "/slice", params={"revision": rev, "sliceIndex": 1}
            ).status_code
            == 413
        )
    with monkeypatch.context() as patch:
        patch.setattr(route, "MAX_BODY_BYTES", 20)
        assert client.post(url + "/export", json=base).status_code == 413
    assert service._jobs.acquire(blocking=False)
    assert service._jobs.acquire(blocking=False)
    try:
        assert client.get(url + "/open").status_code == 429
    finally:
        service._jobs.release()
        service._jobs.release()
    ref = (
        seg.PerFrameFunctionalGroupsSequence[0]
        .DerivationImageSequence[0]
        .SourceImageSequence[0]
    )
    ref.ReferencedFrameNumber = 3
    seg.save_as(root / "seg" / "first.dcm", enforce_file_format=True)
    bad, url = register(root, "seg-bad-phase")
    assert bad.get(url + "/open").status_code == 409
    with monkeypatch.context() as patch:
        patch.setattr(service, "MAX_SEGMENT_BYTES", 20)
        assert bad.get(url + "/open").status_code == 413


def test_native_export_preserves_unchanged_provenance(phantom):
    root, seg, _ = phantom
    first = seg.SegmentSequence[0]
    first.SegmentAlgorithmType = "SEMIAUTOMATIC"
    first.SegmentAlgorithmName = "Original tool"
    first.RecommendedDisplayCIELabValue = [35550, 36000, 46000]
    seg.save_as(root / "seg" / "first.dcm", enforce_file_format=True)
    client, url = register(root, "seg-provenance")
    doc = client.get(url + "/open").json()
    edit = {
        "segmentNumber": 1,
        "sliceIndex": 0,
        "row": 0,
        "start": 0,
        "end": 1,
        "value": True,
    }
    for edits, alg in (
        ([], "SEMIAUTOMATIC"),
        ([edit, {**edit, "value": False}], "SEMIAUTOMATIC"),
        ([edit], "MANUAL"),
    ):
        res = client.post(
            url + "/export", json={"revision": doc["revision"], "edits": edits}
        )
        assert res.status_code == 200, res.text[:200]
        first_out = pydicom.dcmread(BytesIO(res.content)).SegmentSequence[0]
        assert first_out.SegmentAlgorithmType == alg
        assert first_out.TrackingUID == first.TrackingUID
        assert (
            first_out.RecommendedDisplayCIELabValue
            == first.RecommendedDisplayCIELabValue
        )


def test_sources_are_rechecked_after_rendering(phantom, monkeypatch):
    from app.api.routes import dicom_seg as route

    root, _, _ = phantom
    client, url = register(root, "seg-mid-read")
    doc = client.get(url + "/open").json()
    actual = route.slice_document

    def changed_during_slice(data, k):
        rendered = actual(data, k)
        (root / "seg" / "first.dcm").touch()
        return rendered

    monkeypatch.setattr(route, "slice_document", changed_during_slice)
    assert (
        client.get(
            url + "/slice", params={"revision": doc["revision"], "sliceIndex": 1}
        ).status_code
        == 409
    )


def test_missing_and_ambiguous_source_cannot_reuse_cached_document(phantom):
    import shutil

    root, _, _ = phantom
    client, url = register(root / "seg", "seg-missing")
    assert client.get(url + "/open").status_code == 409

    client, url = register(root, "seg-ambiguous")
    doc = client.get(url + "/open").json()
    # Same series/SOP identifiers in a second folder with different pixels.
    duplicate = root.parent / (root.name + "-duplicate")
    shutil.copytree(root / "source", duplicate)
    path = next(duplicate.glob("*.dcm"))
    ds = pydicom.dcmread(path)
    ds.PixelData = (ds.pixel_array.copy() + 1).astype("<i2").tobytes()
    ds.save_as(path, enforce_file_format=True)
    result = client.post(
        "/api/v1/dicom/loadFolder", json={"folderPath": str(duplicate)}
    )
    assert result.is_success, result.text
    assert (
        client.get(
            url + "/slice", params={"revision": doc["revision"], "sliceIndex": 0}
        ).status_code
        == 409
    )


def test_identical_source_series_in_two_partitions_share_one_seg_grid(phantom):
    from shutil import copytree

    root, _, masks = phantom
    copytree(root / "source", root / "mirror")
    client, url = register(root, "seg-equivalent-grids")
    response = client.get(url + "/open")
    assert response.status_code == 200, response.text
    doc = response.json()
    assert [s["voxelCount"] for s in doc["segments"]] == masks.sum(axis=(0, 1, 2)).tolist()
    assert client.post(url + "/export", json={"revision": doc["revision"], "edits": []}).status_code == 200
    # A source containing the same referenced images plus another distinct slice is a different grid.
    extra = pydicom.dcmread(next((root / "mirror").glob("*.dcm")))
    extra.SOPInstanceUID = extra.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    extra.ImagePositionPatient[2] += 100
    extra.save_as(root / "mirror" / "extra.dcm", enforce_file_format=True)
    client, url = register(root, "seg-equivalent-grids")
    assert client.get(url + "/open").status_code == 409


def test_repeated_seg_sop_is_resolved_by_file_content(phantom):
    from shutil import copyfile

    root, seg, _ = phantom
    original = root / "seg" / "first.dcm"
    duplicate = root / "seg" / "copy.dcm"
    copyfile(original, duplicate)
    client, url = register(root, "seg-document-identity")
    doc = client.get(url + "/open").json()
    assert doc["instanceCount"] == 1

    seg.SegmentSequence[0].SegmentLabel = "Different tissue"
    seg.save_as(duplicate, enforce_file_format=True)
    # A third, uniquely identified SEG in the same series remains selectable.
    seg.SOPInstanceUID = seg.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    seg.InstanceNumber = 2
    seg.save_as(original.parent / "second.dcm", enforce_file_format=True)
    client, url = register(root, "seg-document-identity")
    for index in (0, 1):
        assert client.get(url + "/open", params={"instanceIndex": index}).status_code == 409
    assert client.get(url + "/open", params={"instanceIndex": 2}).status_code == 200
    assert client.post(url + "/export", json={"revision": doc["revision"], "edits": []}).status_code == 409

    duplicate.unlink()
    client, url = register(root, "seg-document-identity")
    assert client.get(url + "/open").json()["instanceCount"] == 2


def test_later_conflicting_seg_upload_invalidates_both_copies(phantom):
    root, seg, _ = phantom
    client, url = register(root, "seg-second-upload")
    doc = client.get(url + "/open").json()
    incoming = root.parent / (root.name + "-second-upload")
    incoming.mkdir()
    seg.SegmentSequence[0].SegmentLabel = "Changed externally"
    seg.save_as(incoming / "replacement.dcm", enforce_file_format=True)
    _, other_url = register(incoming, "seg-second-upload")
    assert client.get(url + "/open").status_code == 409
    assert client.get(other_url + "/open").status_code == 409
    assert client.get(url + "/slice", params={"sliceIndex": 0, "revision": doc["revision"]}).status_code == 409


def test_seg_budget_covers_sparse_native_crops_and_dense_export(phantom, monkeypatch):
    from app.services import dicom_seg_document as service

    root, seg, masks = phantom
    plane_size = masks.shape[1] * masks.shape[2]
    # The input contains three frames, with both segments sharing one slice.
    monkeypatch.setattr(service, "MAX_MASK_VOXELS", 3 * plane_size)
    client, url = register(root, "seg-bounded-output")
    opened = client.get(url + "/open")
    assert opened.status_code == 200
    # Encoding two source positions by two segments requires four planes.
    revision = opened.json()["revision"]
    assert client.post(url + "/export", json={"revision": revision, "edits": []}).status_code == 413

    # Move the last frame of the second segment away from its first one.
    # The same three encoded frames now occupy four planes of native mask crops.
    sources = sorted((pydicom.dcmread(p, stop_before_pixels=True) for p in (root / "source").glob("*.dcm")),
                     key=lambda ds: ds.ImagePositionPatient[2])
    last = next(g for g in seg.PerFrameFunctionalGroupsSequence
                if g.PlanePositionSequence[0].ImagePositionPatient == sources[2].ImagePositionPatient)
    last.PlanePositionSequence[0].ImagePositionPatient = sources[3].ImagePositionPatient
    ref = last.DerivationImageSequence[0].SourceImageSequence[0]
    ref.ReferencedSOPInstanceUID = sources[3].SOPInstanceUID
    seg.save_as(root / "seg" / "first.dcm", enforce_file_format=True)
    client, url = register(root, "seg-bounded-input")
    assert client.get(url + "/open").status_code == 413
    monkeypatch.setattr(service, "MAX_MASK_VOXELS", 4 * plane_size)
    assert client.get(url + "/open").status_code == 200


@pytest.mark.parametrize("frames", [2, 3, 6])
def test_export_binary_seg_pixel_data_padding(phantom, frames):
    root, _, masks = phantom
    client, url = register(root, f"seg-padding-{frames}")
    rev = client.get(url + "/open").json()["revision"]
    edits = []

    def paint(segment, layer, row=8, start=10, end=11, value=True):
        edits.append(
            {
                "segmentNumber": segment,
                "sliceIndex": layer,
                "row": row,
                "start": start,
                "end": end,
                "value": value,
            }
        )
        masks[layer, row, start:end, segment - 1] = value

    if frames == 2:
        paint(2, 2, 3, 4, 8, False)
    elif frames == 6:
        paint(1, 0)
        paint(1, 2)
        paint(2, 3)
    # Mark the last sample of every retained plane, independent of frame order.
    for layer, segment in np.argwhere(masks.any(axis=(1, 2))):
        paint(int(segment) + 1, int(layer))
    response = client.post(url + "/export", json={"revision": rev, "edits": edits})
    assert response.status_code == 200
    ds = pydicom.dcmread(BytesIO(response.content))
    assert ds["PixelData"].VR == "OB" and ds.BitsAllocated == 1
    assert ds.NumberOfFrames == frames
    samples = frames * 9 * 11
    packed_bytes = (samples + 7) // 8
    assert len(ds.PixelData) == packed_bytes + packed_bytes % 2
    bits = np.unpackbits(np.frombuffer(ds.PixelData, dtype=np.uint8), bitorder="little")
    assert bits[samples - 1] == 1
    ordered = sorted(
        (pydicom.dcmread(p, stop_before_pixels=True) for p in (root / "source").glob("*.dcm")),
        key=lambda src: src.ImagePositionPatient[2],
    )
    got = hd.seg.Segmentation.from_dataset(ds).get_pixels_by_source_instance(
        [s.SOPInstanceUID for s in ordered],
        assert_missing_frames_are_empty=True,
    )
    np.testing.assert_array_equal(got, masks)
    assert ds.PixelData[packed_bytes:] == bytes(packed_bytes % 2)
