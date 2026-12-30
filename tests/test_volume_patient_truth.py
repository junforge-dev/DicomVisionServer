"""Registered DICOM -> wire payload, with patient landmarks independent of server math."""
import json
import os
import struct

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient

from app.main import fastapi_app
from app.schemas.view import ViewCreateRequest
from app.services.slice_service import sample_view
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series


def load(client, path):
    response = client.post('/api/v1/dicom/loadFolder', json={'folderPath': str(path)})
    assert response.status_code == 200, response.text
    return response.json()['seriesId']


def volume(client, series_id, **options):
    response = client.post('/api/v1/view/volume', json={'seriesId': series_id, **options})
    assert response.status_code == 200, response.text[:200]
    size = struct.unpack('<I', response.content[:4])[0]
    header = json.loads(response.content[4:4 + size])
    pixels = np.frombuffer(response.content[4 + size:], dtype='<i2' if header['dtype'] == 'int16' else '<f4')
    return header, pixels.reshape(header['shapeKji'])


@pytest.mark.parametrize('budget', [4096, 1 << 20])
def test_oblique_landmark_survives_transfer(tmp_path, budget):
    k, j, i = np.indices((12, 16, 20))
    t = np.sqrt(.5)
    write_ct_series(tmp_path, 200 * k + 10 * j + i, spacing_zyx_mm=(2.5, 1.25, .75),
                    origin_patient_mm=(3, -5, 12), orientation=(t, t, 0, 0, 0, 1))
    client = TestClient(fastapi_app)
    header, pixels = volume(client, load(client, tmp_path), maxBytes=budget)
    point = [3 + 16 * t, -5 - 4 * t, 19.5, 1]
    mapped = (np.asarray(header['patientToKji']) @ point)[:3]
    assert np.all(mapped >= 0) and np.all(mapped < pixels.shape)
    np.testing.assert_allclose(mapped, np.rint(mapped), atol=1e-7)
    assert pixels[tuple(np.rint(mapped).astype(int))] == 868


def test_reimport_replaces_patient_geometry_and_source_version(tmp_path):
    ph = write_ct_series(tmp_path, np.zeros((3, 16, 20)), origin_patient_mm=(10, 20, 30))
    client = TestClient(fastapi_app)
    series_id = load(client, tmp_path)
    before, _ = volume(client, series_id)
    for path in ph.paths:
        ds = pydicom.dcmread(path)
        ds.ImagePositionPatient[0] += 50
        ds.save_as(path, enforce_file_format=True)
    after, _ = volume(client, load(client, tmp_path))
    assert after['kjiToPatient'][0][3] == 60
    assert before['dataVersion'] != after['dataVersion']
    ds.PixelData = (ds.pixel_array + 50).astype('<i2').tobytes()
    ds.save_as(path, enforce_file_format=True)
    changed, pixels = volume(client, load(client, tmp_path))
    assert np.max(pixels) == 50
    assert changed['dataVersion'] != after['dataVersion']


def test_sheared_slice_origins_and_mixed_reference_frames(tmp_path):
    ph = write_ct_series(tmp_path, np.zeros((3, 16, 20)), origin_patient_mm=(10, 20, 30),
                         spacing_zyx_mm=(3, 1, 1))
    for k, path in enumerate(ph.paths):
        ds = pydicom.dcmread(path)
        ds.ImagePositionPatient[0] += 2 * k
        ds.save_as(path, enforce_file_format=True)
    client = TestClient(fastapi_app)
    header, _ = volume(client, load(client, tmp_path))
    np.testing.assert_allclose(np.asarray(header['kjiToPatient']) @ [2, 0, 0, 1], [14, 20, 36, 1])
    ds.FrameOfReferenceUID = pydicom.uid.generate_uid()
    ds.save_as(path, enforce_file_format=True)
    response = client.post('/api/v1/view/volume', json={'seriesId': load(client, tmp_path)})
    assert response.status_code == 422


def test_lod_does_not_change_source_version_and_decoded_volume_fits_budget(tmp_path):
    write_ct_series(tmp_path, np.zeros((5, 16, 16)))
    client = TestClient(fastapi_app)
    series_id = load(client, tmp_path)
    full, _ = volume(client, series_id)
    lod, pixels = volume(client, series_id, maxBytes=4096, preferredDtype='int16')
    assert pixels.size * 4 <= 4096
    assert lod['dataVersion'] == full['dataVersion']


def test_open_mpr_follows_reloaded_series_even_when_file_times_are_preserved(tmp_path):
    ph = write_ct_series(tmp_path, np.ones((3, 16, 16)), origin_patient_mm=(10, 20, 30))
    client = TestClient(fastapi_app)
    series_id = load(client, tmp_path)
    view = view_registry.get(view_registry.create(ViewCreateRequest(
        seriesId=series_id, viewType='AX', viewGroupKey='reload-physical-geometry'
    )).view_id)
    view.width = view.height = 256

    def z_of_plane():
        return sample_view(viewer_service, view).header.geometry.pixel_to_patient[2][3]

    before = z_of_plane()
    for path in ph.paths:
        stamp = path.stat()
        ds = pydicom.dcmread(path)
        ds.ImagePositionPatient[2] += 50
        ds.save_as(path, enforce_file_format=True)
        os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert load(client, tmp_path) == series_id
    assert z_of_plane() == pytest.approx(before + 50)


@pytest.mark.parametrize(("case", "code"), [
    ("rotating", "mixed-slice-orientations"),
    ("lateral-zigzag", "non-affine-slice-positions"),
    ("cumulative-spacing", "irregular-slice-spacing"),
    ("different-reference", "mixed-frame-of-reference"),
    ("missing-one-reference", "mixed-frame-of-reference"),
    ("non-unit-orientation", "invalid-spatial-geometry"),
])
def test_non_affine_ct_retains_native_stack_but_cannot_open_volume(tmp_path, case, code):
    depth = 65 if case == "cumulative-spacing" else 9
    ph = write_ct_series(tmp_path, np.zeros((depth, 15, 129)), spacing_zyx_mm=(2.5, 1.6, .8))
    for k, path in enumerate(ph.paths):
        ds = pydicom.dcmread(path)
        if case == "rotating" and k % 2:
            c, s = np.cos(np.deg2rad(2)), np.sin(np.deg2rad(2))
            ds.ImageOrientationPatient = [f"{c:.10f}", f"{s:.10f}", 0, f"{-s:.10f}", f"{c:.10f}", 0]
        elif case == "lateral-zigzag":
            ds.ImagePositionPatient[0] += 2.4 * (k % 2)
        elif case == "cumulative-spacing":
            ds.ImagePositionPatient[2] += .09 * min(k, depth - 1 - k)
        elif case == "different-reference" and k == depth // 2:
            ds.FrameOfReferenceUID = pydicom.uid.generate_uid()
        elif case == "missing-one-reference" and k == depth // 2:
            del ds.FrameOfReferenceUID
        elif case == "non-unit-orientation" and k == depth // 2:
            ds.ImageOrientationPatient = [2, 0, 0, 0, 1, 0]
        ds.save_as(path, enforce_file_format=True)
    client = TestClient(fastapi_app)
    result = client.post('/api/v1/dicom/loadFolder', json={'folderPath': str(tmp_path)}).json()
    series = result["seriesList"][0]
    caps = series["viewCapabilities"]
    assert caps["stack"]["supported"]
    assert {caps[k]["blockedCode"] for k in ("mpr", "3d", "fusion")} == {code}
    payload = {"seriesId": series["seriesId"]}
    assert client.post('/api/v1/view/volume', json=payload).status_code == 422
    for view_type in ("AX", "COR", "SAG", "3D"):
        assert client.post('/api/v1/view/create', json={**payload, "viewType": view_type}).status_code == 422
    assert client.post('/api/v1/view/create', json={**payload, "viewType": "Stack"}).status_code == 200


def test_native_stack_without_patient_origin_binds_unreferenced_geometry_to_frame(tmp_path):
    ph = write_ct_series(tmp_path, np.zeros((2, 5, 7)))
    for path in ph.paths:
        ds = pydicom.dcmread(path)
        del ds.ImagePositionPatient
        ds.save_as(path, enforce_file_format=True)
    client = TestClient(fastapi_app)
    series_id = load(client, tmp_path)
    view = view_registry.get(view_registry.create(ViewCreateRequest(seriesId=series_id, viewType="Stack")).view_id)
    view.width = view.height = 64
    frame_ids = []
    for k in range(2):
        response = client.post("/api/v1/view/slice", json={"viewId": view.view_id, "sliceIndex": k})
        assert response.status_code == 200
        length = struct.unpack_from("<I", response.content)[0]
        header = json.loads(response.content[4:4 + length])
        geom = header["geometry"]
        assert geom["kind"] == "unreferenced"
        assert geom["pixelToPatient"] is None and geom["patientToPixel"] is None
        assert geom["sourceFrameId"] == header["frameId"]
        frame_ids.append(geom["sourceFrameId"])
    assert frame_ids[0] != frame_ids[1]


@pytest.mark.parametrize('preferred', ['float32', 'int16'])
@pytest.mark.parametrize('offset', [0.0000005, -0.000004])
def test_fractional_ct_survives_volume_cache_wire_and_mpr(tmp_path, preferred, offset):
    # A LINEAR width of 1 with center 1.5 changes from black to white above 1.
    value = np.float32(1 + offset)
    write_ct_series(tmp_path, np.full((3, 16, 16), 1 + offset), rescale_intercept=offset)
    client = TestClient(fastapi_app)
    series_id = load(client, tmp_path)
    header, pixels = volume(client, series_id, preferredDtype=preferred)
    assert header['dtype'] == 'float32'
    np.testing.assert_array_equal(pixels, value)

    view = view_registry.get(view_registry.create(ViewCreateRequest(
        seriesId=series_id, viewType='AX', viewGroupKey='fractional-ct'
    )).view_id)
    view.width = view.height = 256
    plane = np.frombuffer(sample_view(viewer_service, view).pixels, dtype='<f4')
    valid = plane[np.isfinite(plane)]
    assert valid.size
    np.testing.assert_array_equal(valid, value)
    assert np.all((valid > 1) == (offset > 0))
