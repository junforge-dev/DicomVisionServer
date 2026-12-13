"""DICOM source calibration and frame capabilities at the viewer boundary."""
from io import BytesIO
import json
import struct

from fastapi import HTTPException
from fastapi.testclient import TestClient
import numpy as np
import pydicom
from pydicom.dataset import Dataset
from pydicom.uid import EnhancedCTImageStorage, EnhancedMRImageStorage, EnhancedPETImageStorage
import pytest
from PIL import Image

from app.main import fastapi_app
from app.services.dicom_cache import dicom_cache
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series
from tests.test_numeric_slice import create_view


def frame(client, view, k=None):
    request = {"viewId": view.view_id}
    if k is not None:
        request["sliceIndex"] = k
    response = client.post("/api/v1/view/slice", json=request)
    assert response.status_code == 200, response.text[:140]
    n = struct.unpack_from("<I", response.content)[0]
    header = json.loads(response.content[4:4 + n])
    pixels = np.frombuffer(response.content[4 + n:], dtype="<f4")
    return header, pixels.reshape(header["geometry"]["height"], header["geometry"]["width"])


@pytest.mark.parametrize("view_type", ["Stack", "AX"])
@pytest.mark.parametrize("polarity", ["MONOCHROME1", "MONOCHROME2"])
def test_remote_padded_ct_uses_the_display_background(tmp_path, view_type, polarity):
    stored = np.full((5, 41, 41), 100, dtype=np.int16)
    padding = -3000 if polarity == "MONOCHROME1" else 3000
    stored[:, 12:29, 12:29] = padding
    ph = write_ct_series(tmp_path, stored, spacing_zyx_mm=(1, 1, 1))
    for path in ph.paths:
        ds = pydicom.dcmread(path)
        ds.add_new(0x00280120, "SS", padding)
        ds.PhotometricInterpretation = polarity
        ds.save_as(path, enforce_file_format=True)
    client = TestClient(fastapi_app)
    series = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)}).json()
    view = create_view(series["seriesId"], view_type)
    view.width = view.height = 160
    result = viewer_service.render_view_by_id(view.view_id, image_format="png")
    assert view.window_center == 0
    gray = np.asarray(Image.open(BytesIO(result.image_bytes)).convert("L"))
    assert gray[80, 80] == 0
    assert 90 < gray[32, 80] < 170


@pytest.mark.parametrize(("slope", "offset", "padding"), [
    (.7, -1024, 366),            # Two float32 operations round one ULP differently.
    (.7, -1024, 1463),           # Near zero, early rounding changes neighboring valid HU.
    (.001, 65536, 2),            # Distinct stored values round to the same float32.
    (-.013, 4, 11),              # Decreasing scale and reversed padding range.
])
def test_stack_and_volume_mask_original_stored_padding(tmp_path, slope, offset, padding):
    stored = np.tile(np.arange(padding - 2, padding + 3, dtype=np.int16), (3, 5, 1))
    ph = write_ct_series(tmp_path, stored)
    for path in ph.paths:
        ds = pydicom.dcmread(path)
        ds.RescaleSlope, ds.RescaleIntercept = slope, offset
        ds.add_new(0x00280120, "SS", padding)
        if slope < 0:
            ds.add_new(0x00280121, "SS", padding - 1)
        ds.save_as(path, enforce_file_format=True)
    client = TestClient(fastapi_app)
    series = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)}).json()["seriesList"][0]
    header, stack = frame(client, create_view(series["seriesId"], "Stack"), 1)
    valid = stored[1] != padding
    if slope < 0:
        valid &= stored[1] != padding - 1
    np.testing.assert_array_equal(np.isfinite(stack), valid)
    calibrated = (stored[1].astype(np.float64) * slope + offset).astype(np.float32)
    np.testing.assert_array_equal(stack[valid], calibrated[valid])
    response = client.post("/api/v1/view/volume", json={"seriesId": series["seriesId"]})
    assert response.status_code == 200
    n = struct.unpack_from("<I", response.content)[0]
    header = json.loads(response.content[4:4 + n])
    values = np.frombuffer(response.content[4 + n:], dtype="<f4").reshape(header["shapeKji"])
    loc = np.asarray(header["patientToKji"])
    for row, col in np.ndindex(valid.shape):
        p = np.asarray(ds.ImagePositionPatient, float).copy()
        p[2] -= float(ds.SpacingBetweenSlices)
        p[:2] += (col * float(ds.PixelSpacing[1]), row * float(ds.PixelSpacing[0]))
        index = tuple(np.rint((loc @ [*p, 1])[:3]).astype(int))
        assert np.isfinite(values[index]) == valid[row, col]


@pytest.mark.parametrize(("modality", "sop"), [
    ("CT", EnhancedCTImageStorage), ("MR", EnhancedMRImageStorage), ("PT", EnhancedPETImageStorage),
])
def test_single_frame_enhanced_with_functional_groups_cannot_be_read_as_classic(tmp_path, modality, sop):
    ph = write_ct_series(tmp_path, np.full((1, 5, 7), 13))
    path = ph.paths[0]
    ds = pydicom.dcmread(path)
    ds.Modality = modality
    ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = sop
    ds.NumberOfFrames = 1
    transform = Dataset()
    transform.RescaleSlope, transform.RescaleIntercept, transform.RescaleType = 2, -100, "HU"
    measures, orient, pos = Dataset(), Dataset(), Dataset()
    measures.PixelSpacing = ds.PixelSpacing
    orient.ImageOrientationPatient = ds.ImageOrientationPatient
    pos.ImagePositionPatient = [7., 11., 32.]
    shared, per_frame = Dataset(), Dataset()
    shared.PixelMeasuresSequence = [measures]
    shared.PlaneOrientationSequence = [orient]
    shared.PixelValueTransformationSequence = [transform]
    per_frame.PlanePositionSequence = [pos]
    ds.SharedFunctionalGroupsSequence = [shared]
    ds.PerFrameFunctionalGroupsSequence = [per_frame]
    for key in ("ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing",
                "RescaleSlope", "RescaleIntercept", "RescaleType"):
        del ds[key]
    ds.save_as(path, enforce_file_format=True)
    client = TestClient(fastapi_app)
    series = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)}).json()["seriesList"][0]
    for key in ("stack", "montage", "mpr", "3d", "fusion"):
        assert not series["viewCapabilities"][key]["supported"]
        assert series["viewCapabilities"][key]["blockedCode"] == "multiframe-unsupported"
    opened = client.post("/api/v1/view/create", json={"seriesId": series["seriesId"], "viewType": "Stack"})
    assert opened.status_code == 422
    with pytest.raises(HTTPException) as err:
        dicom_cache.get(str(ds.SOPInstanceUID), path)
    assert err.value.status_code == 422
