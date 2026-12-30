"""PET slice positions bind native samples. MPR and fusion interpolate calibrated values."""

import json
import struct

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient

from app.main import fastapi_app
from tests.support.dicom_phantoms import CT_PATIENT_ID, write_ct_series, write_pet_bqml_series


def numeric(response, volume=False):
    assert response.status_code == 200, (
        response.text[:300] if response.status_code != 200 else ""
    )
    n = struct.unpack_from("<I", response.content)[0]
    header = json.loads(response.content[4 : 4 + n])
    data = np.frombuffer(response.content[4 + n :], dtype="<f4")
    if volume:
        return header, data.reshape(header["shapeKji"])
    h, w = header["geometry"]["height"], header["geometry"]["width"]
    return header, data.reshape(-1, h, w)


def write_pair(folder, *, padding=False, origin_offsets=(0, 0.04, 0.06, 0.03, 0)):
    shape = (5, 11, 13)
    frame = pydicom.uid.generate_uid()
    ct = write_ct_series(
        folder / "ct",
        np.full(shape, 300),
        spacing_zyx_mm=(2, 1, 1),
        frame_of_reference_uid=frame,
    )
    pet = write_pet_bqml_series(
        folder / "pet",
        np.broadcast_to(np.arange(5)[:, None, None] * 100, shape),
        spacing_zyx_mm=(2, 1, 1),
        patient_id=CT_PATIENT_ID,
    )
    for k, path in enumerate(pet.paths):
        ds = pydicom.dcmread(path)
        ds.FrameOfReferenceUID = frame
        ds.StudyInstanceUID = pydicom.dcmread(
            ct.paths[0], stop_before_pixels=True
        ).StudyInstanceUID
        ds.ImagePositionPatient[2] += origin_offsets[k]
        ds.RescaleSlope = 1 + k
        if padding:
            ds.add_new(0x00280120, "US", 3_000)
            a = ds.pixel_array.copy()
            if k == 2:
                a[2:5, 2:5] = 3_000
            ds.PixelData = a.astype("<u4").tobytes()
        ds.save_as(path, enforce_file_format=True)
    return pet.paths


def open_view(client, series_id, kind, **kw):
    r = client.post(
        "/api/v1/view/create", json={"seriesId": series_id, "viewType": kind, **kw}
    )
    assert r.status_code == 200, r.text
    view_id = r.json()["viewId"]
    size = client.post(
        "/api/v1/view/setSize",
        json={
            "viewId": view_id,
            "opType": "setSize",
            "size": {"width": 80, "height": 80},
        },
    )
    assert size.status_code == 200, size.text
    return view_id


def test_pet_stack_navigation_reuses_volume_percentiles_until_reimport(tmp_path, monkeypatch):
    stored = np.arange(1, 106, dtype=np.uint32).reshape(3, 5, 7)
    ph = write_pet_bqml_series(tmp_path, stored)
    client = TestClient(fastapi_app)

    def open_stack():
        reply = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)})
        series, = reply.json()["seriesList"]
        return open_view(client, series["seriesId"], "Stack")

    def auto_high(view_id, index):
        header, _ = numeric(client.post("/api/v1/view/slice", json={"viewId": view_id, "sliceIndex": index}))
        return header["metadata"]["petInfo"]["autoWindowMax"]

    view_id = open_stack()
    high = auto_high(view_id, 0)
    scans = []
    percentile = np.nanpercentile

    def count_scans(values, *args, **kwargs):
        if np.size(values) == stored.size:
            scans.append(np.size(values))
        return percentile(values, *args, **kwargs)

    monkeypatch.setattr(np, "nanpercentile", count_scans)
    assert auto_high(view_id, 1) == auto_high(view_id, 2) == high
    assert not scans, "Navigating a loaded PET stack must reuse its volume range"

    dataset = pydicom.dcmread(ph.paths[-1])
    dataset.PixelData = (dataset.pixel_array * 2).astype("<u4").tobytes()
    dataset.save_as(ph.paths[-1], enforce_file_format=True)
    assert auto_high(open_stack(), 2) > high
    assert scans


@pytest.mark.parametrize("padding", [False, True])
def test_pet_target_grid_and_fusion_use_scaled_bracketing_source_planes(
    tmp_path, padding
):
    write_pair(tmp_path, padding=padding)
    client = TestClient(fastapi_app)
    loaded = client.post(
        "/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)}
    ).json()["seriesList"]
    ids = {s["modality"]: s["seriesId"] for s in loaded}
    volume, a = numeric(
        client.post("/api/v1/view/volume", json={"seriesId": ids["PT"]}), volume=True
    )
    # At z=4 mm the calibrated, original z=2.04/4.06 planes are 200/600 Bq/mL.
    expected = 200 + (4 - 2.04) / (4.06 - 2.04) * 400
    assert a[2, 5, 6] == pytest.approx(expected)
    np.testing.assert_allclose(
        np.array(volume["kjiToPatient"]) @ [2, 5, 6, 1], [6, 5, 4, 1]
    )
    if padding:
        assert np.isnan(a[2, 3, 3])
    stack = open_view(client, ids["PT"], "Stack")
    header, native = numeric(
        client.post("/api/v1/view/slice", json={"viewId": stack, "sliceIndex": 2})
    )
    assert max(native[0, 5]) == 600
    assert header["geometry"]["pixelToPatient"][2][3] == pytest.approx(4.06)
    for kind in ("AX", "FusionOverlayAxial"):
        fusion = kind.startswith("Fusion")
        view = open_view(
            client,
            ids["CT"] if fusion else ids["PT"],
            kind,
            **(
                {"secondarySeriesId": ids["PT"], "viewGroupKey": "pt-grid"}
                if fusion
                else {}
            ),
        )
        header, layer = numeric(
            client.post("/api/v1/view/slice", json={"viewId": view})
        )
        row, col = np.array(layer.shape[1:]) // 2
        where = np.array(header["geometry"]["pixelToPatient"]) @ [col, row, 0, 1]
        np.testing.assert_allclose(where, [6, 5, 4, 1])
        assert layer[-1, row, col] == pytest.approx(expected)
        if fusion:
            assert layer[0, row, col] == 300


@pytest.mark.parametrize("bad", ["gap", "lateral", "mixed-reference"])
def test_pet_invalid_source_grid_keeps_native_stack_available(tmp_path, bad):
    paths = write_pair(tmp_path)
    ds = pydicom.dcmread(paths[2])
    if bad == "gap":
        ds.ImagePositionPatient[2] += 0.1  # exceeds the endpoint-based 5% spacing bound
    elif bad == "lateral":
        ds.ImagePositionPatient[0] += (
            0.07  # within generic affine tolerance, outside PET correction model
        )
    else:
        ds.FrameOfReferenceUID = pydicom.uid.generate_uid()
    ds.save_as(paths[2], enforce_file_format=True)
    client = TestClient(fastapi_app)
    result = client.post(
        "/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)}
    ).json()["seriesList"]
    series = next(s for s in result if s["modality"] == "PT")
    assert series["viewCapabilities"]["stack"]["supported"]
    assert not any(
        series["viewCapabilities"][k]["supported"] for k in ("mpr", "3d", "fusion")
    )
    assert (
        client.post(
            "/api/v1/view/volume", json={"seriesId": series["seriesId"]}
        ).status_code
        == 422
    )
    ct = next(s for s in result if s["modality"] == "CT")
    fusion = client.post(
        "/api/v1/view/create",
        json={
            "seriesId": ct["seriesId"],
            "secondarySeriesId": series["seriesId"],
            "viewType": "FusionOverlayAxial",
        },
    )
    assert fusion.status_code == 422


@pytest.mark.parametrize(
    ("case", "elapsed"),
    [
        ("static-earlier-series", 600),
        ("missing", None),
        ("cross-midnight", 1200),
        ("private-whole-body", 600),
    ],
)
def test_numeric_pet_frame_uses_validated_series_decay_reference(
    tmp_path, case, elapsed
):
    ph = write_pet_bqml_series(tmp_path, np.ones((3, 5, 7)) * 50)
    for k, path in enumerate(ph.paths):
        ds = pydicom.dcmread(path)
        ds.SeriesType = [
            "WHOLE BODY" if case == "private-whole-body" else "STATIC",
            "IMAGE",
        ]
        ds.SeriesDate = "20260102"
        ds.SeriesTime = "120000"
        ds.AcquisitionDateTime = "20260102123000"
        drug = ds.RadiopharmaceuticalInformationSequence[0]
        drug.RadiopharmaceuticalStartDateTime = "20260102115000"
        if case == "missing":
            del ds.AcquisitionDateTime
            del ds.SeriesTime
        elif case == "cross-midnight":
            ds.AcquisitionDateTime = "20260102001500"
            ds.SeriesTime = "001000"
            del drug.RadiopharmaceuticalStartDateTime
            drug.RadiopharmaceuticalStartTime = "235000"
        elif case == "private-whole-body":
            del ds.SeriesTime
            # Relocate the creator block; a list of hard-coded private tags loses the start reference.
            ds.private_block(0x0009, "UNRELATED", create=True)
            ds.private_block(0x0009, "GEMS_PETD_01", create=True).add_new(
                0x0D, "DT", "20260102120000"
            )
            ds.AcquisitionDateTime = f"2026010212{30 + k:02d}00"
        ds.save_as(path, enforce_file_format=True)
    client = TestClient(fastapi_app)
    summary = client.post(
        "/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)}
    ).json()["seriesList"][0]
    for kind in ("Stack", "AX"):
        view = open_view(client, summary["seriesId"], kind)
        header, _ = numeric(client.post("/api/v1/view/slice", json={"viewId": view}))
        options = header["metadata"]["petInfo"]["unitOptions"]
        suv = next(o for o in options if o["unit"] == "SUVbw")
        if elapsed is None:
            assert not suv["available"]
            assert next(o for o in options if o["unit"] == "source")["available"]
        else:
            expected = 70_000 / (350_000_000 * 2 ** (-elapsed / 6586.2))
            assert suv["available"] and suv["scale"] == pytest.approx(
                expected, rel=1e-9
            )


@pytest.mark.parametrize(("case", "expected_scale"), [
    ("nonlinear", None), ("non-attenuation-corrected", None),
    ("one-non-attenuation-corrected", None), ("varying-affine", None),
    ("shared-affine", .5), ("partial-range", None), ("piecewise", None), ("same-pieces", .5),
])
def test_stack_mpr_and_fusion_publish_only_verified_pet_unit_mappings(tmp_path, case, expected_scale):
    paths = write_pair(tmp_path)
    for k, path in enumerate(paths):
        ds = pydicom.dcmread(path)
        if "attenuation" in case:
            if case == "non-attenuation-corrected" or k == len(paths) - 1:
                ds.CorrectedImage = ["DECY"]
        else:
            ds.Units = "CNTS"
            item = pydicom.Dataset()
            units = pydicom.Dataset()
            units.CodingSchemeDesignator, units.CodeValue, units.CodeMeaning = "UCUM", "g/ml{SUVbw}", "SUVbw"
            item.MeasurementUnitsCodeSequence = [units]
            item.RealWorldValueFirstValueMapped = 0
            item.RealWorldValueLastValueMapped = 500
            if case == "nonlinear":
                item.RealWorldValueLUTData = [float(n * n) for n in range(501)]
            else:
                item.RealWorldValueSlope = (.75 if case == "varying-affine" and k == 4 else .5) * ds.RescaleSlope
                item.RealWorldValueIntercept = 3.
            if case == "partial-range":
                item.RealWorldValueLastValueMapped = 250
            ds.RealWorldValueMappingSequence = [item]
            if case in {"piecewise", "same-pieces"}:
                from copy import deepcopy
                other = deepcopy(item)
                item.RealWorldValueLastValueMapped = 250
                other.RealWorldValueFirstValueMapped = 251
                if case == "piecewise":
                    other.RealWorldValueSlope *= 2
                ds.RealWorldValueMappingSequence.append(other)
        ds.save_as(path, enforce_file_format=True)
    client = TestClient(fastapi_app)
    summaries = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)}).json()["seriesList"]
    ids = {s["modality"]: s["seriesId"] for s in summaries}
    for kind in ("Stack", "COR", "FusionOverlayAxial"):
        fusion = kind.startswith("Fusion")
        view = open_view(client, ids["CT"] if fusion else ids["PT"], kind,
                         **({"secondarySeriesId": ids["PT"]} if fusion else {}))
        header, _ = numeric(client.post("/api/v1/view/slice", json={"viewId": view}))
        options = {opt["unit"]: opt for opt in header["metadata"]["petInfo"]["unitOptions"]}
        assert options["source"]["available"]
        assert options["SUVbw"]["available"] is (expected_scale is not None)
        if expected_scale is not None:
            assert (options["SUVbw"]["scale"], options["SUVbw"]["offset"]) == (expected_scale, 3.)
        if "attenuation" in case:
            assert options["kBqml"]["scale"] == .001
