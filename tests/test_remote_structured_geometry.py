"""Read original DICOM coordinates back after display-space changes."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydicom import dcmread
from pydicom.uid import Comprehensive3DSRStorage

from app.main import fastapi_app
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service as service
from tests.test_fusion_drawing_frame import pair
from tests.test_live_export_identity import PATH, request
from tests.test_numeric_dicom_export import snapshot_for
from tests.test_remote_drawing_frame import apply, drawing, opened, present


def post(view, kind, frame, measurements=(), annotations=()):
    body = request(view, kind, frame.frame_id)
    body["overlays"] = {
        "measurements": [item.model_dump(by_alias=True, exclude_none=True) for item in measurements],
        "annotations": [item.model_dump(by_alias=True, exclude_none=True) for item in annotations],
    }
    return TestClient(fastapi_app).post(PATH, json=body)


def graphic(response):
    assert response.status_code == 200, response.content[:200]
    ds = dcmread(io.BytesIO(response.content))
    return np.asarray(next(e.value for e in ds.iterall() if e.keyword == "GraphicData")).reshape(-1, 2)


def _initial_point(x, y, kind="Stack"):
    # Independent 64x64 to 256x256 contain fit. PET reserves a 2% margin.
    pitch = 4 * (.98 if kind == "PET" else 1.)
    return {"x": (127.5 + (x - 31.5) * pitch) / 256, "y": (127.5 + (y - 31.5) * pitch) / 256}


@pytest.mark.parametrize("kind,fmt,op", [
    ("Stack", "dicom-sr", "measurement"), ("PET", "dicom-sr", "measurement"),
    ("Stack", "dicom-gsps", "measurement"), ("Stack", "dicom-gsps", "annotation"),
])
@pytest.mark.parametrize("registered", [True, False])
def test_source_controls_are_stable_under_pan_rotation_flip_and_zoom(pair, kind, fmt, op, registered):
    view, initial = opened(pair[int(kind == "PET")].series_id, kind)
    # 64 x 64 square on a 256-square canvas. Pixel centers 24 and 40 at row 32.
    apply(drawing(initial, op=op, points=[_initial_point(24, 32, kind), _initial_point(40, 32, kind)]))
    frame = present(view)
    for geometry in ("native", "transformed"):
        if geometry == "transformed":
            view.zoom *= 1.5
            view.offset_x, view.offset_y = 11, -4
            view.rotation_degrees, view.hor_flip = 90, True
            frame = present(view)
        if not registered:
            for annotation in frame.annotations:
                annotation.annotation_id = "client-only"
            for measurement in frame.measurements:
                measurement.measurement_id = "client-only"
        response = post(view, fmt, frame, frame.measurements, frame.annotations)
        np.testing.assert_allclose(graphic(response), [[24.5, 32.5], [40.5, 32.5]], atol=1e-5)
        ds = dcmread(io.BytesIO(response.content))
        source = series_registry.get(view.series_id).instances[view.current_index]
        assert {e.value for e in ds.iterall() if e.keyword == "ReferencedSOPInstanceUID"} == {source.sop_instance_uid}
        assert frame.supports_source_geometry_export
        assert not service.render_view_by_id(view.view_id, fast_preview=True).meta.supports_source_geometry_export


@pytest.mark.parametrize("tool", ["rect", "ellipse", "curve"])
@pytest.mark.parametrize("fmt", ["dicom-sr", "dicom-gsps"])
def test_transform_does_not_collapse_an_outline_to_the_two_controls(pair, tool, fmt):
    view, initial = opened(pair[0].series_id)
    points = [_initial_point(24, 24), _initial_point(40, 40)]
    if tool == "curve":
        points.insert(1, _initial_point(32, 23.36))
    apply(drawing(initial, subOpType=tool, points=points))
    view.hor_flip = True
    view.rotation_degrees = 90
    frame = present(view)
    result = graphic(post(view, fmt, frame, frame.measurements))
    assert len(result) > 3
    if tool == "curve":
        np.testing.assert_allclose([result[0], result[-1]], [[24.5, 24.5], [40.5, 40.5]])
    else:
        np.testing.assert_allclose(result.min(axis=0), [24.5, 24.5])
        np.testing.assert_allclose(result.max(axis=0), [40.5, 40.5])
        np.testing.assert_allclose(result[0], result[-1])


@pytest.mark.parametrize("kind", ["AX", "COR", "SAG"])
def test_remote_mpr_single_sop_fallback_is_rejected_but_lps_freeform_still_roundtrips(pair, kind):
    view, initial = opened(pair[0].series_id, kind)
    bad = TestClient(fastapi_app).post(PATH, json=request(view, "dicom-sr", initial.frame_id))
    assert bad.status_code == 422 and bad.json()["detail"]["code"] == "sr-requires-derived-reference"
    points = [dict(x=.4,y=.45), dict(x=.6,y=.45), dict(x=.6,y=.55), dict(x=.4,y=.55)]
    apply(drawing(initial, subOpType="freeform", points=points))
    frame = present(view)
    assert frame.supports_source_geometry_export
    result = post(view, "dicom-sr", frame, frame.measurements)
    assert result.status_code == 200, result.content[:200]
    ds = dcmread(io.BytesIO(result.content))
    assert ds.SOPClassUID == Comprehensive3DSRStorage
    assert any(e.value == "SCOORD3D" for e in ds.iterall() if e.keyword == "ValueType")
    assert not any(e.value == "SCOORD" for e in ds.iterall() if e.keyword == "ValueType")
    view.mpr_mip.enabled = True
    projection = present(view)
    assert not projection.supports_source_geometry_export
    assert post(view, "dicom-sr", projection, projection.measurements).status_code == 422


@pytest.mark.parametrize("kind", ["Stack", "PET", "AX", "COR", "SAG"])
def test_numeric_capability_requires_a_real_source_frame(pair, kind):
    view, _ = opened(pair[int(kind == "PET")].series_id, kind)
    frame, _ = snapshot_for(view)
    assert frame.header.metadata["supportsSourceGeometryExport"] is True


@pytest.mark.parametrize("fmt", ["dicom-sr", "dicom-gsps"])
def test_off_image_coordinates_cannot_be_silently_clamped_to_a_source_corner(pair, fmt):
    view, _ = opened(pair[0].series_id)
    view.offset_x = 192
    frame = present(view)
    response = TestClient(fastapi_app).post(PATH, json=request(view, fmt, frame.frame_id))
    assert response.status_code == 422 and response.json()["detail"]["code"] == "drawing-outside-source"


@pytest.mark.parametrize("rgb", [False, True], ids=["pseudocolor", "RGB"])
def test_color_stack_keeps_sr_but_cannot_claim_a_grayscale_presentation_state(pair, tmp_path, rgb):
    from pydicom.uid import SecondaryCaptureImageStorage
    from tests.support.dicom_phantoms import write_ct_series
    from tests.test_mr_display import load

    source = pair[0]
    if rgb:
        root = tmp_path / "rgb-sc"
        phantom = write_ct_series(root, np.zeros((1, 64, 64), dtype=np.int16))
        ds = dcmread(phantom.paths[0])
        ds.SOPClassUID = ds.file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
        ds.Modality = "OT"
        ds.SamplesPerPixel, ds.PhotometricInterpretation, ds.PlanarConfiguration = 3, "RGB", 0
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 8, 8, 7, 0
        ds.PixelData = np.arange(64 * 64 * 3, dtype=np.uint8).tobytes()
        ds.save_as(phantom.paths[0], enforce_file_format=True)
        source = load(root)
    view, _ = opened(source.series_id)
    if not rgb:
        view.pseudocolor_preset = "hotiron"
    frame = present(view)
    client = TestClient(fastapi_app)
    gsps = client.post(PATH, json=request(view, "dicom-gsps", frame.frame_id))
    assert gsps.status_code == 422 and gsps.json()["detail"]["code"] == "gsps-requires-grayscale"
    sr = client.post(PATH, json=request(view, "dicom-sr", frame.frame_id))
    assert sr.status_code == 200, sr.content[:200]
    doc = dcmread(io.BytesIO(sr.content))
    assert {e.value for e in doc.iterall() if e.keyword == "ReferencedSOPInstanceUID"} == {
        series_registry.get(source.series_id).instances[view.current_index].sop_instance_uid
    }


@pytest.mark.parametrize("numeric", [False, True])
@pytest.mark.parametrize("virtual", [False, True], ids=["separate-series", "single-uid"])
@pytest.mark.parametrize("kind", ["AX", "COR", "SAG"])
def test_volume_evidence_names_only_the_sampled_temporal_phase(tmp_path, numeric, virtual, kind):
    from pydicom.uid import generate_uid
    from app.schemas.dicom import LoadFolderRequest
    from tests.support.dicom_phantoms import write_ct_series
    from tests.test_numeric_dicom_export import export
    from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state

    _clear_viewer_state()
    try:
        study, shared_uid, frame_uid = generate_uid(), generate_uid(), generate_uid()
        by_phase = []
        for phase in (1, 2):
            uid = shared_uid if virtual else generate_uid()
            phantom = write_ct_series(
                tmp_path / str(phase), np.full((5, 32, 32), 50 * phase),
                study_uid=study, series_uid=uid, frame_of_reference_uid=frame_uid,
                series_description="Temporal 4D Lung" if virtual else f"Gated phase {phase}",
            )
            sops = set()
            for path in phantom.paths:
                ds = dcmread(path)
                sops.add(ds.SOPInstanceUID)
                if virtual:
                    ds.TemporalPositionIdentifier = phase
                    ds.InstanceNumber += 5 * (phase - 1)
                    ds.save_as(tmp_path / f"temporal-{phase}-{path.name}", enforce_file_format=True)
                    path.unlink()  # Both phases share one directory and one Series UID.
            by_phase.append(sops)
        summaries = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list
        assert len(summaries) == (1 if virtual else 2)
        phases = summaries[0].four_d_phases
        assert phases and len(phases) == 2
        seen = []
        for phase in phases:
            series = series_registry.get(phase.series_id)
            assert series.is_virtual == virtual
            expected = {i.sop_instance_uid for i in series.instances}
            assert expected in by_phase and expected not in seen
            seen.append(expected)
            view, initial = opened(series.series_id, kind)
            if numeric:
                _, snapshot = snapshot_for(view)
                doc = export(view, snapshot, "dicom-sr")
            else:
                points = [dict(x=.4, y=.45), dict(x=.6, y=.45), dict(x=.6, y=.55), dict(x=.4, y=.55)]
                apply(drawing(initial, subOpType="freeform", points=points))
                frame = present(view)
                result = post(view, "dicom-sr", frame, frame.measurements)
                assert result.status_code == 200, result.content[:200]
                doc = dcmread(io.BytesIO(result.content))
            assert doc.SOPClassUID == Comprehensive3DSRStorage
            studies = doc.CurrentRequestedProcedureEvidenceSequence
            assert len(studies) == 1 and studies[0].StudyInstanceUID == study
            evidence = studies[0].ReferencedSeriesSequence
            assert len(evidence) == 1 and evidence[0].SeriesInstanceUID == series.series_instance_uid
            refs = evidence[0].ReferencedSOPSequence
            assert {i.ReferencedSOPInstanceUID for i in refs} == expected and len(refs) == 5
            assert {e.value for e in doc.iterall() if e.keyword == "ReferencedFrameOfReferenceUID"} == {frame_uid}
    finally:
        _clear_viewer_state()
