import base64
import math
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydicom import dcmread
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid

from app.main import fastapi_app
from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewCreateRequest
from app.services.dicom_cache import dicom_cache
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry


def _write_ct_dicom(
    path: Path,
    stored_pixels: np.ndarray,
    *,
    pixel_spacing: tuple[float, float],
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
    study_instance_uid: str | None = None,
    series_instance_uid: str | None = None,
    instance_number: int = 1,
    padding_range: tuple[int, int] | None = None,
) -> None:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = CTImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    pixels = np.asarray(stored_pixels, dtype=np.uint16)
    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.SOPClassUID = file_meta.MediaStorageSOPClassUID
    dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    dataset.StudyInstanceUID = study_instance_uid or generate_uid()
    dataset.SeriesInstanceUID = series_instance_uid or generate_uid()
    dataset.PatientName = "Medical^Analysis"
    dataset.PatientID = "MEDICAL-ANALYSIS"
    dataset.Modality = "CT"
    dataset.SeriesDescription = "Medical analysis API truth"
    dataset.InstanceNumber = instance_number
    dataset.Rows, dataset.Columns = pixels.shape
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.PixelRepresentation = 0
    dataset.BitsStored = 16
    dataset.BitsAllocated = 16
    dataset.HighBit = 15
    dataset.PixelSpacing = [float(pixel_spacing[0]), float(pixel_spacing[1])]
    dataset.RescaleSlope = float(rescale_slope)
    dataset.RescaleIntercept = float(rescale_intercept)
    dataset.RescaleType = "HU"
    if padding_range:
        dataset.PixelPaddingValue, dataset.PixelPaddingRangeLimit = padding_range
    dataset.PixelData = pixels.tobytes()
    dataset.save_as(path, enforce_file_format=True)


def _register_stack_view(path: Path, *, workspace_id: str = "default"):
    loaded = series_registry.load_folder(
        LoadFolderRequest(folderPath=str(path)),
        workspace_id=workspace_id,
    )
    series_id = loaded.series_list[0].series_id
    created = view_registry.create(
        ViewCreateRequest(seriesId=series_id, viewType="Stack"),
        workspace_id=workspace_id,
    )
    view = view_registry.get(created.view_id, workspace_id=workspace_id)
    first_instance = series_registry.get(series_id, workspace_id=workspace_id).instances[0]
    dataset = dicom_cache.get(
        first_instance.sop_instance_uid,
        first_instance.path,
    ).dataset
    view.width = int(dataset.Columns)
    view.height = int(dataset.Rows)
    view.is_initialized = True
    return view


@pytest.fixture(autouse=True)
def _clear_medical_analysis_state():
    series_registry.clear()
    dicom_cache.clear()
    yield
    view_registry.delete_workspace("default")
    view_registry.delete_workspace("medical-a")
    view_registry.delete_workspace("medical-b")
    series_registry.clear()
    dicom_cache.clear()


def test_ramp_api_samples_exact_source_rectangle_and_does_not_assume_geometry(tmp_path: Path) -> None:
    path = tmp_path / "ramp.dcm"
    line = np.array([0,0,0,1,4,4,1,0,0,0])
    pixels = np.stack([line * 20 + 40, line * 60 + 40])
    _write_ct_dicom(path, pixels, pixel_spacing=(.7,.3), rescale_slope=2, rescale_intercept=-30)
    view = _register_stack_view(path)
    instance = series_registry.get(view.series_id).instances[0]
    source = {"seriesId":view.series_id,"index":0,"sopInstanceUid":instance.sop_instance_uid}
    req = {"viewId":view.view_id,"sourceSlice":source,"pixelCorners":[[9.5,1.5],[-.5,-.5]],
           "direction":"x","angleDegrees":23}
    post = lambda body: TestClient(fastapi_app).post("/api/v1/view/qa/ramp/analyze", json=body)
    response = post(req)
    assert response.status_code == 200, response.text
    data = response.json()
    assert data["sourceSlice"] == source and data["pixelBounds"] == [0,0,9,1]
    assert data["sampleCount"] == 20
    assert data["background"] == 50
    assert data["profile"] == (line * 80).tolist()
    assert data["fwhmMm"] == pytest.approx(.7)
    assert data["thicknessMm"] == pytest.approx(.7 * math.tan(math.radians(23)))
    identity_req = {"viewId":view.view_id,"index":0}
    identify = lambda body, **kwargs: TestClient(fastapi_app).post("/api/v1/view/qa/ramp/source",json=body, **kwargs)
    identity = identify(identity_req)
    assert identity.status_code == 200, identity.text
    assert identity.json()["sourceSlice"] == source
    assert len(identity.json()["fingerprint"]) == 64
    assert data["sourceFingerprint"] == identity.json()["fingerprint"]
    assert data["algorithmVersion"] == "ramp-v1" and data["computedAt"]
    assert identify({**identity_req,"index":1}).status_code == 409
    assert identify(identity_req, headers={"X-DicomVision-Workspace-Id":"elsewhere"}).status_code == 404
    picture = {"viewId":view.view_id,"sourceSlice":source,"fingerprint":data["sourceFingerprint"],
               "window":{"ww":480,"wl":290},"preset":"bw"}
    reference = lambda body, **kw: TestClient(fastapi_app).post("/api/v1/view/qa/ramp/reference",json=body,**kw)
    rendered = reference(picture)
    assert rendered.status_code == 200, rendered.text
    result = rendered.json()
    assert result["sourceSlice"] == source and result["fingerprint"] == picture["fingerprint"]
    assert result["spacingXyMm"] == pytest.approx([.3,.7])
    image = Image.open(BytesIO(base64.b64decode(result["png"])))
    assert image.size == (10,2)
    assert np.asarray(image.convert("L"))[1].tolist() == [0,0,0,63,255,255,63,0,0,0]
    assert reference(picture, headers={"X-DicomVision-Workspace-Id":"elsewhere"}).status_code == 404
    ds = dcmread(path)
    altered = ds.pixel_array.copy()
    altered[0,0] += 1
    ds.PixelData = altered.tobytes()
    ds.save_as(path, enforce_file_format=True)
    assert identify(identity_req).json()["fingerprint"] != data["sourceFingerprint"]
    assert reference(picture).status_code == 409
    assert post({**req, "sourceSlice":{**source, "sopInstanceUid":generate_uid()}}).status_code == 409
    assert TestClient(fastapi_app).post("/api/v1/view/qa/ramp/analyze", json=req,
        headers={"X-DicomVision-Workspace-Id": "another-workspace"}).status_code == 404
    for overrides in ({"pixelCorners":[[-1,0],[9,1]]}, {"direction":"y"}, {"angleDegrees":90}):
        assert post({**req, **overrides}).status_code == 422


@pytest.mark.parametrize("invalid", ["padding", "only-detector-spacing", "palette-indices"])
def test_ramp_requires_valid_scalar_patient_samples(tmp_path: Path, invalid: str):
    path = tmp_path / "source.dcm"
    _write_ct_dicom(path, np.array([[1,1,1,2,5,5,2,1,1,1]]), pixel_spacing=(.6,.2),
                    padding_range=(1,1) if invalid == "padding" else None)
    ds = dcmread(path)
    if invalid == "only-detector-spacing":
        ds.ImagerPixelSpacing = ds.PixelSpacing
        del ds.PixelSpacing
    elif invalid == "palette-indices":
        ds.PhotometricInterpretation = "PALETTE COLOR"
        for channel in (1, 2, 3):
            ds.add_new((0x0028, 0x1100 + channel), "US", [8, 0, 16])
            ds.add_new((0x0028, 0x1200 + channel), "OW", np.arange(8, dtype="<u2").tobytes())
    ds.save_as(path, enforce_file_format=True)
    view = _register_stack_view(path)
    response = TestClient(fastapi_app).post("/api/v1/view/qa/ramp/analyze", json={
        "viewId":view.view_id, "sourceSlice":{"seriesId":view.series_id, "index":0,
        "sopInstanceUid":ds.SOPInstanceUID}, "pixelCorners":[[0,0],[9,0]], "direction":"x", "angleDegrees":23})
    assert response.status_code == 422, response.text


def test_tukey_api_rejects_missing_background_at_image_boundary(tmp_path: Path) -> None:
    y,x = np.mgrid[:41,:41]-20
    path = tmp_path / "bead.dcm"
    _write_ct_dicom(path,np.rint(200+1000*np.exp(-.5*((x/2)**2+(y/3)**2))),pixel_spacing=(.7,.4))
    view = _register_stack_view(path)
    source = series_registry.get(view.series_id).instances[0]
    response = TestClient(fastapi_app).post("/api/v1/view/mtf/analyze",json={
        "viewId":view.view_id,"viewportKey":"single","sourceSliceIndex":0,"points":[],
        "sourceRegion":{"sopInstanceUid":source.sop_instance_uid,"pixelCorners":[[5,5],[35,35]]},
        "analysisMethod":"tukey_fft"})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "mtf-background-incomplete"


def test_gaussian_negative_lobes_at_image_edge_do_not_return_fitted_metrics(tmp_path: Path):
    x=np.arange(-8,9)/2
    profile=(2-x*x)*np.exp(-.5*x*x)
    path=tmp_path/"sharp.dcm"
    _write_ct_dicom(path,np.rint(5000+1000*np.outer(profile,profile)),pixel_spacing=(.7,.4))
    view=_register_stack_view(path)
    source=series_registry.get(view.series_id).instances[0]
    response=TestClient(fastapi_app).post("/api/v1/view/mtf/analyze",json={
        "viewId":view.view_id,"viewportKey":"single","sourceSliceIndex":0,"points":[],
        "sourceRegion":{"sopInstanceUid":source.sop_instance_uid,"pixelCorners":[[0,0],[16,16]]},
        "analysisMethod":"gaussian"})
    assert response.status_code==422
    assert response.json()["detail"]["code"]=="mtf-fallback-background-incomplete"
    assert "metrics" not in response.json()


def test_mtf_api_uses_real_dicom_pixel_spacing_for_frequency_and_fwhm(tmp_path: Path) -> None:
    size = 65
    sigma_pixels = 2.0
    spacing_mm = 0.5
    y_grid, x_grid = np.mgrid[:size, :size]
    center = (size - 1) / 2.0
    stored_pixels = np.rint(
        1000.0
        * np.exp(-((x_grid - center) ** 2 + (y_grid - center) ** 2) / (2.0 * sigma_pixels**2))
    ).astype(np.uint16)
    dicom_path = tmp_path / "mtf-physical-truth.dcm"
    _write_ct_dicom(
        dicom_path,
        stored_pixels,
        pixel_spacing=(spacing_mm, spacing_mm),
    )
    view = _register_stack_view(dicom_path)

    response = TestClient(fastapi_app).post(
        "/api/v1/view/mtf/analyze",
        json={
            "viewId": view.view_id,
            "viewportKey": "single",
            "points": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}],
        },
    )

    assert response.status_code == 200
    data = response.json()
    metrics = data["metrics"]
    expected_mtf50 = math.sqrt(math.log(2.0)) / (
        math.sqrt(2.0) * math.pi * sigma_pixels * spacing_mm
    )
    expected_mtf10 = math.sqrt(math.log(10.0)) / (
        math.sqrt(2.0) * math.pi * sigma_pixels * spacing_mm
    )
    expected_fwhm_mm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * sigma_pixels * spacing_mm

    assert data["viewId"] == view.view_id
    assert data["viewportKey"] == "single"
    assert data["isPlaceholder"] is False
    assert metrics["unit"] == "lp/mm"
    assert metrics["sampleCount"] == size * size
    assert metrics["peakValue"] == pytest.approx(1000.0)
    assert metrics["mtf50"] == pytest.approx(expected_mtf50, rel=0.04)
    assert metrics["mtf10"] == pytest.approx(expected_mtf10, rel=0.06)
    assert metrics["mtf50W"] == pytest.approx(expected_mtf50, rel=0.04)
    assert metrics["mtf10W"] == pytest.approx(expected_mtf10, rel=0.06)
    assert metrics["mtf50H"] == pytest.approx(expected_mtf50, rel=0.04)
    assert metrics["mtf10H"] == pytest.approx(expected_mtf10, rel=0.06)
    assert metrics["fwhmW"] == pytest.approx(expected_fwhm_mm, rel=0.04)
    assert metrics["fwhmH"] == pytest.approx(expected_fwhm_mm, rel=0.04)
    assert metrics["nyquistW"] == pytest.approx(1.0)
    assert metrics["nyquistH"] == pytest.approx(1.0)
    assert metrics["radialNyquist"] == pytest.approx(1.0)
    assert metrics["sourceSizeCorrected"] is False
    assert {warning["code"] for warning in data["qualityWarnings"]} == {"source-size-uncorrected"}
    assert data["curve"][0] == {"frequency": 0.0, "value": 1.0}
    assert all(
        data["curve"][index]["frequency"] <= data["curve"][index + 1]["frequency"]
        for index in range(len(data["curve"]) - 1)
    )


@pytest.mark.parametrize("row_spacing", [-.7, 0.])
def test_mtf_invalid_spacing_cannot_produce_physical_frequency(tmp_path: Path, row_spacing: float) -> None:
    pixels = np.zeros((33, 33), dtype=np.uint16)
    pixels[16, 16] = 1000
    path = tmp_path / "invalid-spacing.dcm"
    _write_ct_dicom(path, pixels, pixel_spacing=(row_spacing, .4))
    view = _register_stack_view(path)
    response = TestClient(fastapi_app).post("/api/v1/view/mtf/analyze", json={
        "viewId": view.view_id, "viewportKey": "single",
        "points": [{"x": 0., "y": 0.}, {"x": 1., "y": 1.}],
    })
    assert response.status_code == 200
    metrics = response.json()["metrics"]
    assert metrics["unit"] == "lp/pixel"
    assert metrics["nyquistW"] == metrics["nyquistH"] == .5


@pytest.mark.parametrize(("rotation", "flip", "linear"), [
    (0, False, [[4, 0], [0, 6]]),
    (90, True, [[0, -6], [-4, 0]]),
])
@pytest.mark.parametrize("width,height", [(480, 320), (481, 321), (480, 321), (481, 320)])
def test_mtf_displayed_source_edges_address_the_original_point_source(
        tmp_path, rotation, flip, linear, width, height):
    from app.services.viewer_service import viewer_service

    path = tmp_path / "source-edges.dcm"
    pixels = np.zeros((65, 65), dtype=np.uint16)
    pixels[24, 40] = 1200
    _write_ct_dicom(path, pixels, pixel_spacing=(.75, .5))
    view = _register_stack_view(path)
    view.width, view.height = width, height
    view.zoom, view.offset_x, view.offset_y = 8, 13, -9
    view.rotation_degrees, view.hor_flip = rotation, flip
    view.window_width, view.window_center = 1201, 600.5
    rendered = viewer_service.render_view_by_id(view.view_id, image_format="png")
    plane = rendered.meta.mtf_plane
    assert plane is not None
    assert plane.spacing_xy_mm == (.5, .75)
    canvas = np.array([width, height])
    size = np.array([plane.width, plane.height])

    # Locate the peak on the decoded bitmap independently of the published ROI matrix.
    image = np.asarray(Image.open(BytesIO(rendered.image_bytes)).convert("L"))
    # Source coordinates name sample centers. Canvas edge coordinates put the
    # central sample at W/2, H/2, halfway between pixels for even dimensions.
    center = canvas / 2 + [13, -9]
    point = np.array([40., 24.])
    source_center = (size - 1) / 2
    expected_edge = np.asarray(linear) @ (point - source_center) + center
    # Nearest raster centers straddle the marker for each even dimension.
    x, y = expected_edge - .5
    expected_peaks = {(row, col)
                      for row in [int(np.floor(y)), int(np.ceil(y))]
                      for col in [int(np.floor(x)), int(np.ceil(x))]}
    peaks = np.argwhere(image == image.max())
    assert set(map(tuple, peaks)) == expected_peaks
    # Bilinear sampling of a single bright source has separable tent weights.
    pitch = np.abs(linear).sum(axis=1)
    distance = np.abs(expected_edge - .5 - np.rint(expected_edge - .5))
    # This manual LINEAR_EXACT window spans [0, 1201], with byte truncation.
    peak = 1200 * np.prod(1 - distance / pitch)
    assert image.max() == int(255 * peak / 1201)
    measured_edge = peaks.mean(axis=0)[::-1] + .5
    a, b, c, d, e, f = plane.matrix

    def to_source_pixel(edge):
        source = np.linalg.solve([[a, c], [b, d]], (edge / canvas) - [e, f])
        return source * size - .5

    corners = np.array([[32.125, 16.875], [48.875, 32.125]])
    canvas_edges = (corners - source_center) @ np.transpose(linear) + center
    source = [to_source_pixel(point).tolist() for point in canvas_edges]
    result = TestClient(fastapi_app).post("/api/v1/view/mtf/analyze", json={
        "viewId": view.view_id, "viewportKey": "single", "points": [],
        "expectedFrameId": rendered.meta.frame_id, "sourceSliceIndex": plane.slice_index,
        "sourceRegion": {"sopInstanceUid": plane.sop_instance_uid, "pixelCorners": source},
    })
    assert result.status_code == 200
    assert result.json()["metrics"]["peakValue"] == 1200
    assert result.json()["metrics"]["sampleCount"] == 16 * 16
    np.testing.assert_allclose(source, corners, rtol=0, atol=1e-10)
    np.testing.assert_allclose(to_source_pixel(measured_edge), point, rtol=0, atol=1e-10)
    assert plane.model_dump(by_alias=True)["pixelOrigin"] == "edge"


def test_mtf_explicit_source_box_is_not_reprojected_by_the_server(tmp_path: Path) -> None:
    pixels = np.zeros((65, 65), dtype=np.uint16)
    pixels[24, 40] = 1200
    path = tmp_path / "source-box.dcm"
    _write_ct_dicom(path, pixels, pixel_spacing=(.7,.4))
    view = _register_stack_view(path)
    uid = series_registry.get(view.series_id).instances[0].sop_instance_uid
    payload = {"viewId":view.view_id, "viewportKey":"single", "sourceSliceIndex":0,
               "points":[{"x":0,"y":0},{"x":.1,"y":.1}],
               "sourceRegion":{"sopInstanceUid":uid, "pixelCorners":[[32.1,16.9],[48.9,32.1]]}}
    client = TestClient(fastapi_app)
    result = client.post("/api/v1/view/mtf/analyze", json=payload)
    assert result.status_code == 200
    assert result.json()["metrics"]["peakValue"] == 1200
    assert result.json()["metrics"]["sampleCount"] == 16 * 16
    assert result.json()["analysisMethod"] == "legacy"
    direct = client.post("/api/v1/view/mtf/analyze", json={**payload, "analysisMethod": "direct_fft"})
    assert direct.status_code == 200
    assert direct.json()["analysisMethod"] == "direct_fft"
    assert len(direct.json()["curveW"]) == 513
    for key, spacing in (("curveW", .4), ("curveH", .7)):
        curve = result.json()[key]
        assert curve[0] == {"frequency": 0, "value": 1}
        assert abs(curve[-1]["frequency"] - .5 / spacing) < 1e-6
        # A one-pixel impulse has a flat normalized spectrum on both axes.
        assert all(abs(point["value"] - 1) < 1e-6 for point in curve)
    payload["sourceRegion"]["sopInstanceUid"] = generate_uid()
    assert client.post("/api/v1/view/mtf/analyze", json=payload).status_code == 409


def test_mtf_api_uses_requested_source_slice_when_view_moves_before_analysis(tmp_path: Path) -> None:
    size = 33
    study_uid = generate_uid()
    series_uid = generate_uid()
    first_pixels = np.zeros((size, size), dtype=np.uint16)
    second_pixels = np.zeros((size, size), dtype=np.uint16)
    first_pixels[size // 2, size // 2] = 1000
    second_pixels[size // 2, size // 2] = 3000
    for index, pixels in enumerate((first_pixels, second_pixels), start=1):
        _write_ct_dicom(
            tmp_path / f"slice-{index}.dcm",
            pixels,
            pixel_spacing=(0.7, 0.7),
            study_instance_uid=study_uid,
            series_instance_uid=series_uid,
            instance_number=index,
        )

    view = _register_stack_view(tmp_path)
    view.current_index = 1

    response = TestClient(fastapi_app).post(
        "/api/v1/view/mtf/analyze",
        json={
            "viewId": view.view_id,
            "viewportKey": "single",
            "sourceSliceIndex": 0,
            "points": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}],
        },
    )

    assert response.status_code == 200
    assert response.json()["metrics"]["peakValue"] == pytest.approx(1000.0)
    assert view.current_index == 1


def test_mtf_api_rejects_missing_requested_source_slice(tmp_path: Path) -> None:
    pixels = np.zeros((33, 33), dtype=np.uint16)
    pixels[16, 16] = 1000
    dicom_path = tmp_path / "mtf-source-slice.dcm"
    _write_ct_dicom(dicom_path, pixels, pixel_spacing=(0.7, 0.7))
    view = _register_stack_view(dicom_path)

    response = TestClient(fastapi_app).post(
        "/api/v1/view/mtf/analyze",
        json={
            "viewId": view.view_id,
            "viewportKey": "single",
            "sourceSliceIndex": 5,
            "points": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}],
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "mtf-source-slice-unavailable"


@pytest.mark.parametrize("view_type", ["MPR", "AX", "COR", "SAG"])
def test_mtf_api_rejects_interpolated_mpr_views(tmp_path: Path, view_type: str) -> None:
    pixels = np.zeros((33, 33), dtype=np.uint16)
    pixels[16, 16] = 1000
    dicom_path = tmp_path / f"mtf-{view_type.lower()}.dcm"
    _write_ct_dicom(dicom_path, pixels, pixel_spacing=(0.7, 0.7))
    view = _register_stack_view(dicom_path)
    view.view_type = view_type

    response = TestClient(fastapi_app).post(
        "/api/v1/view/mtf/analyze",
        json={
            "viewId": view.view_id,
            "viewportKey": "mpr-ax",
            "points": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}],
        },
    )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "mtf-view-not-supported"
    assert "original 2D Stack or PET" in response.json()["detail"]["message"]


def test_mtf_api_auto_expands_small_roi_without_changing_returned_points(tmp_path: Path) -> None:
    pixels = np.zeros((33, 33), dtype=np.uint16)
    pixels[16, 16] = 1000
    dicom_path = tmp_path / "mtf-small-roi.dcm"
    _write_ct_dicom(dicom_path, pixels, pixel_spacing=(0.7, 0.7))
    view = _register_stack_view(dicom_path)
    points = [{"x": 0.48, "y": 0.48}, {"x": 0.52, "y": 0.52}]

    response = TestClient(fastapi_app).post(
        "/api/v1/view/mtf/analyze",
        json={"viewId": view.view_id, "viewportKey": "single", "points": points},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["points"] == points
    assert data["metrics"]["sampleCount"] == 81
    assert "roi-auto-expanded" in {warning["code"] for warning in data["qualityWarnings"]}


@pytest.mark.parametrize("dark", [False, True])
def test_mtf_small_roi_cannot_acquire_point_from_surrounding_pixels(tmp_path: Path, dark: bool) -> None:
    pixels = np.full((33, 33), 1000 if dark else 0, dtype=np.uint16)
    pixels[16, 19] = 0 if dark else 1000
    path = tmp_path / "neighbor.dcm"
    _write_ct_dicom(path, pixels, pixel_spacing=(1, 1))
    view = _register_stack_view(path)
    response = TestClient(fastapi_app).post("/api/v1/view/mtf/analyze", json={
        "viewId": view.view_id, "viewportKey": "single",
        "points": [{"x": .48, "y": .48}, {"x": .52, "y": .52}],
    })
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "mtf-source-outside-selection"


def test_mtf_empty_letterbox_cannot_become_image_edge_sample(tmp_path: Path) -> None:
    pixels = np.zeros((33, 33), dtype=np.uint16)
    pixels[16, 3] = 1000
    path = tmp_path / "edge.dcm"
    _write_ct_dicom(path, pixels, pixel_spacing=(1, 1))
    view = _register_stack_view(path)
    view.width = 101
    response = TestClient(fastapi_app).post("/api/v1/view/mtf/analyze", json={
        "viewId": view.view_id, "viewportKey": "single",
        "points": [{"x": .02, "y": .48}, {"x": .04, "y": .52}],
    })
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "mtf-roi-empty"


def test_mtf_api_returns_structured_reason_when_roi_has_no_point_source(tmp_path: Path) -> None:
    pixels = np.full((33, 33), 100, dtype=np.uint16)
    dicom_path = tmp_path / "mtf-no-source.dcm"
    _write_ct_dicom(dicom_path, pixels, pixel_spacing=(0.7, 0.7))
    view = _register_stack_view(dicom_path)

    response = TestClient(fastapi_app).post(
        "/api/v1/view/mtf/analyze",
        json={
            "viewId": view.view_id,
            "viewportKey": "single",
            "points": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}],
        },
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["code"] == "mtf-no-detectable-source"
    assert detail["message"]
    assert detail["suggestion"]


def test_mtf_api_accepts_original_pet_view(tmp_path: Path) -> None:
    pixels = np.zeros((33, 33), dtype=np.uint16)
    pixels[16, 16] = 1000
    dicom_path = tmp_path / "mtf-pet.dcm"
    _write_ct_dicom(dicom_path, pixels, pixel_spacing=(0.7, 0.7))
    view = _register_stack_view(dicom_path)
    view.view_type = "PET"

    response = TestClient(fastapi_app).post(
        "/api/v1/view/mtf/analyze",
        json={
            "viewId": view.view_id,
            "viewportKey": "single",
            "points": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}],
        },
    )

    assert response.status_code == 200
    assert response.json()["metrics"]["mtf50"] is None
    assert "mtf50-beyond-nyquist" in {
        warning["code"] for warning in response.json()["qualityWarnings"]
    }


def test_mtf_api_maps_dicom_row_column_spacing_to_h_w_metrics(tmp_path: Path) -> None:
    size = 81
    row_spacing, column_spacing = 0.8, 0.4
    physical_sigma = 1.6
    sigma_x = physical_sigma / column_spacing
    sigma_y = physical_sigma / row_spacing
    y_grid, x_grid = np.mgrid[:size, :size]
    center = (size - 1) / 2.0
    stored_pixels = np.rint(
        1000.0
        * np.exp(
            -(
                (x_grid - center) ** 2 / (2.0 * sigma_x**2)
                + (y_grid - center) ** 2 / (2.0 * sigma_y**2)
            )
        )
    ).astype(np.uint16)
    dicom_path = tmp_path / "mtf-anisotropic-spacing.dcm"
    _write_ct_dicom(
        dicom_path,
        stored_pixels,
        pixel_spacing=(row_spacing, column_spacing),
    )
    view = _register_stack_view(dicom_path)

    response = TestClient(fastapi_app).post(
        "/api/v1/view/mtf/analyze",
        json={
            "viewId": view.view_id,
            "viewportKey": "single",
            "points": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}],
        },
    )

    assert response.status_code == 200
    metrics = response.json()["metrics"]
    expected_mtf50 = math.sqrt(math.log(2.0)) / (math.sqrt(2.0) * math.pi * physical_sigma)
    expected_fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * physical_sigma
    assert metrics["mtf50W"] == pytest.approx(expected_mtf50, rel=0.02)
    assert metrics["mtf50H"] == pytest.approx(expected_mtf50, rel=0.02)
    assert metrics["fwhmW"] == pytest.approx(expected_fwhm, rel=0.03)
    assert metrics["fwhmH"] == pytest.approx(expected_fwhm, rel=0.03)
    assert metrics["nyquistW"] == pytest.approx(1.25)
    assert metrics["nyquistH"] == pytest.approx(0.625)


def test_water_qa_api_uses_rescaled_hu_and_anisotropic_physical_roi_size(tmp_path: Path) -> None:
    size = 256
    center = 128
    phantom_radius = 80
    stored_pixels = np.zeros((size, size), dtype=np.uint16)
    y_grid, x_grid = np.ogrid[:size, :size]
    water_mask = (x_grid - center) ** 2 + ((y_grid - center) * 2) ** 2 <= phantom_radius**2
    stored_pixels[water_mask] = 1007
    dicom_path = tmp_path / "water-physical-truth.dcm"
    _write_ct_dicom(
        dicom_path,
        stored_pixels,
        pixel_spacing=(1.0, 0.5),
        rescale_intercept=-1000.0,
    )
    view = _register_stack_view(dicom_path)

    response = TestClient(fastapi_app).post(
        "/api/v1/view/qa/water/analyze",
        json={
            "viewId": view.view_id,
            "viewportKey": "single",
            "metrics": ["accuracy", "uniformity", "noise"],
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ready"
    assert len(data["rois"]) == 6
    assert {roi["kind"] for roi in data["rois"]} == {"water", "noise"}
    assert data["metrics"]["accuracy"] == {
        "centerMean": 7.0,
        "deviationHu": 7.0,
        "targetHu": 0.0,
        "unit": "HU",
    }
    assert data["metrics"]["uniformity"]["peripheralMeans"] == [7.0, 7.0, 7.0, 7.0]
    assert data["metrics"]["uniformity"]["maxDeviation"] == 0.0
    noise = data["metrics"]["noise"]
    assert noise["stdDev"] == noise["noisePercent"] == 0.0
    assert noise["unit"] == "HU" and noise["sampleCount"] > 1500
    assert noise["diameterMm"] == pytest.approx(32., abs=1)

    center_stats = next(
        item for item in data["metrics"]["uniformity"]["roiStats"] if item["id"] == "center"
    )
    assert center_stats["mean"] == 7.0
    assert center_stats["sizeUnit"] == "mm"
    assert center_stats["areaUnit"] == "mm2"
    assert center_stats["height"] == pytest.approx(center_stats["width"], abs=0.02)
    assert center_stats["area"] == pytest.approx(
        math.pi * (center_stats["width"] / 2.0) * (center_stats["height"] / 2.0),
        abs=0.15,
    )


    client = TestClient(fastapi_app)
    def configured(metrics, **geometry):
        return client.post("/api/v1/view/qa/water/analyze",json={"viewId":view.view_id,
            "viewportKey":"single", "metrics":metrics, "waterGeometry":geometry})
    custom = configured(["uniformity","noise"], waterDiameterMm=12, noiseDiameterMm=24, edgeClearanceMm=5).json()
    circles = {r["id"]:r for r in custom["rois"]}
    assert circles["center"]["sourceRadii"] == [12.,6.]
    assert circles["noise"]["sourceRadii"] == [24.,12.]
    expected_offset = custom["sample"]["phantomDiameterMm"]/2 - 6 - 5
    assert circles["left"]["sourceCenter"][0] == pytest.approx(circles["center"]["sourceCenter"][0]-expected_offset/.5)
    cx, cy = circles["noise"]["sourceCenter"]
    assert custom["metrics"]["noise"]["sampleCount"] == int(np.sum(((x_grid-cx)*.5)**2+(y_grid-cy)**2<=12**2))
    assert [r["id"] for r in configured(["noise"], noiseDiameterMm=20).json()["rois"]] == ["noise"]
    assert [r["id"] for r in configured(["accuracy"], waterDiameterMm=10).json()["rois"]] == ["center"]
    assert configured(["uniformity"], edgeClearanceMm=60).json()["status"] == "error"
    assert configured(["noise"], noiseDiameterMm=120).json()["status"] == "error"
    assert configured(["noise"], noiseDiameterMm=1).status_code == 422


def test_air_restore_identity_binds_pixels_calibration_and_geometry_not_display_or_import(tmp_path: Path):
    from pydicom import dcmread

    path = tmp_path / "original.dcm"
    pixels = np.arange(48*64, dtype=np.uint16).reshape(48, 64)
    _write_ct_dicom(path, pixels, pixel_spacing=(1., .5))
    def fingerprint(name, **changes):
        series_registry.clear()
        dicom_cache.clear()
        ds = dcmread(path)
        for tag, value in changes.items():
            setattr(ds, tag, value)
        dst = tmp_path / name
        ds.save_as(dst, enforce_file_format=True)
        view = _register_stack_view(dst)
        result = TestClient(fastapi_app).post("/api/v1/view/qa/water/analyze",json={
            "viewId":view.view_id, "viewportKey":"single", "metrics":["air"]})
        assert result.status_code == 200
        return result.json()["sample"]["sourceFingerprint"]
    source = fingerprint("a.dcm")
    assert len(source) == 64 and int(source, 16)
    assert fingerprint("moved.dcm", WindowWidth=40., WindowCenter=20.) == source
    changed = pixels.copy()
    changed[-1,-1] += 1
    for i, tags in enumerate([{"PixelData":changed.tobytes()}, {"PixelSpacing":[2.,.5]},
                              {"ImagePositionPatient":[0.,0.,5.]}, {"ImageOrientationPatient":[0.,1.,0.,0.,0.,1.]},
                              {"FrameOfReferenceUID":generate_uid()}, {"RescaleIntercept":-1000.},
                              {"SOPInstanceUID":generate_uid()}]):
        assert fingerprint(f"modified-{i}.dcm", **tags) != source


def test_manual_air_uses_source_pixels_without_a_detected_boundary(tmp_path: Path):
    y, x = np.indices((128, 144))
    stored = 10 + (x+y) % 5
    stored[64, 72] = 510  # Retain the outlier: placement is manual, not a HU filter.
    stored[80, 100] = 0
    path = tmp_path / "manual.dcm"
    _write_ct_dicom(path, stored, pixel_spacing=(1., .5), rescale_slope=2, rescale_intercept=-1020.,
                    padding_range=(0, 0))
    view = _register_stack_view(path)
    uid = series_registry.get(view.series_id).instances[0].sop_instance_uid
    url = "/api/v1/view/qa/water/analyze"
    req = {"viewId": view.view_id, "viewportKey": "single", "metrics": ["air"],
           "sourceSlice": {"index":0,"seriesId":view.series_id,"sopInstanceUid":uid}}
    client = TestClient(fastapi_app)
    def place(center, diameter=10):
        return client.post(url, json={**req, "airPlacement": {"center": center, "diameterMm": diameter}})
    result = place([72,64])
    assert result.status_code == 200 and result.json()["status"] == "ready"
    sample = stored[((x-72)*.5)**2 + (y-64)**2 <= 25] * 2 - 1020
    air = result.json()["metrics"]["air"]
    assert (air["mean"], air["stdDev"], air["sampleCount"]) == (round(sample.mean(),2), round(sample.std(),2), sample.size)
    assert result.json()["sample"]["phantomDiameterMm"] is None
    assert result.json()["sample"]["sourceSize"] == [144, 128]
    circles = [{"id":"air","center":[72,64],"diameterMm":10}, {"id":"air-2","center":[40,32],"diameterMm":8}]
    def batch(items):
        return client.post(url, json={**req, "airPlacements":items})
    both = batch(circles).json()
    assert [r["id"] for r in both["rois"]] == ["air","air-2"]
    assert both["metrics"]["air"] is None  # No pooled or arbitrary first-circle value.
    for circle, row in zip(circles, both["metrics"]["airRois"], strict=True):
        cx, cy = circle["center"]
        values = stored[((x-cx)*.5)**2 + (y-cy)**2 <= (circle["diameterMm"]/2)**2] * 2 - 1020
        assert (row["id"], row["mean"], row["stdDev"], row["sampleCount"]) == (
            circle["id"], round(values.mean(),2), round(values.std(),2), values.size)
    rejected = batch([circles[0],dict(circles[1],center=[0,0])]).json()
    assert rejected["status"] == "error" and rejected["rois"] == []
    assert batch([]).json()["status"] == "ready"  # Delete last is not automatic placement.
    assert batch([circles[0],circles[0]]).status_code == 422
    assert batch([dict(circles[0],id="air-1")]).status_code == 422
    limit = [dict(circles[0],id=f"air-{n}") for n in range(2,34)]
    assert len(batch(limit).json()["rois"]) == 32
    assert batch([circles[0],*limit]).status_code == 422
    assert client.post(url,json={**req,"airPlacements":[],"airPlacement":circles[0]}).status_code == 422
    for center, diameter in [([100,80],10), ([2,2],10), ([72,64],2)]:
        assert place(center, diameter).json()["metrics"]["air"] is None
    req.pop("sourceSlice")
    assert batch([]).status_code == 422
    assert place([72,64]).status_code == 422


def test_water_qa_stack_sample_is_explicit_and_does_not_navigate_the_view(tmp_path: Path):
    study, series = generate_uid(), generate_uid()
    y, x = np.ogrid[:128, :144]
    for index in range(2):
        stored = np.where((x-72)**2 + (y-64)**2 <= 30**2, 1002 + 20*index, 0)
        _write_ct_dicom(tmp_path / f"{index}.dcm", stored, pixel_spacing=(1., 1.),
                        study_instance_uid=study, series_instance_uid=series,
                        instance_number=index+1, rescale_intercept=-1000.)
    view = _register_stack_view(tmp_path)
    instances = series_registry.get(view.series_id).instances
    view.current_index = 1
    client = TestClient(fastapi_app)
    url = "/api/v1/view/qa/water/analyze"
    request = {"viewId": view.view_id, "viewportKey": "single", "metrics": ["accuracy"]}
    target = {"index": 0, "seriesId": view.series_id, "sopInstanceUid": instances[0].sop_instance_uid}
    result = client.post(url, json={**request, "sourceSlice": target})
    assert result.status_code == 200
    assert result.json()["metrics"]["accuracy"]["centerMean"] == 2
    assert result.json()["sample"]["index"] == 0
    assert result.json()["sample"]["spacingXY"] == [1., 1.]
    fingerprint = result.json()["sample"].get("sourceFingerprint")
    assert fingerprint and len(fingerprint) == 64
    air = client.post(url,json={**request,"metrics":["air"],"sourceSlice":target})
    assert air.json()["sample"]["sourceFingerprint"] == fingerprint
    assert client.post(url,json=request).json()["sample"]["sourceFingerprint"] != fingerprint
    circle = {"id":"center","center":[74,65],"diameterMm":8}
    manual = {**request,"sourceSlice":target,"waterPlacements":[circle]}
    edited = client.post(url,json=manual)
    assert edited.status_code == 200
    assert edited.json()["rois"][0]["sourceCenter"] == circle["center"]
    assert edited.json()["metrics"]["accuracy"]["centerMean"] == 2
    for change in ({"sourceSlice":None},{"waterPlacements":[circle,circle]},
                   {"waterPlacements":[{**circle,"id":"top"}]}, {"airPlacements":[]}):
        assert client.post(url,json={**manual,**change}).status_code == 422
    assert client.post(url,json={**manual,"sourceSlice":{**target,"index":1}}).status_code == 409
    for change in ({"index": 2}, {"index": 1}, {"seriesId": "wrong"}):
        assert client.post(url, json={**request, "sourceSlice": {**target, **change}}).status_code == 409
    assert view.current_index == 1
    assert client.post(url, json=request).json()["metrics"]["accuracy"]["centerMean"] == 22


@pytest.mark.parametrize("has_padding", [False, True])
def test_air_qa_excludes_declared_padding_after_rescale(tmp_path: Path, has_padding: bool):
    y, x = np.ogrid[:256, :256]
    stored = np.where((x-128)**2 + (y-128)**2 <= 60**2, 510, (x+y) % 5 + 10)
    path = tmp_path / "air.dcm"
    _write_ct_dicom(path, stored, pixel_spacing=(1., 1.), rescale_slope=2, rescale_intercept=-1020,
                    padding_range=(10, 14) if has_padding else None)
    view = _register_stack_view(path)
    response = TestClient(fastapi_app).post("/api/v1/view/qa/water/analyze", json={
        "viewId": view.view_id, "viewportKey": "single", "metrics": ["accuracy", "air"],
    })
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "ready" and result["metrics"]["accuracy"]["centerMean"] == 0
    if has_padding:
        assert result["metrics"]["air"] is None and result["message"]
    else:
        assert -997 < result["metrics"]["air"]["mean"] < -995
        assert result["metrics"]["air"]["sampleCount"] == 317


@pytest.mark.parametrize(("metric", "reason"), [
    ("accuracy", "No water phantom contour was detected in the current image."),
    ("air", "Automatic external air placement requires an identifiable phantom boundary."),
])
def test_water_qa_api_returns_structured_error_when_no_phantom_is_detected(tmp_path: Path, metric: str, reason: str) -> None:
    dicom_path = tmp_path / "uniform-no-phantom.dcm"
    _write_ct_dicom(
        dicom_path,
        np.full((64, 64), 1000, dtype=np.uint16),
        pixel_spacing=(1.0, 1.0),
        rescale_intercept=-1000.0,
    )
    view = _register_stack_view(dicom_path)

    response = TestClient(fastapi_app).post(
        "/api/v1/view/qa/water/analyze",
        json={"viewId": view.view_id, "viewportKey": "single", "metrics": [metric]},
    )

    assert response.status_code == 200
    body = response.json()
    sample = body.pop("sample")
    if metric == "air":
        assert sample["sourceSlice"]["index"] == 0 and sample["phantomDiameterMm"] is None
    else:
        assert sample is None
    assert body == {
        "viewId": view.view_id,
        "viewportKey": "single",
        "rois": [],
        "metrics": {"accuracy": None, "uniformity": None, "noise": None, "air": None},
        "status": "error",
        "message": reason,
    }


@pytest.mark.parametrize(
    "endpoint,payload",
    [
        (
            "/api/v1/view/mtf/analyze",
            {"viewportKey": "single", "points": [{"x": 0.0, "y": 0.0}, {"x": 1.0, "y": 1.0}]},
        ),
        (
            "/api/v1/view/qa/water/analyze",
            {"viewportKey": "single", "metrics": ["accuracy"]},
        ),
    ],
)
def test_medical_analysis_apis_reject_cross_workspace_view_access(
    tmp_path: Path,
    endpoint: str,
    payload: dict,
) -> None:
    dicom_path = tmp_path / "workspace-isolation.dcm"
    pixels = np.zeros((32, 32), dtype=np.uint16)
    pixels[16, 16] = 1000
    _write_ct_dicom(dicom_path, pixels, pixel_spacing=(1.0, 1.0))
    view = _register_stack_view(dicom_path, workspace_id="medical-a")

    response = TestClient(fastapi_app).post(
        endpoint,
        headers={"X-DicomVision-Workspace-Id": "medical-b"},
        json={"viewId": view.view_id, **payload},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "viewId not found"
