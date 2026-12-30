"""A HU-based filter must never run on uncalibrated intensities."""

from copy import deepcopy
from io import BytesIO

from fastapi import HTTPException
import numpy as np
from PIL import Image
import pydicom
import pytest

from app.models.viewer import ViewRecord
from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewOperationRequest
from app.services import viewer_service as viewer_api
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from app.services.volume_rendering.vtk_volume_renderer import VtkVolumeRenderer
from tests.support.dicom_phantoms import write_ct_series, write_mr_series, write_pet_bqml_series
from tests.test_dicom_calculation_truth import clear_viewer_state
from tests.test_mr_volume_intensity import mr_phantom
from tests.test_numeric_slice import create_view


def load_source(path, kind):
    data = mr_phantom()[::3, ::2, ::2]
    if kind == "MR":
        write_mr_series(path, data)
    elif kind == "PT":
        write_pet_bqml_series(path, data)
    else:
        source = write_ct_series(path, np.where(data, data // 20 + 200, -1000))
        if kind != "CT":
            for index, filename in enumerate(source.paths):
                ds = pydicom.dcmread(filename)
                if kind == "CBCT":
                    ds.Modality = "CBCT"  # Even a stored RescaleType=HU is insufficient here.
                elif kind == "none" or (kind == "partial" and index == 3):
                    del ds.Modality
                elif kind == "US" and index == 3:
                    ds.RescaleType = "US"
                elif kind == "scout" and index == 3:
                    ds.ImageType = ["ORIGINAL", "PRIMARY", "LOCALIZER"]
                ds.save_as(filename, enforce_file_format=True)
    summary = series_registry.load_folder(LoadFolderRequest(folderPath=str(path)))
    registered = series_registry.get(summary.series_id)
    if kind == "partial":
        # The scanner normally partitions a missing Modality. Exercise the
        # downstream guard also on a legacy record containing both partitions.
        partitions = series_registry.list_all(workspace_id=registered.workspace_id)
        registered = next(item for item in partitions if item.modality == "CT")
        others = [instance for item in partitions if not item.modality for instance in item.instances]
        assert len(others) == 1 and others[0].ct_hu_supported is not True
        registered.instances.insert(3, others[0])
    return registered


def request(view, enabled, *, legacy=False, claimed=None):
    options = {"removeBed": enabled}
    if claimed is not None:
        options["supportsRemoveBed"] = claimed
    return ViewOperationRequest(
        viewId=view.view_id, opType="volumeRenderOptions",
        **(options if legacy else {"volumeRenderOptions": options}),
    )


@pytest.mark.parametrize("kind", ["CBCT", "MR", "PT", "none", "partial", "US", "scout"])
def test_uncalibrated_source_rejects_legacy_enable_and_claimed_capability(tmp_path, clear_viewer_state, kind):
    series = load_source(tmp_path, kind)
    view = ViewRecord(view_id="case", view_type="3D", series_id=series.series_id, workspace_id=series.workspace_id)
    # Clipping is available on a current camera even without HU calibration.
    frame_id, _ = viewer_service._build_remote_frame_identity(view, series)
    view.volume_camera = (frame_id, (.02, 0, 0, .01, 0, 0, -.02, .99, 0, 0, 0, 1))
    points = [{"x": .1, "y": .1}, {"x": .7, "y": .1}, {"x": .6, "y": .8}]
    assert viewer_service._handle_volume_clip(view, ViewOperationRequest(
        viewId=view.view_id, opType="volumeClip", subOpType="outside", points=points,
    ))
    before = deepcopy(view.transform)
    for payload in (
        request(view, True, legacy=True),
        request(view, True),
        request(view, True, claimed=True),
    ):
        with pytest.raises(HTTPException) as failure:
            viewer_service._handle_volume_render_options(view, payload)
        assert failure.value.status_code == 422
        assert failure.value.detail["code"] == "bed-removal-requires-hu-ct"
        assert view.transform == before
    assert viewer_service._handle_volume_render_options(view, request(view, False))
    assert view.transform == before


def test_stale_filter_cannot_reuse_a_preprocessed_ct_for_an_unverified_source(
    tmp_path, clear_viewer_state, monkeypatch,
):
    series = load_source(tmp_path, "CT")
    view = ViewRecord(view_id="case", view_type="3D", series_id=series.series_id, workspace_id=series.workspace_id)
    volume = np.full((4, 4, 4), 80., np.float32)
    calls = []

    def remove_bed(pixels, *, transverse_axis):
        calls.append(True)
        return pixels + 7

    monkeypatch.setattr(viewer_service, "_remove_bed_from_render_volume", remove_bed)
    assert viewer_service._handle_volume_render_options(view, request(view, True, legacy=True))

    def render():
        return viewer_service._prepare_3d_render_volume(view, series, volume, (1., 1., 1.), "sample")

    np.testing.assert_array_equal(render()[0], volume + 7)
    series.instances[-1].ct_hu_supported = None
    with pytest.raises(HTTPException) as failure:
        render()
    assert failure.value.status_code == 422 and calls == [True]
    assert viewer_service._handle_volume_render_options(view, request(view, False))
    assert render()[0] is volume


@pytest.mark.parametrize("kind", ["CT", "CBCT", "MR", "PT"])
def test_removal_capability_follows_registered_source_on_actual_frames(
    tmp_path, clear_viewer_state, kind, monkeypatch,
):
    series = load_source(tmp_path, kind)
    view = create_view(series.series_id, "3D")
    renderer = VtkVolumeRenderer()
    monkeypatch.setattr(viewer_api, "_get_vtk_volume_renderer", lambda: renderer)
    viewer_service._initialize_3d_viewport(view)
    view.is_initialized = True
    capable = kind == "CT"

    def render(enabled=False):
        result = viewer_service.render_view_by_id(view.view_id, image_format="png")
        meta = result.meta.model_dump(by_alias=True)
        if capable:
            assert meta["volumeValueUnit"] == "HU"
        else:
            assert "volumeValueUnit" not in meta
        options = meta["volumeRenderOptions"]
        assert options["supportsRemoveBed"] is capable
        assert options["removeBed"] is enabled
        return np.asarray(Image.open(BytesIO(result.image_bytes)).convert("RGB"))

    try:
        first = render()
        operation = request(view, True, claimed=not capable)
        operation = ViewOperationRequest.model_validate({
            **operation.model_dump(by_alias=True), "volumeValueUnit": "US" if capable else "HU",
        })
        assert "volumeValueUnit" not in operation.model_dump(by_alias=True)
        assert "supportsRemoveBed" not in operation.volume_render_options.model_dump(by_alias=True)
        if capable:
            assert viewer_service._handle_volume_render_options(view, operation)
            render(True)
        else:
            with pytest.raises(HTTPException):
                viewer_service._handle_volume_render_options(view, operation)
            np.testing.assert_array_equal(first, render())
        assert viewer_service._handle_volume_render_options(view, request(view, False))
        np.testing.assert_array_equal(first, render())
    finally:
        renderer.drop_session(view.view_id)
