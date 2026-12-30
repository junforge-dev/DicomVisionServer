from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from pydicom.dataset import Dataset

from app.models.viewer import InstanceRecord, SeriesRecord, ViewRecord
from app.schemas.view import ViewSetSizeRequest
from app.services.viewer_service import ViewerService


def _build_stack_context(monkeypatch, *, width: int = 200, height: int = 100):
    service = ViewerService()
    instance = InstanceRecord(
        path=Path("stack-fit.dcm"),
        sop_instance_uid="1.2.3.4",
        instance_number=1,
        rows=height,
        columns=width,
    )
    series = SeriesRecord(
        series_id="stack-series",
        folder_path=".",
        series_instance_uid="1.2.3",
        study_instance_uid="1.2",
        patient_id="patient",
        patient_name="Patient",
        study_date="20260818",
        study_description="Stack fit",
        accession_number="ACC",
        modality="CT",
        series_description="Stack fit",
        instances=[instance],
    )
    dataset = Dataset()
    # DICOM order is [row, column]. The pixels are 200 x 100, but their
    # physical display extent is square: 200 mm x 200 mm.
    dataset.PixelSpacing = [2.0, 1.0]
    cached = SimpleNamespace(
        dataset=dataset,
        source_pixels=np.zeros((height, width), dtype=np.float32),
        window_width=400.0,
        window_center=40.0,
    )
    view = ViewRecord(
        view_id="stack-view",
        series_id=series.series_id,
        view_type="Stack",
        width=200,
        height=100,
    )

    monkeypatch.setattr("app.services.viewer.state.compat.series_registry.get", lambda *_args, **_kwargs: series)
    monkeypatch.setattr("app.services.viewer.state.compat.dicom_cache.get", lambda *_args, **_kwargs: cached)
    monkeypatch.setattr("app.services.viewer_service.view_registry.get", lambda *_args, **_kwargs: view)
    monkeypatch.setattr(service, "_resolve_representative_stack_index", lambda _series: 0)
    return service, series, view


def test_stack_resize_refits_an_untouched_auto_fit_view(monkeypatch) -> None:
    service, _series, view = _build_stack_context(monkeypatch)
    service._initialize_viewport(view)
    view.is_initialized = True

    assert view.zoom == pytest.approx(0.5)

    service.set_view_size(
        ViewSetSizeRequest(
            viewId=view.view_id,
            opType="setSize",
            size={"width": 400, "height": 200},
        )
    )

    assert view.zoom == pytest.approx(1.0)
    assert view.offset_x == pytest.approx(0.0)
    assert view.offset_y == pytest.approx(0.0)


@pytest.mark.parametrize(
    ("transform_field", "transform_value"),
    (
        ("zoom", 1.5),
        ("offset_x", 12.0),
        ("rotation_degrees", 90),
        ("hor_flip", True),
    ),
)
def test_stack_resize_preserves_a_user_transform(monkeypatch, transform_field: str, transform_value: object) -> None:
    service, _series, view = _build_stack_context(monkeypatch)
    service._initialize_viewport(view)
    view.is_initialized = True
    setattr(view, transform_field, transform_value)
    expected_zoom = view.zoom

    service.set_view_size(
        ViewSetSizeRequest(
            viewId=view.view_id,
            opType="setSize",
            size={"width": 400, "height": 200},
        )
    )

    assert view.zoom == pytest.approx(expected_zoom)
    assert getattr(view, transform_field) == transform_value


@pytest.mark.parametrize(
    ("scale", "offset", "rotation", "flip_x", "flip_y"),
    (
        (1.0, (0.0, 0.0), 90, False, False),
        (1.0, (0.0, 0.0), 0, True, True),
        (1.0, (32.0, 20.0), 0, False, False),
        (1.33, (0.0, 0.0), 0, False, False),
        (1.33, (32.0, -20.0), 270, True, False),
        (0.75, (-12.25, 5.0), 90, False, True),
    ),
)
def test_standalone_stack_resize_can_keep_relative_zoom(
    monkeypatch, scale, offset, rotation, flip_x, flip_y,
) -> None:
    service, _, view = _build_stack_context(monkeypatch)
    service._initialize_viewport(view)
    view.is_initialized = True
    view.zoom *= scale
    view.offset_x, view.offset_y = offset
    view.rotation_degrees = rotation
    view.hor_flip, view.ver_flip = flip_x, flip_y
    view.window_width, view.window_center = 1500.0, -600.0
    # 200x100 pixels with row spacing 2 and column spacing 1 cover 200x200 mm.
    for width, height in [(390, 844), (844, 390), (844, 255), (200, 100)]:
        service.set_view_size(
            ViewSetSizeRequest(
                viewId=view.view_id,
                opType="setSize",
                size={"width": width, "height": height},
                preserveRelativeZoom=True,
            )
        )
        assert view.zoom == pytest.approx(min(width, height) / 200 * scale)
        assert (view.offset_x, view.offset_y) == offset
        assert (view.rotation_degrees, view.hor_flip, view.ver_flip) == (rotation, flip_x, flip_y)
        assert (view.window_width, view.window_center, view.current_index) == (1500.0, -600.0, 0)


@pytest.mark.parametrize("kind", ["legacy", "four_d", "pet_stack"])
def test_relative_zoom_opt_in_is_limited_to_standalone_stacks(monkeypatch, kind: str) -> None:
    service, series, view = _build_stack_context(monkeypatch)
    service._initialize_viewport(view)
    view.is_initialized = True
    view.zoom = 1.25
    if kind == "four_d":
        view.uses_four_d_source = True
    if kind == "pet_stack":
        series.modality = "PT"
    service.set_view_size(
        ViewSetSizeRequest(
            viewId=view.view_id,
            opType="setSize",
            size={"width": 400, "height": 200},
            preserveRelativeZoom=kind != "legacy",
        )
    )
    assert view.zoom == pytest.approx(1.25)


def test_relative_stack_resize_uses_unrotated_physical_extent(monkeypatch) -> None:
    service, _, view = _build_stack_context(monkeypatch, width=300)
    service._initialize_viewport(view)
    view.is_initialized = True
    view.rotation_degrees = 90
    assert view.zoom == pytest.approx(0.5)
    for size, expected in [((300, 844), 1.0), ((844, 300), 1.5)]:
        service.set_view_size(
            ViewSetSizeRequest(
                viewId=view.view_id,
                opType="setSize",
                size={"width": size[0], "height": size[1]},
                preserveRelativeZoom=True,
            )
        )
        assert view.zoom == pytest.approx(expected)


@pytest.mark.parametrize(("zoom", "size", "expected"), [(4.0, 3200, 64.0), (0.05, 10, 0.01)])
def test_relative_stack_resize_respects_zoom_limits(monkeypatch, zoom, size, expected) -> None:
    service, _, view = _build_stack_context(monkeypatch)
    service._initialize_viewport(view)
    view.is_initialized = True
    view.zoom = zoom
    service.set_view_size(
        ViewSetSizeRequest(
            viewId=view.view_id,
            opType="setSize",
            size={"width": size, "height": size},
            preserveRelativeZoom=True,
        )
    )
    assert view.zoom == pytest.approx(expected)


def test_stack_zoom_reset_uses_the_same_physical_contain_fit_as_initialization(monkeypatch) -> None:
    service, series, view = _build_stack_context(monkeypatch)
    view.width = 400
    view.height = 200
    view.zoom = 4.0

    assert service._reset_view_zoom_state(view, series) is True

    assert view.zoom == pytest.approx(1.0)

