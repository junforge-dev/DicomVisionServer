"""PET auto windows must describe actual display values on the selected grid."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pydicom
import pytest
from fastapi.testclient import TestClient

from app.main import fastapi_app
from app.schemas.view import ViewOperationRequest
from app.services.pet_quantification import (
    apply_pet_mapping,
    build_pet_quantification_context,
    derive_pet_auto_range,
)
from app.services.viewer_service import ViewerService, viewer_service
from tests.support.dicom_phantoms import write_pet_bqml_series
from tests.test_pet_resampled_grid import numeric, open_view, write_pair


def _ranges(info):
    return {
        option["unit"]: (option["autoWindowMin"], option["autoWindowMax"])
        for option in info["unitOptions"]
    }


def _sparse_pair(tmp_path, offset):
    paths = write_pair(tmp_path, origin_offsets=(0,) * 5)
    # Of 715 samples, only 2 are hot. Source excludes zero background.
    # When that background maps to +3 SUV, the 99.5th percentile is 3.
    for index, path in enumerate(paths):
        ds = pydicom.dcmread(path)
        ds.Units = "CNTS"
        ds.RescaleSlope = 1
        code = pydicom.Dataset()
        code.CodingSchemeDesignator, code.CodeValue, code.CodeMeaning = "UCUM", "g/ml{SUVbw}", "SUVbw"
        mapping = pydicom.Dataset()
        mapping.MeasurementUnitsCodeSequence = [code]
        mapping.RealWorldValueFirstValueMapped, mapping.RealWorldValueLastValueMapped = 0, 20000
        mapping.RealWorldValueSlope, mapping.RealWorldValueIntercept = .001, offset
        ds.RealWorldValueMappingSequence = [mapping]
        pixels = np.zeros_like(ds.pixel_array)
        if index == 2:
            pixels[4:6, 6] = 20000
        ds.PixelData = pixels.tobytes()
        ds.save_as(path, enforce_file_format=True)

    client = TestClient(fastapi_app)
    items = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)}).json()["seriesList"]
    return client, {item["modality"]: item["seriesId"] for item in items}


@pytest.mark.parametrize("offset", [3.0, -3.0, 0.0])
def test_sparse_positive_background_changes_percentile_population(tmp_path, offset):
    client, ids = _sparse_pair(tmp_path, offset)
    for kind in ("Stack", "PET", "AX", "FusionOverlayAxial"):
        fusion = kind.startswith("Fusion")
        view = open_view(client, ids["CT"] if fusion else ids["PT"], kind,
                         **({"secondarySeriesId": ids["PT"]} if fusion else {}))
        header, _ = numeric(client.post("/api/v1/view/slice", json={"viewId": view}))
        windows = _ranges(header["metadata"]["petInfo"])
        assert windows["source"] == (0.0, 20000.0)
        assert windows["SUVbw"] == (min(0.0, offset), 3.0 if offset > 0 else 20.0 + offset)
        assert windows["kBqml"] == (None, None)
        if kind != "Stack":
            info = viewer_service.render_view_by_id(view, image_format="png").meta.pet_info
            assert _ranges(info.model_dump(by_alias=True)) == windows
            assert windows[info.pet_unit] == (info.auto_window_min, info.auto_window_max)


@pytest.mark.parametrize("switch", [False, True])
def test_fusion_negative_auto_window_restores_the_original_pixels(tmp_path, switch):
    client, ids = _sparse_pair(tmp_path, -3.)
    view = open_view(client, ids["CT"], "FusionOverlayAxial", secondarySeriesId=ids["PT"])

    def render(bounds, **configuration):
        if configuration:
            viewer_service.handle_view_operation(
                ViewOperationRequest(viewId=view, opType="fusionConfig", **configuration), defer_render=True,
            )
        result = viewer_service.render_view_by_id(view, image_format="png")
        info = result.meta.pet_info
        assert (info.pet_window_min, info.pet_window_max) == bounds
        return result.image_bytes

    render((-3., 17.))
    render((-3., 17.), fusionAlpha=.42)
    original = render((-3., 17.), pseudocolorPreset="hotiron")
    # Legacy upper-only tools retain their explicitly zero-based range.
    render((0., 6.25), fusionPetWindowMax=6.25)
    if switch:
        render((0., 20000.), fusionPetUnit="source")
    assert render((-3., 17.), fusionPetUnit="SUVbw", fusionPetWindowMin=-3., fusionPetWindowMax=17.) == original
    render((-3., 17.), fusionAlpha=.6)
    assert render((-3., 17.), fusionAlpha=.42) == original
    # No scale conversion of an arbitrary range into a verified auto window.
    render((0., 6.25), fusionPetUnit="SUVbw", fusionPetWindowMin=-3., fusionPetWindowMax=6.25)
    assert render((-3., 17.), fusionPetUnit="SUVbw", fusionPetWindowMin=-3., fusionPetWindowMax=17.) == original


def _service(tmp_path, monkeypatch):
    phantom = write_pet_bqml_series(
        tmp_path, np.full((2, 3, 4), 20000), injected_dose_bq=100_000_000.0,
        radionuclide_half_life_s=3600, injection_datetime="20260101231000",
    )
    ds = pydicom.dcmread(phantom.paths[0])
    context = build_pet_quantification_context(ds)
    service = ViewerService()
    series = SimpleNamespace(series_id="synthetic", instances=[])
    monkeypatch.setattr(service, "_build_series_volume_cache_key", lambda s: "fixed")
    monkeypatch.setattr(service, "_get_reference_instance_and_cache", lambda s: (None, SimpleNamespace(dataset=ds)))
    return service, series, context


def test_windows_match_actual_float32_values_on_each_grid_after_switching(tmp_path, monkeypatch):
    service, series, context = _service(tmp_path, monkeypatch)
    native = np.resize(np.array([np.nan, -12, 0, 1, 202, 20000], dtype=np.float32), (4, 5, 7))
    standard = native * .25
    for kind, raw in (("native", native), ("standardized", standard), ("native", native)):
        expected = {u: derive_pet_auto_range(apply_pet_mapping(raw, m), u) for u, m in context.mappings.items()}
        for unit in ("SUVbw", "kBqml", "source", "SUL", "SUVbw"):
            display = service._build_fusion_pet_display_volume(series, raw, unit, source_kind=kind)
            info = service._build_pet_info(
                series, display, window_width=13.125, window_center=6.5625, pseudocolor_preset="hotiron"
            )
            options = _ranges(info.model_dump(by_alias=True))
            assert options[unit] == display.auto_range == expected[unit]
            assert {k: options[k] for k in expected} == expected
            if unit == "SUVbw":
                assert display.auto_range[1] == float(np.float32(20000 * (1 if kind == "native" else .25)) * np.float32(.0014))
        mapped = [d for key, d in service._pet_display_volume_cache.items()
                  if key[:2] == ("fixed", kind) and not np.shares_memory(d.volume, raw)]
        assert len(mapped) == 1


def test_eviction_during_cold_window_scan_cannot_reinstall_old_data(tmp_path, monkeypatch):
    from app.services.viewer import shared

    service, series, _ = _service(tmp_path, monkeypatch)
    original = np.full((3, 4, 5), 20000., dtype=np.float32)
    changed = original / 2
    entered, proceed = Event(), Event()

    def scan(values, unit):
        if not entered.is_set():
            entered.set()
            assert proceed.wait(5)
        return derive_pet_auto_range(values, unit)

    monkeypatch.setattr(shared, "derive_pet_auto_range", scan)

    def open_grid(raw):
        return service._build_fusion_pet_display_volume(series, raw, "SUVbw").auto_range

    with ThreadPoolExecutor(max_workers=1) as worker:
        first = worker.submit(open_grid, original)
        assert entered.wait(5)
        try:
            service._handle_series_volume_cache_evict("fixed", original)
            second = open_grid(changed)
        finally:
            proceed.set()
        assert first.result()[1] == second[1] * 2
        assert open_grid(changed) == second
        assert len(service._pet_display_volume_cache) == 1
        assert service._pet_display_volume_cache_bytes == changed.nbytes


def test_three_planes_once_per_source_and_no_background_converted_copies(tmp_path, monkeypatch):
    from app.services.viewer import shared

    service, series, context = _service(tmp_path, monkeypatch)
    raw = np.full((3, 4, 5), 20000., dtype=np.float32)
    calls = []
    original = shared.PetAutoWindows.resolve

    def resolve(windows, source, calibration):
        result = original(windows, source, calibration)
        calls.append(result)
        return result

    monkeypatch.setattr(shared.PetAutoWindows, "resolve", resolve)
    with ThreadPoolExecutor(max_workers=3) as workers:
        displays = list(workers.map(
            lambda u: service._build_fusion_pet_display_volume(series, raw, u),
            ("SUVbw", "source", "kBqml"),
        ))
    assert calls and all(values is calls[0] for values in calls)
    assert set(calls[0]) == set(context.mappings)
    assert all(isinstance(v, float) for pair in calls[0].values() for v in pair)
    assert sum(not np.shares_memory(d.volume, raw) for d in service._pet_display_volume_cache.values()) == 1
    assert all(d.unit_ranges is calls[0] for d in displays)
    service._handle_series_volume_cache_evict("native-stack::fixed", raw)
    assert service._pet_auto_windows == {}
    assert not service._pet_display_volume_cache and not service._pet_display_volume_cache_bytes
