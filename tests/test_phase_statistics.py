"""A synchronized pose is not evidence for reusing another scan's pixels or units."""
import numpy as np
import pytest
from pydicom import dcmread
from pydicom.uid import generate_uid

from app.schemas.dicom import LoadFolderRequest
from app.services.series_registry import series_registry
from tests.support.dicom_phantoms import write_pet_bqml_series
from tests.test_four_d_mpr_sync import clean, phase_pair, sync, view
from tests.test_mpr_intensity import command, frame, register
from tests.test_numeric_slice import create_view
from tests.test_remote_drawing_frame import apply, present


def segment(ax):
    apply(command(ax, {"thresholdMode": "hu", "thresholdHu": 500}))


@pytest.mark.parametrize("geometry", [None, "heterogrid"])
@pytest.mark.parametrize("reverse", [False, True])
def test_phase_box_is_resampled_in_target_physical_volume(tmp_path, geometry, reverse):
    # The 40 mm box contains the full FOV in either grid. Only phase one
    # contains signal > 500 (all values have an additional 1000 HU).
    a, b = phase_pair(tmp_path, geometry)
    src, dst = (view(b), view(a)) if reverse else (view(a), view(b))
    frame(dst)
    segment(src)
    n = 6 if geometry else 5
    source_count, target_count = (n * 7 * 9, 0) if reverse else (0, n * 7 * 9)
    assert src.mpr_segmentation.threshold_regions[0].stats.sample_count == source_count
    sync(src, dst)
    result = frame(dst)
    stats = result["mprSegmentationConfig"]["thresholdRegions"][0]["stats"]
    assert stats["sampleCount"] == target_count
    assert present(dst).mpr_segmentation_config.threshold_regions[0].stats.sample_count == target_count
    assert src.mpr_segmentation.threshold_regions[0].stats.sample_count == source_count
    if target_count:
        assert stats["valueMean"] == pytest.approx(1034 + (n - 1) * 50)
    else:
        assert stats["status"] == "empty"


def test_phase_without_patient_frame_does_not_import_world_regions(tmp_path):
    a, b = phase_pair(tmp_path, "unknown-grid")
    src, dst = view(a), view(b)
    segment(src)
    sync(src, dst)
    assert not dst.mpr_segmentation.threshold_regions


def test_shared_geometry_does_not_declare_cbct_thresholds_as_hu(tmp_path):
    phase_pair(tmp_path)
    for p in (tmp_path / "1").glob("*.dcm"):
        ds = dcmread(p)
        ds.Modality = "CBCT"
        ds.RescaleType = "US"
        ds.save_as(p)
    a, b = sorted(series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list,
                  key=lambda s: s.series_description)
    src, dst = view(a), view(b)
    assert frame(dst)["mprSegmentationConfig"]["intensityContext"]["modality"] == "CBCT"
    segment(src)
    sync(src, dst)
    ctx = frame(dst)["mprSegmentationConfig"]["intensityContext"]
    assert ctx["modality"] == "CBCT" and ctx["unit"] != "HU"
    assert not dst.mpr_segmentation.threshold_regions


def test_matching_pet_series_with_different_display_units_keeps_its_own_threshold(tmp_path):
    series, _ = register(tmp_path, "PT")
    src = view(series)
    dst = create_view(series.series_id, "AX")
    frame(dst)
    apply(dict(viewId=dst.view_id, opType="petConfig", petUnit="kBqml"))
    apply(command(src, {"thresholdMode": "absolute", "thresholdValue": 1.1}))
    apply(command(dst, {"thresholdMode": "absolute", "thresholdValue": 2.005}))
    sync(src, dst)
    cfg = frame(dst)["mprSegmentationConfig"]
    assert cfg["intensityContext"]["unit"] == "kBqml"
    assert cfg["thresholdRegions"][0]["thresholdValue"] == 2.005
    assert cfg["thresholdRegions"][0]["stats"]["sampleCount"] == np.count_nonzero(
        np.arange(7 * 9 * 11) * 10 + 100 > 2005)


def test_pet_hotspot_and_voi_resampled_at_new_phase_not_copied(tmp_path):
    study, reference = generate_uid(), generate_uid()
    for phase in (0, 1):
        pixels = np.full((7, 9, 13), 100, dtype=np.float32)
        pixels[2:5, 3:6, 1:4] = 4000 if phase else 7000
        pixels[2:5, 3:6, 9:12] = 9000 if phase else 5000
        for path in write_pet_bqml_series(tmp_path / str(phase), pixels).paths:
            ds = dcmread(path)
            ds.StudyInstanceUID = study
            ds.FrameOfReferenceUID = reference
            ds.SeriesDescription = f"Dynamic phase {phase}"
            ds.save_as(path)
    a, b = sorted(series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list,
                  key=lambda s: s.series_description)
    src, dst = view(a), view(b)
    for pane in (src, dst):
        frame(pane)
        apply(dict(viewId=pane.view_id, opType="petConfig", petUnit="kBqml"))
    payload = command(src, {"thresholdMode": "percentMax", "thresholdPercentMax": 40})
    config = payload["mprSegmentationConfig"]
    config["thresholdRegions"][0]["componentMode"] = "hotspotConnected"
    config["voiSpheres"] = [{"id": "sphere", "centerWorld": [4, 8, 6], "radiusMm": 1}]
    apply(payload)
    sync(src, dst)
    for pane, voxel, peak, sphere in [(dst, 10, 9, 4), (src, 2, 7, 7)]:
        region = pane.mpr_segmentation.threshold_regions[0]
        assert region.stats.sample_count == 27
        assert region.stats.value_mean == pytest.approx(peak)
        assert pane.mpr_segmentation.voi_sphere.stats.value_mean == pytest.approx(sphere)
        expected = np.zeros((7, 9, 13), dtype=bool)
        expected[2:5, 3:6, voxel - 1:voxel + 2] = True
        np.testing.assert_array_equal(region.authoritative_mask, expected)


@pytest.mark.parametrize("geometry", [None, "heterogrid"])
def test_legacy_relative_box_only_transfers_on_identical_grid(tmp_path, geometry):
    a, b = phase_pair(tmp_path, geometry)
    src, dst = view(a), view(b)
    frame(src)
    apply({"viewId": src.view_id, "opType": "mprSegmentation", "actionType": "end",
           "mprSegmentationConfig": {"enabled": True, "lowerHu": 230, "upperHu": 1400,
                                     "voiBox": {"xMin": .25, "xMax": .80}}})
    sync(src, dst)
    if geometry:
        assert not dst.mpr_segmentation.legacy_enabled and dst.mpr_segmentation.voi_box is None
    else:
        assert dst.mpr_segmentation.legacy_enabled and dst.mpr_segmentation.voi_box.x_min == .25
