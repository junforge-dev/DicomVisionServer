import numpy as np
import pytest
from pydicom import dcmread
from pydicom.uid import generate_uid

from app.schemas.dicom import LoadFolderRequest
from app.services.dicom_cache import dicom_cache
from app.services.four_d_service import four_d_service
from app.services.series_registry import series_registry
from tests.support.dicom_phantoms import write_ct_series


@pytest.fixture(autouse=True)
def isolated_registry():
    series_registry.clear()
    yield
    series_registry.clear()


def gated(root, study, frame, ordinal, percent, tags):
    phantom = write_ct_series(
        root / str(ordinal), np.ones((3, 5, 7)), study_uid=study, frame_of_reference_uid=frame,
        series_description=f"Scan^I{ordinal}, Gated, {percent}%A",
    )
    for index, path in enumerate(phantom.paths):
        ds = dcmread(path)
        for key, value in tags(index).items():
            setattr(ds, key, value)
        ds.save_as(path, enforce_file_format=True)


def check_groups(root, expected, monkeypatch):
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(root)))
    assert len(loaded.series_list) == len(expected)
    records = series_registry.list_all()
    monkeypatch.setattr(dicom_cache, "get", lambda *a, **k: pytest.fail("manifest requested pixels"))
    by_ordinal = {int(s.series_description.split("^I")[1].split(",")[0]): s for s in loaded.series_list}
    for ordinal, members in enumerate(expected):
        s = by_ordinal[ordinal]
        manifest = four_d_service.get_four_d_phases(s.series_id, records)
        assert (s.four_d_phase_count or 0) == manifest.four_d_phase_count == len(members)
        assert s.view_capabilities["4d"].supported == manifest.view_capability.supported == bool(members)
        assert {p.series_id for p in manifest.four_d_phases} == {by_ordinal[i].series_id for i in members}
        for i, other in by_ordinal.items():
            key = four_d_service.resolve_stable_phase_key(s.series_id, other.series_id, records)
            assert bool(key) == (i in members)
            if key:
                assert key == next(p.stable_phase_key for p in manifest.four_d_phases if p.series_id == other.series_id)


@pytest.mark.parametrize("case", ["review", "uid", "kernel", "algorithm", "internal-uid",
                                 "internal-kernel", "internal-algorithm"])
def test_gated_acquisition_conflicts(tmp_path, case, monkeypatch):
    study, frame, first, second = (generate_uid() for _ in range(4))
    for phase in range(2):
        def tags(index):
            internal = phase == 1 and index == 1
            return {
                "AcquisitionUID": second if (phase and case in ("review", "uid")) or (internal and case == "internal-uid") else first,
                "ConvolutionKernel": ["B30", "LUNG"] if (phase and case in ("review", "kernel")) or (internal and case == "internal-kernel") else ["B30", "SOFT"],
                "ReconstructionAlgorithm": "ITERATIVE" if (phase and case == "algorithm") or (internal and case == "internal-algorithm") else "FILTER_BACK_PROJ",
                "AcquisitionTime": "141500" if phase and case == "review" else "090000",
            }
        gated(tmp_path, study, frame, phase, phase * 10, tags)
    check_groups(tmp_path, [[], []], monkeypatch)


@pytest.mark.parametrize("known_identity", [True, False])
def test_clock_gap_alone_does_not_split_explicit_gated_phases(tmp_path, monkeypatch, known_identity):
    study, frame, uid = (generate_uid() for _ in range(3))
    identity = {"AcquisitionUID": uid, "ConvolutionKernel": "SOFT",
                "ReconstructionAlgorithm": "ITERATIVE"} if known_identity else {}
    for phase, tm in enumerate(("090000", "141500")):
        tags = {**identity, "AcquisitionDate": "20260311", "AcquisitionTime": tm,
                "AcquisitionDateTime": f"20260311{tm}+0800"}
        gated(tmp_path, study, frame, phase, phase * 10, lambda _: tags)
    check_groups(tmp_path, [[0, 1], [0, 1]], monkeypatch)


def test_two_distinct_acquisitions_and_untagged_series_do_not_bridge(tmp_path, monkeypatch):
    study, frame, a, b = (generate_uid() for _ in range(4))
    for ordinal, (uid, percent) in enumerate([(a, 0), (a, 10), (b, 0), (b, 10), (None, 20)]):
        gated(tmp_path, study, frame, ordinal, percent, lambda _: {"AcquisitionUID": uid} if uid else {})
    check_groups(tmp_path, [[0, 1], [0, 1], [2, 3], [2, 3], []], monkeypatch)


def test_slice_without_description_cannot_hide_conflicting_kernel(tmp_path, monkeypatch):
    study, frame = generate_uid(), generate_uid()
    for i in range(2):
        def tags(index):
            if i == 1 and index == 1:
                return {"SeriesDescription": "", "ConvolutionKernel": "LUNG"}
            return {"ConvolutionKernel": "SOFT"}
        # The missing description still partitions into the same series via its phase folder.
        gated(tmp_path / f"{i * 10}%", study, frame, i, i * 10, tags)
    check_groups(tmp_path, [[], []], monkeypatch)


def test_internal_conflict_cannot_fall_back_to_virtual_phases(tmp_path, monkeypatch):
    study, frame = generate_uid(), generate_uid()
    gated(tmp_path, study, frame, 0, 0, lambda index: {
        "TemporalPositionIdentifier": 1 + index % 2,
        "ConvolutionKernel": "SOFT" if index == 1 else "LUNG",
    })
    check_groups(tmp_path, [[]], monkeypatch)
    assert not any(s.is_virtual for s in series_registry.list_all())
