from pathlib import Path

import numpy as np
import pytest
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid

from app.schemas.dicom import LoadFolderRequest
from app.services.four_d_service import four_d_service
from app.services.series_registry import series_registry
from tests.support.dicom_phantoms import write_ct_series


@pytest.fixture(autouse=True)
def clear_registry():
    series_registry.clear()
    yield
    series_registry.clear()


def write_phase(path, study, frame, ordinal, percent, *, base="P4^P101^S300", suffix="A"):
    write_ct_series(
        path, np.ones((3, 5, 7)), study_uid=study, frame_of_reference_uid=frame,
        series_description=f"{base}^I{ordinal:05d}, Gated, {percent:.1f}%{suffix}",
    )


def test_indexed_gated_percentages_define_one_ordered_group(tmp_path: Path):
    study, frame = generate_uid(), generate_uid()
    for i in reversed(range(10)):
        write_phase(tmp_path / str(i), study, frame, i + 3, 10 * i)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    records = series_registry.list_all()
    assert len(loaded.series_list) == 10
    for root in loaded.series_list:
        manifest = four_d_service.get_four_d_phases(root.series_id, records)
        assert root.four_d_phase_count == manifest.four_d_phase_count == 10
        assert root.four_d_phases == manifest.four_d_phases
        assert manifest.view_capability.supported
        assert [p.label for p in manifest.four_d_phases] == [f"Phase {i}%" for i in range(0, 100, 10)]
        assert len({p.stable_phase_key for p in manifest.four_d_phases if p.stable_phase_key}) == 10


def test_indexed_gated_group_ignores_folder_aliases_and_separates_acquisitions(tmp_path):
    study, frame = generate_uid(), generate_uid()
    # All share a legacy phase-folder key and geometry; neither is evidence of this cycle.
    for i, (st, fr, base, suffix) in enumerate([
        (study, frame, "P4^P101^S300", "A"), (study, frame, "P4^P101^S300", "A"),
        (study, frame, "P4^P101^S301", "A"), (study, frame, "P4^P101^S300", "B"),
        (study, generate_uid(), "P4^P101^S300", "A"), (generate_uid(), frame, "P4^P101^S300", "A"),
    ]):
        write_phase(tmp_path / f"Lung Phase {i}", st, fr, i + 3, 10*i, base=base, suffix=suffix)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    for root in loaded.series_list:
        expected = 2 if root.series_description.endswith((" 0.0%A", " 10.0%A")) else 0
        assert (root.four_d_phase_count or 0) == expected
        assert four_d_service.get_four_d_phases(root.series_id, series_registry.list_all()).four_d_phase_count == expected


@pytest.mark.parametrize(("text", "expected"), [
    ("P4^P101^S300^I00013, Gated, 100%A", None),
    ("Dose 50% P17^I00013, Gated, 100.00%A", None),
    ("Lung 4D 100%", "100%"),
    ("Dose 50% P17, Gated, 100%A", None),
    ("Dose 50% P17^I00004, Gated, 12.5%A", "12.5%"),
    ("Dose 50% P17^I00004, Gated, 99.999%A", "99.999%"),
    ("Dose 50% P17^I00004, Gated, 100.1%A", None),
])
def test_gated_phase_value_is_the_trailing_percentage(text, expected):
    phase = four_d_service.extract_phase_from_text(text)
    assert (phase.label_value if phase else None) == expected


def test_gated_import_partition_never_falls_back_to_phase_folder_or_filename(tmp_path):
    dataset = Dataset()
    path = tmp_path / "Phase 60" / "Phase 70.dcm"
    for percent, key in ((12.5, "12.5%"), (100, "")):
        dataset.SeriesDescription = f"Dose 50% P17^I3, Gated, {percent}%A"
        assert series_registry._build_series_phase_partition_key(tmp_path, path, dataset) == key


def test_gated_terminal_phase_and_percent_in_acquisition_name(tmp_path):
    study, frame = generate_uid(), generate_uid()
    for i, (base, percent) in enumerate([
        ("Dose 50% P17", 100), ("Dose 50% P17", 0), ("Dose 50% P17", 12.5),
        ("Dose 60% P17", 25), ("Dose 50% P17", 100.1),
    ]):
        write_phase(tmp_path / f"Lung Phase {i}", study, frame, i + 3, percent, base=base)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    for root in loaded.series_list:
        manifest = four_d_service.get_four_d_phases(root.series_id, series_registry.list_all())
        if root.series_description.startswith("Dose 60%") or ", Gated, 100." in root.series_description:
            assert not root.is_four_d_series and not manifest.is_four_d_series
        else:
            assert manifest.four_d_phases == root.four_d_phases
            assert [p.label for p in manifest.four_d_phases] == ["Phase 0%", "Phase 12.5%"]


def test_non_gated_100_percent_remains_eligible_without_gated_folder_alias(tmp_path):
    study, frame = generate_uid(), generate_uid()
    for i, desc in enumerate(("Lung 0%", "Lung 100%", "Lung^I003, Gated, 100%A", "Lung, Gated, 100%A")):
        write_ct_series(tmp_path / f"Lung Phase {i}", np.ones((3, 5, 7)), study_uid=study,
                        frame_of_reference_uid=frame, series_description=desc)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    for root in loaded.series_list:
        manifest = four_d_service.get_four_d_phases(root.series_id, series_registry.list_all())
        if "Gated" in root.series_description:
            assert not root.is_four_d_series and not manifest.is_four_d_series
        else:
            assert root.four_d_phases == manifest.four_d_phases
            assert [p.label for p in manifest.four_d_phases] == ["Phase 0%", "Phase 100%"]
            assert all("Gated" not in series_registry.get(p.series_id).series_description for p in manifest.four_d_phases)


def test_duplicate_gated_percentage_does_not_select_an_arbitrary_series(tmp_path):
    study, frame = generate_uid(), generate_uid()
    for i, percent in enumerate((0, 10, 10)):
        write_phase(tmp_path / f"Lung Phase {i}", study, frame, i + 3, percent)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    for root in loaded.series_list:
        assert not root.is_four_d_series
        assert not four_d_service.get_four_d_phases(root.series_id, series_registry.list_all()).is_four_d_series


@pytest.mark.parametrize(("case", "expected"), [
    ("shared-frame-shifted", 2), ("absent", 2), ("absent-shifted", 0), ("mixed", 0),
])
def test_gated_frame_and_grid_evidence(tmp_path, case, expected):
    study, frame = generate_uid(), generate_uid()
    for i in range(2):
        folder = tmp_path / str(i)
        write_phase(folder, study, frame, i + 3, 10 * i)
        for path in folder.glob("*.dcm"):
            ds = dcmread(path)
            if case.startswith("absent") or (case == "mixed" and i and ds.InstanceNumber == 1):
                del ds.FrameOfReferenceUID
            if case.endswith("shifted") and i:
                ds.ImagePositionPatient[0] += .25
            ds.save_as(path, enforce_file_format=True)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    for root in loaded.series_list:
        manifest = four_d_service.get_four_d_phases(root.series_id, series_registry.list_all())
        assert (root.four_d_phase_count or 0) == manifest.four_d_phase_count == expected
        assert manifest.view_capability.supported == bool(expected)
