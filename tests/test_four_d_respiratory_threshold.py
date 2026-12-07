import numpy as np
import pydicom
import pytest
from pydicom.uid import generate_uid

from app.schemas.dicom import LoadFolderRequest
from app.services.four_d_service import four_d_service
from app.services.series_registry import SeriesRegistry
from tests.support.dicom_phantoms import write_ct_series


@pytest.mark.parametrize("include_delay", [False, True])
def test_amplitude_threshold_is_not_a_temporal_phase(tmp_path, include_delay):
    study, frame = generate_uid(), generate_uid()
    for index, name in enumerate(("a", "b")):
        phantom = write_ct_series(tmp_path / name, np.full((3, 6, 6), index),
                                  study_uid=study, frame_of_reference_uid=frame)
        for path in phantom.paths:
            ds = pydicom.dcmread(path)
            ds.RespiratoryTriggerDelayThreshold = 10.0 + index
            if include_delay:
                ds.NominalRespiratoryTriggerDelayTime = (125.501, 125.504)[index]
            ds.save_as(path, enforce_file_format=True)

    registry = SeriesRegistry()
    result = registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    assert len(result.series_list) == 2
    for series in result.series_list:
        manifest = four_d_service.get_four_d_phases(series.series_id, registry.list_all())
        assert series.is_four_d_series == manifest.is_four_d_series == include_delay
        expected = ["Phase 125.501ms", "Phase 125.504ms"] if include_delay else []
        assert [p.label for p in manifest.four_d_phases] == expected
