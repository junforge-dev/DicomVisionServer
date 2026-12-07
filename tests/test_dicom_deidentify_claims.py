from io import BytesIO
from typing import get_args
from zipfile import ZipFile

import pydicom
import pytest
from pydicom.dataset import Dataset
from pydicom.uid import generate_uid

from app.schemas.dicom import DicomDeidentifyFieldKey, DicomDeidentifyRequest, LoadFolderRequest
from app.services.dicom_deidentify_service import dicom_deidentify_service
from app.services.series_registry import series_registry
from tests.test_dicom_deidentify_integrity import _write_phi_ct_slice


@pytest.mark.parametrize(("all_groups", "external_status", "external_methods"), [
    (False, None, False),
    (True, None, False),
    (False, "YES", True),
    (True, "YES", True),
    (False, "NO", True),
    (True, None, True),
])
def test_export_does_not_assert_identity_removal(tmp_path, all_groups, external_status, external_methods):
    path = tmp_path / "source.dcm"
    _write_phi_ct_slice(path, study_uid=generate_uid(), series_uid=generate_uid(),
                        instance_number=1, z_position=0)
    original = pydicom.dcmread(path)
    original.ImageComments = "Synthetic identifying text outside the selected groups"
    original.BurnedInAnnotation = "YES"
    if external_status is not None:
        original.PatientIdentityRemoved = external_status
    if external_methods:
        original.DeidentificationMethod = ["First external step", "Second external step"]
        method = Dataset()
        method.CodeValue, method.CodingSchemeDesignator = "113100", "DCM"
        method.CodeMeaning = "Basic Application Confidentiality Profile"
        original.DeidentificationMethodCodeSequence = [method]
    original.save_as(path, enforce_file_format=True)
    original_bytes = path.read_bytes()

    workspace = "deidentify-claims"
    try:
        series = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)), workspace)
        artifact = dicom_deidentify_service.deidentify_series(DicomDeidentifyRequest(
            seriesId=series.series_list[0].series_id,
            fieldKeys=list(get_args(DicomDeidentifyFieldKey)) if all_groups else ["datesAndTimes"],
        ), workspace_id=workspace)
        with ZipFile(BytesIO(artifact.content)) as archive:
            member, = archive.namelist()
            result = pydicom.dcmread(BytesIO(archive.read(member)))
    finally:
        series_registry.clear(workspace)

    assert path.read_bytes() == original_bytes
    assert result.StudyDate == ""
    assert result.PatientName == ("ANONYMIZED" if all_groups else original.PatientName)
    if all_groups:
        assert result.PatientID != original.PatientID
    else:
        assert result.PatientID == original.PatientID
    assert result.ImageComments == original.ImageComments
    assert result.BurnedInAnnotation == "YES" and result.PixelData == original.PixelData
    for keyword in ("PatientIdentityRemoved", "DeidentificationMethod", "DeidentificationMethodCodeSequence"):
        assert keyword not in result
