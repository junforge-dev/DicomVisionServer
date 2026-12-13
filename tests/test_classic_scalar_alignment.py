import pytest
import numpy as np
from fastapi import HTTPException
from pydicom import dcmread
from pydicom.dataset import Dataset
from pydicom.uid import CTImageStorage, SecondaryCaptureImageStorage

from app.services.mr_display import ct_hu_supported, scalar_unit
from app.services.pet_quantification import PET_UNIT_SUV_BW, build_pet_quantification_context
from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewQaWaterAnalyzeRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from app.services.dicom_compatibility import get_instances_volume_compatibility
from tests.support.dicom_phantoms import write_ct_series, write_pet_bqml_series
from tests.test_numeric_slice import create_view
from tests.test_pet_quantification import _quantitative_bqml_dataset


@pytest.mark.parametrize(("source", "kind", "expected"), [
    ("MGML", "DERIVED", "mg/mL"), ("US", "DERIVED", "a.u."),
    (None, "DERIVED", "a.u."), ("HU", "DERIVED", "HU"), (None, "ORIGINAL", "HU"),
])
def test_ct_scalar_domain(source, kind, expected):
    ds = Dataset()
    ds.Modality, ds.SOPClassUID = "CT", CTImageStorage
    ds.RescaleSlope, ds.RescaleIntercept = 1, -1024
    ds.ImageType = [kind, "PRIMARY", "AXIAL"]
    if source:
        ds.RescaleType = source
    assert scalar_unit(ds) == expected


def test_secondary_capture_labelled_ct_is_not_a_calibrated_ct_volume():
    ds = Dataset()
    ds.Modality, ds.SOPClassUID = "CT", SecondaryCaptureImageStorage
    ds.PhotometricInterpretation, ds.SamplesPerPixel = "MONOCHROME2", 1
    assert scalar_unit(ds) == "a.u."
    assert not ct_hu_supported(ds)


@pytest.mark.parametrize(("reference", "series_time", "valid"), [
    ("20260102000000", "000000", True),
    ("20260102000000", "000500", False),
    ("20260102002000", "000000", False),
    (None, None, False),
])
def test_whole_body_start_is_not_the_individual_bed_time(reference, series_time, valid):
    ds = _quantitative_bqml_dataset()
    ds.SeriesType = ["WHOLE BODY", "IMAGE"]
    if reference:
        ds.DecayCorrectionDateTime = reference
    if series_time:
        ds.SeriesDate, ds.SeriesTime = "20260102", series_time
    context = build_pet_quantification_context(ds)
    mapping = context.mapping_for(PET_UNIT_SUV_BW)
    if valid:
        expected_dose = 350_000_000 * 2 ** (-600 / 6586.2)
        assert mapping.scale == pytest.approx(70000 / expected_dose)
    else:
        assert mapping is None
        assert context.mapping_for("source") is not None


@pytest.mark.parametrize("conflict", [False, True])
def test_whole_body_reference_requires_agreement_across_instances(tmp_path, conflict):
    phantom = write_pet_bqml_series(tmp_path, np.full((3, 8, 8), 5000),
                                    acquisition_datetime="20260102123000", injection_datetime="20260102110000",
                                    radionuclide_half_life_s=3600, injected_dose_bq=100_000_000)
    for i, path in enumerate(phantom.paths):
        ds = dcmread(path)
        ds.SeriesType = ["WHOLE BODY", "IMAGE"]
        ds.SeriesDate = "20260102"
        ds.SeriesTime = "120100" if conflict and i == 2 else "120000"
        ds.save_as(path)
    series, = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list
    view = create_view(series.series_id, "PET")
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id), view.workspace_id)
    opt = next(x for x in frame.header.metadata["petInfo"]["unitOptions"] if x["unit"] == "SUVbw")
    assert opt["available"] is not conflict
    if not conflict:
        assert 5000 * opt["scale"] == pytest.approx(7.0)


def test_mixed_ct_volume_is_blocked_but_derived_stack_keeps_its_units(tmp_path):
    phantom = write_ct_series(tmp_path, np.full((3, 8, 8), 11))
    ds = dcmread(phantom.paths[1])
    ds.ImageType, ds.RescaleType = ["DERIVED", "SECONDARY", "AXIAL"], "MGML"
    ds.save_as(phantom.paths[1])
    item, = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list
    series = series_registry.get(item.series_id)
    view = create_view(series.series_id, "Stack")
    view.current_index = 1
    frame = request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=1), view.workspace_id)
    assert frame.header.layers[0].unit == "mg/mL"
    assert not get_instances_volume_compatibility(series.instances).supported
    with pytest.raises(HTTPException, match="HU"):
        viewer_service.analyze_qa_water(ViewQaWaterAnalyzeRequest(viewId=view.view_id, viewportKey="single"))
