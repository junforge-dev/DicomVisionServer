import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread
from pydicom.uid import generate_uid

from app.schemas.view import ViewExportOverlaysPayload, ViewOperationRequest
from app.schemas.dicom import LoadFolderRequest
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series
from tests.test_numeric_dicom_export import snapshot_for
from tests.test_numeric_slice import create_view, _clear_viewer_state


@pytest.fixture(autouse=True)
def clear_viewer_state():
    _clear_viewer_state()
    try:
        yield
    finally:
        _clear_viewer_state()


def register_series(tmp_path, fault, *, one_slice):
    source = write_ct_series(
        tmp_path, np.zeros((5, 12, 12), dtype=np.int16), spacing_zyx_mm=(2, 1, .5)
    )
    for path in source.paths[1:2] if one_slice else source.paths:
        data = dcmread(path)
        if fault == "missing":
            del data.FrameOfReferenceUID
        elif fault == "invalid":
            data.FrameOfReferenceUID = "1.03.4"
        else:
            data.FrameOfReferenceUID = generate_uid()
        data.save_as(path, enforce_file_format=True)
    registered = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    return registered.series_list[0].series_id


@pytest.mark.parametrize("fault", ["mixed", "missing", "invalid"])
def test_mpr_rejects_inconsistent_frame_of_reference_before_sampling(tmp_path, fault):
    series_id = register_series(tmp_path, fault, one_slice=True)
    with pytest.raises(HTTPException, match="frame of reference") as failure:
        create_view(series_id, "COR")
    assert failure.value.status_code == 422


@pytest.mark.parametrize("numeric", [True, False], ids=["numeric", "image"])
@pytest.mark.parametrize("fault", ["missing", "invalid"])
def test_mpr_sr_requires_valid_frame_of_reference(tmp_path, numeric, fault):
    series_id = register_series(tmp_path, fault, one_slice=False)
    view = create_view(series_id, "COR")
    if numeric:
        _, snapshot = snapshot_for(view)
        args = {"client_snapshot": snapshot}
    else:
        viewer_service._handle_measurement(
            view,
            ViewOperationRequest(
                viewId=view.view_id, opType="measurement", subOpType="freeform",
                measurementId="p", points=[dict(x=.4, y=.4), dict(x=.55, y=.54), dict(x=.4, y=.54)],
            ),
        )
        args = {
            "overlays": ViewExportOverlaysPayload(
                measurements=[dict(measurementId="p", toolType="freeform", points=[])]
            )
        }
    with pytest.raises(HTTPException, match="FrameOfReferenceUID") as failure:
        viewer_service.export_view_by_id(
            view.view_id, "dicom-sr", workspace_id=view.workspace_id, **args
        )
    assert failure.value.status_code == 422
