"""An export must only refer to the registered image or the exact sampled volume."""
from io import BytesIO

import numpy as np
import pytest
from pydicom import dcmread

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series
from tests.test_document_identity import fresh, set_uid
from tests.test_remote_drawing_frame import apply, drawing, opened, present
from tests.test_remote_structured_geometry import post


@pytest.mark.usefixtures("fresh")
@pytest.mark.parametrize("mode", ["Stack", "AX"])
@pytest.mark.parametrize("broken", [
    "valid", "missing-study", "zero-study", "missing-series", "zero-series",
    "zero-sop", "zero-last-sop", "zero-frame",
])
def test_offered_and_written_geometry_requires_identifiable_sources(tmp_path, mode, broken):
    paths = write_ct_series(tmp_path, np.arange(3 * 16 * 16).reshape(3, 16, 16)).paths
    for index, path in enumerate(paths):
        ds = dcmread(path)
        if broken.endswith("study"):
            set_uid(ds, "StudyInstanceUID", "" if broken.startswith("missing") else "0.0")
        elif broken.endswith("series"):
            set_uid(ds, "SeriesInstanceUID", "" if broken.startswith("missing") else "0.0")
        elif broken == "zero-frame":
            ds.FrameOfReferenceUID = "0.0"
        elif broken.endswith("sop") and index == (2 if broken == "zero-last-sop" else 1):
            set_uid(ds, "SOPInstanceUID", "0.0")
        ds.save_as(path, enforce_file_format=True)

    image, = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list
    view, initial = opened(image.series_id, mode)
    stack = mode == "Stack"
    if stack:
        view.current_index = 1
        initial = present(view)
        apply(drawing(initial, points=[dict(x=.35, y=.35), dict(x=.55, y=.35)]))
    else:
        points = [dict(x=.4, y=.45), dict(x=.6, y=.45), dict(x=.6, y=.55), dict(x=.4, y=.55)]
        apply(drawing(initial, subOpType="freeform", points=points))
    frame = present(view)
    request = SliceRequest(viewId=view.view_id, **({"sliceIndex": 1} if stack else {}))
    sampled = request_slice(viewer_service, request, view.workspace_id)
    # A standalone 2D source does not depend on the frame of reference or a different slice.
    allowed = broken == "valid" or (stack and broken in {"zero-last-sop", "zero-frame"})
    for kind in (["dicom-sr", "dicom-gsps"] if stack else ["dicom-sr"]):
        response = post(view, kind, frame, frame.measurements)
        if allowed:
            assert response.status_code == 200
            written = dcmread(BytesIO(response.content))
            expected = [paths[1]] if stack else paths
            assert {e.value for e in written.iterall() if e.keyword == "ReferencedSOPInstanceUID"} == {
                dcmread(p).SOPInstanceUID for p in expected
            }
        else:
            assert response.status_code in (409, 422)
            assert response.headers["content-type"].startswith("application/json")
    assert bool(frame.supports_source_geometry_export) is allowed
    assert bool(sampled.header.metadata.get("supportsSourceGeometryExport")) is allowed
