"""The standardized PET grid has separate ranges from the native stack."""
import numpy as np
from fastapi.testclient import TestClient

from app.main import fastapi_app
from app.schemas.view import ViewOperationRequest
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.test_pet_resampled_grid import open_view, write_pair


def test_mpr_reopen_and_reset_reuse_only_standardized_pet_ranges(tmp_path, monkeypatch):
    write_pair(tmp_path)
    client = TestClient(fastapi_app)
    rows = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(tmp_path)}).json()["seriesList"]
    pet = next(row["seriesId"] for row in rows if row["modality"] == "PT")
    scans = []
    original = np.nanpercentile

    def count(samples, *args, **kwargs):
        if np.size(samples) >= 11 * 13 * 3:
            scans.append(np.size(samples))
        return original(samples, *args, **kwargs)

    monkeypatch.setattr(np, "nanpercentile", count)

    def render(view):
        info = viewer_service.render_view_by_id(view, image_format="png").meta.pet_info
        assert (info.pet_window_min, info.pet_window_max) == (info.auto_window_min, info.auto_window_max)
        return info.auto_window_max

    native = open_view(client, pet, "PET")
    render(native)
    assert scans
    scans.clear()
    for index in range(2):
        views = [open_view(client, pet, kind, viewGroupKey=f"mpr-reopen-{index}") for kind in ("AX", "COR", "SAG")]
        ranges = [render(view) for view in views]
        assert ranges[0] == ranges[1] == ranges[2]
        if index == 0:
            assert scans, "Native PET ranges cannot replace standardized grid ranges"
            scans.clear()
        else:
            assert not scans, "Reopening an unchanged grid must reuse its ranges"
        viewer_service.handle_view_operation(
            ViewOperationRequest(viewId=views[0], opType="reset", subOpType="view"), defer_render=True,
        )
        assert [render(view) for view in views] == ranges
        assert not scans, "Group reset must not rescan every pane"
        for view in views:
            view_registry.delete(view)
