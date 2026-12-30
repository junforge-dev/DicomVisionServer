"""Unknown modality is readable as a native 2-D stack, without CT or PT claims."""
from io import BytesIO
import json
import struct

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
from pydicom import dcmread
import pytest

from app.api.routes.dicom import dicom_upload_service
from app.main import fastapi_app
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_numeric_slice import create_view


@pytest.fixture
def client(tmp_path, monkeypatch):
    _clear_viewer_state()
    monkeypatch.setattr(dicom_upload_service, "_upload_root", tmp_path / "uploads")
    yield TestClient(fastapi_app)
    _clear_viewer_state()


@pytest.mark.parametrize("entry, missing", [
    ("file", "absent"), ("folder", "absent"), ("upload", "empty"),
    ("upload", "absent"), ("folder", "known"),
])
def test_missing_modality_preserves_two_dimensional_source_only(client, tmp_path, entry, missing):
    volume = np.broadcast_to(np.array([31, 110, 225])[:, None, None], (3, 24, 32)).copy()
    volume[:, :, :8] = 0
    volume[:, :, 24:] = 255
    folder = tmp_path / "source"
    paths = write_ct_series(folder, volume, spacing_zyx_mm=(2, 1, 1)).paths
    for path in paths:
        ds = dcmread(path)
        ds.WindowWidth, ds.WindowCenter = 256, 128
        if missing == "absent":
            del ds.Modality
        elif missing == "empty":
            ds.Modality = ""
            del ds.RescaleType
            ds.Units = "BQML"
        ds.save_as(path, enforce_file_format=True)
    if entry == "upload":
        result = client.post("/api/v1/dicom/upload", files=[
            ("files", (path.name, path.read_bytes(), "application/dicom")) for path in reversed(paths)
        ])
    else:
        result = client.post("/api/v1/dicom/loadFolder", json={"folderPath": str(paths[0] if entry == "file" else folder)})
    assert result.status_code == 200
    summary, = result.json()["seriesList"]
    known = missing == "known"
    assert summary["modality"] == ("CT" if known else None)
    caps = summary["viewCapabilities"]
    assert caps["stack"]["supported"] and caps["montage"]["supported"]
    if not known:
        for capability in ("mpr", "3d", "fusion", "4d"):
            assert not caps[capability]["supported"]
        if summary["instanceCount"] > 1:
            assert caps["mpr"]["blockedCode"] == "missing-modality"
        for mode, code in (("MPR", 422), ("3D", 422), ("PET", 400)):
            response = client.post("/api/v1/view/create", json={"seriesId": summary["seriesId"], "viewType": mode})
            assert response.status_code == code
    else:
        assert caps["mpr"]["supported"]
    stack = create_view(summary["seriesId"], "Stack")
    count = summary["instanceCount"]
    assert count == (1 if entry == "file" else 3)
    for index in range(count):
        response = client.post("/api/v1/view/slice", json={"viewId": stack.view_id, "sliceIndex": index})
        assert response.status_code == 200
        size, = struct.unpack_from("<I", response.content)
        header = json.loads(response.content[4:4+size])
        assert header["metadata"]["modality"] == ("CT" if known else "")
        assert header["layers"][0]["unit"] == ("HU" if known else None)
        assert not header["metadata"].get("petInfo")
        assert header["metadata"]["sourceSopInstanceUid"] == dcmread(paths[index]).SOPInstanceUID
        assert response.content[4 + size:] == volume[index].astype("<f4").tobytes()
        stack.current_index = index
        png = viewer_service.render_view_by_id(stack.view_id, image_format="png")
        image = np.asarray(Image.open(BytesIO(png.image_bytes)).convert("L"))
        assert int(image[120, 160]) == int(volume[index, 12, 16])
