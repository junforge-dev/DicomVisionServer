"""Keep the pixel, the label and the mark for a stack or montage slot on one registration."""

from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydicom import dcmread
from pydicom.uid import generate_uid

from app.main import fastapi_app
from app.schemas.dicom import LoadFolderRequest
from app.services.dicom_cache import dicom_cache
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from tests.test_dicom_tags_api import _create_test_dicom


@pytest.fixture
def reload_series(tmp_path):
    series_registry.clear()
    dicom_cache.clear()
    uid = generate_uid()

    def register(*indexes):
        for index in indexes:
            path = tmp_path / f"slice-{index}.dcm"
            _create_test_dicom(path, series_instance_uid=uid, instance_number=index)
            dataset = dcmread(path)
            dataset.PixelData = (10 * index).to_bytes(2, "little") * 4
            dataset.save_as(path, enforce_file_format=True)
        loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
        assert len(loaded.series_list) == 1
        return loaded.series_list[0]

    try:
        yield register
    finally:
        series_registry.clear()
        dicom_cache.clear()


def read(client, name, series_id):
    params = {"seriesId": series_id}
    if name == "series-corner-info":
        return client.post("/api/v1/dicom/cornerInfo", json=params)
    if name != "display-config":
        params["sliceIndex"] = 1
    if name in ("tile", "preview"):
        params.update({"wl": 20, "ww": 40})
    if name == "preview":
        params["renderIntent"] = "preview"
        name = "tile"
    return client.get(f"/api/v1/dicom/montage/{name}", params=params)


@pytest.mark.parametrize("name", ["display-config", "corner-info", "series-corner-info", "tile", "preview"])
def test_montage_identifies_the_ordered_source_across_a_front_insert(reload_series, name):
    client = TestClient(fastapi_app)
    first = reload_series(2, 3)
    for extra in [(), (1,)]:
        row = first if not extra else reload_series(*extra)
        assert row.series_id == first.series_id
        assert row.data_version and row.data_version.startswith("volume::")
        if extra:
            assert row.data_version != first.data_version
        # Check the in-process tile cache as well.
        for _ in range(2):
            response = read(client, name, row.series_id)
            assert response.status_code == 200
            assert response.headers["cache-control"] == "no-store"
            assert response.headers.get("X-DicomVision-Data-Version") == row.data_version
            index = response.headers.get("X-DicomVision-Slice-Index")
            assert index == (None if name in ("display-config", "series-corner-info") else "1")
            if name in ("tile", "preview"):
                with Image.open(BytesIO(response.content)) as tile:
                    assert tile.format == "WEBP"
                    # With slice 1 inserted, zero-based slot 1 now holds value 20 instead of 30.
                    value = tile.convert("L").getpixel((tile.width // 2, tile.height // 2))
                    assert value == pytest.approx(130 if extra else 196, abs=6)


@pytest.mark.parametrize(("name", "method"), [
    ("display-config", "get_montage_display_config"),
    ("corner-info", "get_montage_corner_info"),
    ("series-corner-info", "get_series_corner_info"),
    ("tile", "get_montage_tile_webp"),
    ("preview", "get_montage_tile_webp"),
])
def test_montage_discards_output_replaced_during_render(reload_series, name, method, monkeypatch):
    client = TestClient(fastapi_app)
    initial = reload_series(2, 3)
    target = series_registry if method == "get_montage_tile_webp" else viewer_service
    render = getattr(target, method)
    replacements = []

    def late(*args, **kwargs):
        result = render(*args, **kwargs)
        new = reload_series(1)
        assert new.series_id == initial.series_id and new.data_version != initial.data_version
        replacements.append(new)
        return result

    with monkeypatch.context() as patch:
        patch.setattr(target, method, late)
        response = read(client, name, initial.series_id)
    assert len(replacements) == 1
    assert response.status_code == 409
    assert "X-DicomVision-Data-Version" not in response.headers
    assert initial.series_id not in response.text and "Tag^Tester" not in response.text
    again = read(client, name, initial.series_id)
    assert again.status_code == 200
    assert again.headers["X-DicomVision-Data-Version"] == replacements[0].data_version
