"""Check scalar display helpers outside the Stack and MPR compositors."""
import base64
from io import BytesIO

import numpy as np
import pydicom
import pytest
from PIL import Image
from pydicom.uid import generate_uid

from app.schemas.dicom import LoadFolderRequest
from app.services.four_d_service import four_d_service
from app.services.ramp_reference import reference_png
from app.services.series_registry import series_registry
from app.services.viewer_fusion import window_to_uint8
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state


@pytest.fixture(autouse=True)
def clear_state():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


@pytest.mark.parametrize("function, expected", [
    ("LINEAR", [170, 0]), ("LINEAR_EXACT", [191, 63]),
    ("SIGMOID", [186, 68]), ("LUT", [232, 24]),
])
def test_four_d_preview_uses_phase_source_voi(tmp_path, function, expected):
    study = generate_uid()
    for phase, value in ((0, 1), (50, 3)):
        pixels = np.full((3, 24, 24), value, np.int16)
        pixels[:, :, :6] = -2048
        series = write_ct_series(tmp_path / str(phase), pixels, study_uid=study, spacing_zyx_mm=(1., 1., 1.),
                                 series_description=f"4D Lung {phase}%")
        for path in series.paths:
            ds = pydicom.dcmread(path)
            ds.PhotometricInterpretation = "MONOCHROME1"
            ds.add_new(0x00280120, "SS", -2048)
            if function == "LUT":
                del ds.WindowWidth, ds.WindowCenter
                table = pydicom.Dataset()
                table.add_new(0x00283002, "SS", [4, 0, 8])
                table.add_new(0x00283006, "OW", bytes([12, 23, 201, 231]))
                ds.VOILUTSequence = [table]
            else:
                ds.WindowWidth, ds.WindowCenter, ds.VOILUTFunction = 4, 2, function
            ds.save_as(path, enforce_file_format=True)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    sid = loaded.series_list[0].series_id
    for index, gray in enumerate(expected):
        for viewport in ("mpr-ax", "mpr-cor", "mpr-sag"):
            png = four_d_service.get_four_d_preview_png(sid, series_registry.list_all(),
                                                        phase_index=index, viewport_key=viewport)
            with Image.open(BytesIO(png)) as image:
                assert image.getpixel((160, 160)) == gray
                if viewport != "mpr-sag":
                    assert image.getpixel((16, 160)) == 0


def test_qa_reference_inverts_before_quantizing():
    data = np.array([[59.96875, 60., 60.03125, np.nan, np.inf]], np.float32)
    png = base64.b64decode(reference_png(data, .125, 60., True, "bw"))
    with Image.open(BytesIO(png)) as image:
        np.testing.assert_array_equal(np.asarray(image), [[191, 127, 63, 0, 0]])


def test_fusion_window_preserves_narrow_midpoint_and_invalid_values():
    data = np.array([[32768., np.nan, np.inf, -np.inf]], np.float32)
    np.testing.assert_array_equal(window_to_uint8(data, .001, 32768.), [[127, 0, 0, 0]])


@pytest.mark.parametrize("role", ["FusionCTAxial", "FusionOverlayAxial"])
@pytest.mark.parametrize("function, expected", [("LINEAR", 170), ("LINEAR_EXACT", 191), ("SIGMOID", 186)])
def test_fusion_ct_preserves_displayed_reference_for_zero_alpha(tmp_path, role, function, expected):
    from app.schemas.view import ViewCreateRequest
    from app.services.view_registry import view_registry
    from app.services.viewer_service import viewer_service
    from tests.support.dicom_phantoms import CT_PATIENT_ID, write_pet_bqml_series

    source = np.ones((5, 16, 16), np.int16)
    ct = write_ct_series(tmp_path / "ct", source, spacing_zyx_mm=(2., 2., 2.))
    for path in ct.paths:
        ds = pydicom.dcmread(path)
        ds.PhotometricInterpretation = "MONOCHROME1"
        ds.WindowWidth, ds.WindowCenter, ds.VOILUTFunction = 4, 2, function
        ds.save_as(path, enforce_file_format=True)
    write_pet_bqml_series(tmp_path / "pet", source * 5000, patient_id=CT_PATIENT_ID)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    ids = {series.modality: series.series_id for series in loaded.series_list}
    created = view_registry.create(ViewCreateRequest(seriesId=ids["CT"], secondarySeriesId=ids["PT"], viewType=role,
                                                    viewGroupKey="fusion-ct"))
    view = view_registry.get(created.view_id)
    view.width, view.height = 160, 128
    viewer_service.render_view_by_id(view.view_id, image_format="png")
    view.view_group.window.window_width, view.view_group.window.window_center = 4., 2.
    view.view_group.fusion_alpha = 0.
    for preview in (True, False):
        frame = viewer_service.render_view_by_id(view.view_id, image_format="png", fast_preview=preview)
        with Image.open(BytesIO(frame.image_bytes)) as image:
            assert image.convert("L").getpixel((image.width // 2, image.height // 2)) == expected
