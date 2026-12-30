import io
from itertools import product

import numpy as np
import pytest
from PIL import Image

from app.schemas.dicom import LoadFolderRequest
from app.schemas.view import ViewCreateRequest
from app.services.series_registry import series_registry
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import CT_PATIENT_ID, write_ct_series, write_pet_bqml_series
from tests.test_dicom_calculation_truth import clear_viewer_state


HU = {"L": 720, "R": -720, "P": 480, "A": -480, "S": 240, "I": -240}


@pytest.fixture
def landmark_series(tmp_path, clear_viewer_state):
    k, j, i = np.indices((33, 33, 33)) - 16
    # DICOM IOP: increasing columns point posterior, rows right, slices superior.
    # Encode the six patient-space faces before any screen geometry exists.
    lps = np.stack([-j, i, k])
    axis = np.argmax(abs(lps), axis=0)
    volume = np.zeros(i.shape, dtype=np.int16)
    for d, (pos, neg) in enumerate([("L", "R"), ("P", "A"), ("S", "I")]):
        volume[(axis == d) & (lps[d] >= 8)] = HU[pos]
        volume[(axis == d) & (lps[d] <= -8)] = HU[neg]
    write_ct_series(tmp_path / "ct", volume, spacing_zyx_mm=(1, 1, 1),
                    orientation=(0, 1, 0, -1, 0, 0), origin_patient_mm=(32, 0, 0))
    write_pet_bqml_series(tmp_path / "pet", np.ones_like(volume), spacing_zyx_mm=(1, 1, 1), patient_id=CT_PATIENT_ID)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    return {series.modality: series.series_id for series in loaded.series_list}


@pytest.mark.parametrize("kind,faces", [
    ("Stack", "LPRA"),
    ("AX", "ALPR"), ("COR", "SLIR"), ("SAG", "SPIA"), ("FusionCTAxial", "ALPR"),
])
def test_patient_faces_match_decoded_pixels_at_each_screen_edge(landmark_series, kind, faces):
    req = ViewCreateRequest(seriesId=landmark_series["CT"], viewType=kind,
                            secondarySeriesId=landmark_series["PT"] if kind == "FusionCTAxial" else None)
    view = view_registry.get(view_registry.create(req).view_id)
    view.width = view.height = 96
    viewer_service.snapshot_view_by_id_for_render(view.view_id)
    view.zoom, view.current_index = 2, 16
    for rotation, flip_x, flip_y in product((0, 90, 180, 270), (False, True), (False, True)):
        view.rotation_degrees, view.hor_flip, view.ver_flip = rotation, flip_x, flip_y
        still = viewer_service.render_view_by_id(view.view_id, image_format="png")
        gray = np.asarray(Image.open(io.BytesIO(still.image_bytes)).convert("L"))
        labels = still.meta.orientation
        observed = []
        for x, y in [(48, 24), (72, 48), (48, 72), (24, 48)]:
            shade = np.median(gray[y-2:y+3, x-2:x+3])
            # The CT's fixed W=2000/L=0 maps each physical landmark to a distinct shade.
            nearest = min(HU, key=lambda name: abs((HU[name] + 1000) * 255 / 2000 - shade))
            assert abs((HU[nearest] + 1000) * 255 / 2000 - shade) < 3
            observed.append(nearest)
        expected = list(faces)  # neutral top/right/bottom/left from the phantom's LPS geometry
        if flip_x:
            expected[1], expected[3] = expected[3], expected[1]
        if flip_y:
            expected[0], expected[2] = expected[2], expected[0]
        steps = rotation // 90
        assert observed == expected[-steps:] + expected[:-steps]
        assert [labels.top, labels.right, labels.bottom, labels.left] == observed, (rotation, flip_x, flip_y)
