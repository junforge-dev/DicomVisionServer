from pathlib import Path

import numpy as np
import pydicom
import pytest

from app.api.routes.dicom import BUNDLED_SAMPLE_DICOM_PATH
from app.services.representative_slice_selector import score_representative_pixels
from scripts.create_demo import create_demo


def test_demo_uses_only_generated_images(tmp_path):
    assert "sample-data" not in Path(BUNDLED_SAMPLE_DICOM_PATH).parts
    target = tmp_path / "demo"
    create_demo(target)
    images = [pydicom.dcmread(p) for p in sorted(target.glob("*.dcm"))]
    assert len(images) == 27
    assert {image.PatientID for image in images} == {"SYNTHETIC"}
    assert len({image.StudyInstanceUID for image in images}) == 1
    assert len({image.SeriesInstanceUID for image in images}) == 1
    assert len({image.SOPInstanceUID for image in images}) == 27
    assert [image.InstanceNumber for image in images] == list(range(1, 28))
    assert all(image.pixel_array.shape == (329, 512) for image in images)
    assert all(tuple(image.PixelSpacing) == (0.9765625, 0.9765625) for image in images)
    assert np.argmax([score_representative_pixels(image.pixel_array) for image in images]) == 14
    with pytest.raises(FileExistsError):
        create_demo(target)
