import io

import numpy as np
import pytest
from pydicom import dcmread, dcmwrite
from pydicom.dataset import Dataset

from app.models.viewer import ViewGroupRecord
from app.services.mpr.planes import PlanePose
from app.services.slice_service import stack_geometry
from app.services.viewer_service import FusionPetDisplayVolume, ViewerService


@pytest.mark.parametrize(
    "row_world,normal_world,expected_corners",
    [
        ([0, 1, 0], [0, 0, 1],
         [[5.5, 18, 30], [14.5, 18, 30], [5.5, 22, 30], [14.5, 22, 30]]),
        ([0, .6, .8], [0, -.8, .6],
         [[5.5, 18.8, 28.4], [14.5, 18.8, 28.4],
          [5.5, 21.2, 31.6], [14.5, 21.2, 31.6]]),
    ],
    ids=["axial", "oblique"],
)
def test_registered_pet_export_roundtrips_pixel_patient_geometry(
    row_world, normal_world, expected_corners,
):
    plane = PlanePose(
        viewport="mpr-ax", center_world=np.array([10., 20., 30.]),
        cursor_center_world=np.array([10., 20., 30.]),
        row_world=np.array(row_world), col_world=np.array([1., 0., 0.]),
        normal_world=np.array(normal_world), pixel_spacing_row_mm=2.,
        pixel_spacing_col_mm=3., output_shape=(3, 4), is_oblique=row_world[2] != 0,
    )
    reference = Dataset()
    reference.SOPClassUID = "1.2.840.10008.5.1.4.1.1.128"
    reference.Modality = "PT"
    pixels = np.arange(12, dtype=np.float32).reshape(3, 4) * .25 + 10
    display = FusionPetDisplayVolume(
        volume=pixels[None], unit="source", unit_label="Source (BQML)", source_units="BQML",
    )
    dataset = ViewerService()._build_fusion_registration_dicom_dataset(
        reference_dataset=reference, plane=plane, pixels=pixels,
        group=ViewGroupRecord(group_id="export", group_type="fusion", series_id="ct"),
        pet_display=display, series_description="Geometry roundtrip",
        series_instance_uid="1.2.826.0.1.3680043.10.5432.1", instance_number=1,
        rescale_slope=.25, rescale_intercept=10.,
    )
    output = io.BytesIO()
    dcmwrite(output, dataset, enforce_file_format=True)
    reopened = dcmread(io.BytesIO(output.getvalue()))
    decoded = reopened.pixel_array * float(reopened.RescaleSlope) + float(reopened.RescaleIntercept)
    np.testing.assert_array_equal(decoded, pixels)
    geometry = stack_geometry(reopened, decoded.shape)
    corners = np.array([[0, 0, 0, 1], [3, 0, 0, 1], [0, 2, 0, 1], [3, 2, 0, 1]])
    actual = (np.asarray(geometry.pixel_to_patient) @ corners.T).T[:, :3]
    np.testing.assert_allclose(actual, expected_corners, rtol=0, atol=1e-6)
    patient_corners = np.column_stack([expected_corners, np.ones(4)])
    np.testing.assert_allclose(
        (np.asarray(geometry.patient_to_pixel) @ patient_corners.T).T,
        corners, rtol=0, atol=1e-6,
    )
