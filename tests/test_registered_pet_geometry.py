import io
from pathlib import Path

import numpy as np
import pytest
from pydicom import dcmread, dcmwrite
from pydicom.dataset import Dataset
from pydicom.uid import CTImageStorage, PositronEmissionTomographyImageStorage, generate_uid

from app.models.viewer import InstanceRecord, ViewGroupRecord
from app.services.fusion_registration_grid import RegistrationGrid, SourceGrid
from app.services.mpr.planes import PlanePose
from app.services.slice_service import stack_geometry
from app.services.viewer_service import FusionPetDisplayVolume, ViewerService


def _source_grid(plane, sop_class):
    """Two parallel source slices with the output plane passing through the first."""
    frame = generate_uid()
    instances, references = [], []
    for i in range(2):
        ref = Dataset()
        ref.ReferencedSOPClassUID = sop_class
        ref.ReferencedSOPInstanceUID = generate_uid()
        references.append(ref)
        instances.append(InstanceRecord(
            path=Path(f"source-{i}.dcm"), sop_instance_uid=ref.ReferencedSOPInstanceUID,
            sop_class_uid=sop_class, instance_number=i + 1, rows=3, columns=4,
            slice_thickness=1.5, frame_of_reference_uid=frame,
        ))
    offsets = plane.normal_world @ plane.center_world + np.array([0., 2.5])
    return SourceGrid(frame, plane.normal_world, offsets, tuple(instances), tuple(references))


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
    grid = RegistrationGrid(ct=_source_grid(plane, CTImageStorage),
                            pet=_source_grid(plane, PositronEmissionTomographyImageStorage),
                            depth=2, step=2.5)
    reference = Dataset()
    reference.SOPClassUID = PositronEmissionTomographyImageStorage
    reference.FrameOfReferenceUID = grid.pet.frame_uid
    reference.SOPInstanceUID = grid.pet.instances[0].sop_instance_uid
    reference.Modality = "PT"
    pixels = np.arange(12, dtype=np.float32).reshape(3, 4) * .25 + 10
    display = FusionPetDisplayVolume(
        volume=np.stack([pixels, pixels + 1]), unit="source", unit_label="Source (BQML)", source_units="BQML",
    )
    dataset = ViewerService()._build_fusion_registration_dicom_dataset(
        grid=grid, padding=False,
        reference_dataset=reference, plane=plane, pixels=pixels,
        group=ViewGroupRecord(group_id="export", group_type="fusion", series_id="ct"),
        pet_display=display, series_description="Geometry roundtrip",
        series_instance_uid="1.2.826.0.1.3680043.10.5432.1", instance_number=1,
        rescale_slope=.25, rescale_intercept=10.,
    )
    output = io.BytesIO()
    dcmwrite(output, dataset, enforce_file_format=True)
    reopened = dcmread(io.BytesIO(output.getvalue()))
    assert reopened.FrameOfReferenceUID == grid.ct.frame_uid != reference.FrameOfReferenceUID
    assert float(reopened.SliceThickness) == 1.5 and float(reopened.SpacingBetweenSlices) == 2.5
    assert reopened.SOPInstanceUID != reference.SOPInstanceUID
    assert "PixelPaddingValue" not in reopened
    assert [r.ReferencedSOPInstanceUID for r in reopened.SourceImageSequence] == [
        grid.ct.instances[0].sop_instance_uid, grid.pet.instances[0].sop_instance_uid,
    ]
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
