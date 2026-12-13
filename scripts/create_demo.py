"""Generate a DICOM CT phantom for the web demo without reading source images."""
from pathlib import Path
import sys

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid


def create_demo(target: Path) -> None:
    target.mkdir(parents=True, exist_ok=False)
    study, series, frame = generate_uid(), generate_uid(), generate_uid()
    y, x = np.ogrid[-164:165, -256:256]
    for index in range(27):
        path = target / f"phantom-{index + 1:02}.dcm"
        meta = FileMetaDataset()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        meta.MediaStorageSOPClassUID = CTImageStorage
        meta.MediaStorageSOPInstanceUID = generate_uid()
        image = FileDataset(str(path), {}, file_meta=meta, preamble=b"\0" * 128)
        image.SOPClassUID, image.SOPInstanceUID = CTImageStorage, meta.MediaStorageSOPInstanceUID
        image.StudyInstanceUID, image.SeriesInstanceUID, image.FrameOfReferenceUID = study, series, frame
        image.PatientName, image.PatientID = "Phantom^Synthetic", "SYNTHETIC"
        image.StudyDescription, image.SeriesDescription = "Synthetic CT", "Geometric phantom"
        image.Modality, image.SeriesNumber, image.InstanceNumber = "CT", 1, index + 1
        image.ImageType = ["DERIVED", "SECONDARY", "AXIAL"]
        image.ImagePositionPatient = [0, 0, index * 2.5]
        image.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        image.PixelSpacing, image.SliceThickness = [0.9765625, 0.9765625], 2.5
        image.SamplesPerPixel, image.PhotometricInterpretation = 1, "MONOCHROME2"
        image.BitsStored, image.BitsAllocated, image.HighBit, image.PixelRepresentation = 16, 16, 15, 1
        image.RescaleSlope, image.RescaleIntercept, image.RescaleType = 1, 0, "HU"
        image.WindowCenter, image.WindowWidth = 0, 2000
        # A changing elliptical boundary and asymmetric inserts make each slice
        # distinct in all three planes. The largest section is slice 15.
        z = index - 14
        field = (x / 213) ** 2 + (y / 151) ** 2 + (z / 19) ** 2
        hu = np.where(field < 1, 40 + (x + 2 * y + index) % 31, -1000)
        hu[(x + 64) ** 2 + (y - z * 3) ** 2 < 43 ** 2] = -620
        hu[(x - 52) ** 2 + (y + z * 2) ** 2 < 35 ** 2] = 680
        image.Rows, image.Columns = hu.shape
        image.PixelData = hu.astype("<i2").tobytes()
        image.save_as(path, enforce_file_format=True)


if __name__ == "__main__":
    create_demo(Path(sys.argv[1]))
