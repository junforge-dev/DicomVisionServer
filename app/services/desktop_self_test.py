"""Offline checks executed by the frozen desktop backend before publication."""

from io import BytesIO

import highdicom as hd
import numpy as np
from isotome_core.codec_check import verify_htj2k
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.pixels import get_decoder
from pydicom.sr.coding import Code
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, JPEGLSLossless, generate_uid

from app.services.pixel_codecs import DECODE_PLUGINS, decode_pixels


def _seg_roundtrip(source: Dataset) -> int:
    source.SOPClassUID = source.file_meta.MediaStorageSOPClassUID = CTImageStorage
    source.SOPInstanceUID = source.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    source.StudyInstanceUID, source.SeriesInstanceUID, source.FrameOfReferenceUID = (generate_uid() for _ in range(3))
    source.Modality, source.PatientID = "CT", "SELFTEST"
    source.PatientName = source.PatientBirthDate = source.PatientSex = ""
    source.StudyID = source.StudyDate = source.StudyTime = source.AccessionNumber = ""
    source.ImageOrientationPatient, source.ImagePositionPatient = [1, 0, 0, 0, 1, 0], [0, 0, 0]
    source.PixelSpacing, source.SliceThickness = [1, 1], 1
    mask = np.zeros((source.Rows, source.Columns), dtype=bool)
    mask[2:6, 3:7] = True
    tissue = Code("T-D0050", "SRT", "Tissue")
    seg = hd.seg.Segmentation(
        source_images=[source], pixel_array=mask, segmentation_type="BINARY",
        segment_descriptions=[hd.seg.SegmentDescription(1, "Region", tissue, tissue, "MANUAL")],
        series_instance_uid=generate_uid(), sop_instance_uid=generate_uid(), series_number=2, instance_number=1,
        manufacturer="DicomVision", manufacturer_model_name="Self-test", software_versions="1", device_serial_number="1",
    )
    stream = BytesIO()
    seg.save_as(stream, enforce_file_format=True)
    stream.seek(0)
    decoded = hd.seg.segread(stream).get_pixels_by_source_instance([source.SOPInstanceUID])
    np.testing.assert_array_equal(decoded[0, :, :, 0], mask)
    return int(mask.sum())


def run_self_test() -> dict:
    import isotome_ai
    import isotome_core
    import isotome_pacs

    isotome_modules = [
        module.__name__
        for module in (isotome_core, isotome_ai, isotome_pacs)
    ]

    for syntax, plugin in DECODE_PLUGINS.items():
        if plugin not in get_decoder(syntax).available_plugins:
            raise RuntimeError(f"Bundled decoder missing: {syntax} ({plugin})")

    values = np.arange(1024, dtype=np.uint16).reshape(32, 32)
    dataset = Dataset()
    dataset.file_meta = FileMetaDataset()
    dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset.Rows, dataset.Columns = values.shape
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 0
    dataset.PixelData = values.tobytes()
    np.testing.assert_array_equal(decode_pixels(dataset), values)
    dataset.compress(JPEGLSLossless)
    np.testing.assert_array_equal(decode_pixels(dataset), values)
    return {
        "ok": True,
        "decoders": DECODE_PLUGINS,
        "jpegLsRoundtripSamples": int(values.size),
        "htj2kMaxAbsErrors": verify_htj2k(decode_pixels),
        "segRoundtripVoxels": _seg_roundtrip(dataset),
        "isotomeModules": isotome_modules,
    }
