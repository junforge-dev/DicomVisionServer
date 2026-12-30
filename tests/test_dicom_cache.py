import math

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.multival import MultiValue
from pydicom.uid import ExplicitVRLittleEndian, JPEG2000Lossless, JPEGLSLossless, RLELossless

from app.services.dicom_cache import DicomCache


def test_registered_slice_without_sop_uid_still_checks_source_bytes(tmp_path):
    from pydicom import dcmread
    from app.schemas.dicom import LoadFolderRequest
    from app.services.series_registry import SeriesRegistry
    from tests.support.dicom_phantoms import write_ct_series

    path, = write_ct_series(tmp_path, np.ones((1, 3, 4))).paths
    image = dcmread(path)
    del image.SOPInstanceUID
    image.save_as(path, enforce_file_format=True)
    registry = SeriesRegistry()
    sid = registry.load_folder(LoadFolderRequest(folderPath=str(path))).series_id
    instance, = registry.get(sid).instances
    assert not instance.sop_instance_uid
    cache = DicomCache()
    assert cache.get_registered(instance).source_instance_content_key is None
    image.PatientID = "REPLACEMENT"
    image.save_as(path, enforce_file_format=True)
    with pytest.raises(HTTPException) as exc:
        cache.get_registered(instance)
    assert exc.value.status_code == 409


def test_get_first_number_accepts_scalar_and_multivalue_inputs() -> None:
    assert DicomCache._get_first_number("40.5") == 40.5
    assert DicomCache._get_first_number(MultiValue(float, ["80", "120"])) == 80.0


def test_get_first_number_ignores_empty_invalid_and_non_finite_values() -> None:
    assert DicomCache._get_first_number(None) is None
    assert DicomCache._get_first_number(MultiValue(float, [])) is None
    assert DicomCache._get_first_number("not-a-number") is None
    assert DicomCache._get_first_number(math.nan) is None


def _build_rgb_dataset(pixels: np.ndarray) -> Dataset:
    dataset = Dataset()
    dataset.file_meta = FileMetaDataset()
    dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset.Rows = pixels.shape[-3]
    dataset.Columns = pixels.shape[-2]
    dataset.SamplesPerPixel = 3
    dataset.PhotometricInterpretation = "RGB"
    dataset.PlanarConfiguration = 0
    dataset.BitsAllocated = 8
    dataset.BitsStored = 8
    dataset.HighBit = 7
    dataset.PixelRepresentation = 0
    if pixels.ndim == 4:
        dataset.NumberOfFrames = pixels.shape[0]
    dataset.PixelData = pixels.tobytes()
    return dataset


def _build_grayscale_dataset(pixels: np.ndarray, *, slope: float = 1.0, intercept: float = 0.0) -> Dataset:
    dataset = Dataset()
    dataset.file_meta = FileMetaDataset()
    dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset.Rows = pixels.shape[0]
    dataset.Columns = pixels.shape[1]
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 1
    dataset.RescaleSlope = slope
    dataset.RescaleIntercept = intercept
    dataset.PixelData = pixels.astype(np.int16).tobytes()
    return dataset


def _build_multiframe_grayscale_dataset(
    pixels: np.ndarray,
    *,
    slope: float = 1.0,
    intercept: float = 0.0,
) -> Dataset:
    dataset = Dataset()
    dataset.file_meta = FileMetaDataset()
    dataset.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    dataset.Rows = pixels.shape[-2]
    dataset.Columns = pixels.shape[-1]
    dataset.NumberOfFrames = pixels.shape[0]
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.BitsAllocated = 16
    dataset.BitsStored = 16
    dataset.HighBit = 15
    dataset.PixelRepresentation = 1
    dataset.RescaleSlope = slope
    dataset.RescaleIntercept = intercept
    dataset.PixelData = pixels.astype(np.int16).tobytes()
    return dataset


def test_extract_source_pixels_applies_ct_rescale_for_quantitative_hover_values() -> None:
    pixels = np.asarray([[0, 100], [250, 500]], dtype=np.int16)

    source_pixels = DicomCache()._extract_source_pixels(
        _build_grayscale_dataset(pixels, slope=2.0, intercept=-1024.0)
    )

    np.testing.assert_array_equal(
        source_pixels,
        np.asarray([[-1024.0, -824.0], [-524.0, -24.0]], dtype=np.float32),
    )


def test_extract_source_pixels_decodes_rle_lossless_before_applying_ct_rescale() -> None:
    pixels = np.asarray([[-100, 0, 100], [250, 500, 750]], dtype=np.int16)
    dataset = _build_grayscale_dataset(pixels, slope=1.5, intercept=-1000.0)
    dataset.compress(RLELossless)

    source_pixels = DicomCache()._extract_source_pixels(dataset)

    assert dataset.file_meta.TransferSyntaxUID == RLELossless
    np.testing.assert_array_equal(source_pixels, pixels.astype(np.float32) * 1.5 - 1000.0)


@pytest.mark.parametrize("syntax", [JPEGLSLossless, JPEG2000Lossless])
@pytest.mark.parametrize("encoded,declared", [(12, 12), (16, 16), (16, 12)])
def test_compressed_ct_cache_checks_samples_before_rescaling(tmp_path, syntax, encoded, declared):
    from pydicom import dcmread
    from tests.support.dicom_phantoms import write_ct_series

    values = np.arange(4096, dtype=np.uint16).reshape(64, 64)
    if encoded == 16:
        values[-1, -1] = 36863
    path, = write_ct_series(tmp_path, np.zeros((1, 64, 64))).paths
    image = dcmread(path)
    image.PixelRepresentation = 0
    image.PixelData = values.tobytes()
    image.BitsStored, image.HighBit = encoded, encoded - 1
    image.compress(syntax, generate_instance_uid=False)
    image.BitsStored, image.HighBit = declared, declared - 1
    # The out-of-range word would look like an ordinary CT value after rescaling.
    image.RescaleSlope, image.RescaleIntercept = 1 / 32, -1024
    image.save_as(path, enforce_file_format=True)

    cache = DicomCache()
    if encoded != declared:
        with pytest.raises(HTTPException) as error:
            cache.get(image.SOPInstanceUID, path)
        assert error.value.status_code == 400
        assert "codec.sampleRange" in error.value.detail
        assert cache.stats()["entries"] == cache.stats()["current_bytes"] == 0
    else:
        first = cache.get(image.SOPInstanceUID, path)
        np.testing.assert_array_equal(first.numeric_pixels(), values / 32 - 1024)
        assert cache.get(image.SOPInstanceUID, path) is first


def test_extract_source_pixels_rejects_multiframe_grayscale() -> None:
    first_frame = np.asarray([[0, 100], [200, 300]], dtype=np.int16)
    second_frame = np.asarray([[1000, 1100], [1200, 1300]], dtype=np.int16)
    dataset = _build_multiframe_grayscale_dataset(
        np.stack([first_frame, second_frame]),
        slope=2.0,
        intercept=-1024.0,
    )

    with pytest.raises(HTTPException) as error:
        DicomCache()._extract_source_pixels(dataset)

    assert error.value.status_code == 422
    assert "multi-frame DICOM" in str(error.value.detail)


def test_extract_source_pixels_preserves_quantitative_values_for_monochrome1() -> None:
    pixels = np.asarray([[0, 100], [200, 300]], dtype=np.int16)
    dataset = _build_grayscale_dataset(pixels, slope=2.0, intercept=-1000.0)
    dataset.PhotometricInterpretation = "MONOCHROME1"

    source_pixels = DicomCache()._extract_source_pixels(dataset)

    rescaled = pixels.astype(np.float32) * 2.0 - 1000.0
    np.testing.assert_array_equal(source_pixels, rescaled)
    assert source_pixels[0, 0] < source_pixels[-1, -1]


def test_extract_source_pixels_rejects_multiframe_pet_instead_of_using_first_frame() -> None:
    dataset = _build_multiframe_grayscale_dataset(
        np.stack(
            [
                np.asarray([[0, 100], [200, 300]], dtype=np.int16),
                np.asarray([[1000, 1100], [1200, 1300]], dtype=np.int16),
            ]
        )
    )
    dataset.Modality = "PT"

    with pytest.raises(HTTPException) as error:
        DicomCache()._extract_source_pixels(dataset)

    assert error.value.status_code == 422
    assert "multi-frame DICOM" in str(error.value.detail)


def test_extract_source_pixels_preserves_rgb_secondary_capture_pixels() -> None:
    pixels = np.array(
        [
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [180, 90, 45]],
        ],
        dtype=np.uint8,
    )

    source_pixels = DicomCache()._extract_source_pixels(_build_rgb_dataset(pixels))

    assert source_pixels.dtype == np.uint8
    assert source_pixels.shape == (2, 2, 3)
    np.testing.assert_array_equal(source_pixels, pixels)


def test_rgb_twelve_bit_display_uses_full_range_and_nearest_eight_bit_values() -> None:
    pixels = np.array([[[0, 2048, 4095], [9, 16, 255]]], dtype="<u2")
    dataset = _build_rgb_dataset(pixels)
    dataset.BitsAllocated, dataset.BitsStored, dataset.HighBit = 16, 12, 11
    expected = np.array([[[0, 128, 255], [1, 1, 16]]], dtype=np.uint8)
    np.testing.assert_array_equal(DicomCache()._extract_source_pixels(dataset), expected)


def test_extract_source_pixels_rejects_multiframe_rgb() -> None:
    first_frame = np.full((2, 2, 3), [20, 40, 80], dtype=np.uint8)
    second_frame = np.full((2, 2, 3), [200, 180, 120], dtype=np.uint8)
    pixels = np.stack([first_frame, second_frame], axis=0)

    with pytest.raises(HTTPException) as error:
        DicomCache()._extract_source_pixels(_build_rgb_dataset(pixels))

    assert error.value.status_code == 422
    assert "multi-frame DICOM" in str(error.value.detail)


def test_grayscale_modality_lut_and_uncalibrated_ct():
    from app.services.mr_display import ct_hu_supported, scalar_unit
    from pydicom.uid import CTImageStorage

    dataset = _build_grayscale_dataset(np.array([[0, 1, 2]]))
    dataset.Modality = "CR"
    lut = Dataset()
    lut.LUTDescriptor = [3, 0, 16]
    lut.LUTData = [100, 400, 900]
    lut.ModalityLUTType = "OD"
    dataset.ModalityLUTSequence = [lut]
    np.testing.assert_array_equal(DicomCache()._extract_source_pixels(dataset), [[100, 400, 900]])
    assert scalar_unit(dataset) == "OD"

    del dataset.ModalityLUTSequence
    dataset.Modality = "CT"
    dataset.SOPClassUID = CTImageStorage
    dataset.RescaleType = "HU"
    del dataset.RescaleSlope
    dataset.RescaleIntercept = -1024
    np.testing.assert_array_equal(DicomCache()._extract_source_pixels(dataset), [[0, 1, 2]])
    assert scalar_unit(dataset) == "a.u."
    assert ct_hu_supported(dataset) is False


def test_pet_fractional_calibration_rounds_after_the_transform():
    dataset = _build_grayscale_dataset(np.array([[11, 256]]), slope=.1, intercept=.2)
    dataset.Modality = "PT"
    expected = np.array([[1.3, 25.8]], dtype=np.float32)
    np.testing.assert_array_equal(DicomCache()._extract_source_pixels(dataset), expected)
