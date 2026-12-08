"""Offline checks executed by the frozen desktop backend before publication."""

import numpy as np
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.pixels import get_decoder
from pydicom.uid import ExplicitVRLittleEndian, JPEGLSLossless

from app.services.pixel_codecs import DECODE_PLUGINS, decode_pixels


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
        "isotomeModules": isotome_modules,
    }
