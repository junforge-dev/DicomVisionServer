"""Shared stored-pixel decoding backed by isotome_core.pixel_codecs. Color output is RGB, never modality-scaled."""

from pydicom.pixels import get_decoder
from pydicom.uid import (
    EnhancedCTImageStorage, EnhancedMRColorImageStorage, EnhancedMRImageStorage,
    EnhancedPETImageStorage, LegacyConvertedEnhancedCTImageStorage,
    LegacyConvertedEnhancedMRImageStorage, LegacyConvertedEnhancedPETImageStorage,
)

from isotome_core.pixel_codecs import (
    PLUGINS as DECODE_PLUGINS,
    PixelDecodeError,
    decode_pixels as _isotome_decode_pixels,
)

ENHANCED_SCALAR_CLASSES = frozenset({
    EnhancedCTImageStorage, EnhancedMRColorImageStorage, EnhancedMRImageStorage,
    EnhancedPETImageStorage, LegacyConvertedEnhancedCTImageStorage,
    LegacyConvertedEnhancedMRImageStorage, LegacyConvertedEnhancedPETImageStorage,
})

__all__ = ["DECODE_PLUGINS", "PixelDecodeError", "decode_pixels", "get_decoder", "ENHANCED_SCALAR_CLASSES"]


def decode_pixels(dataset):
    syntax = str(getattr(getattr(dataset, "file_meta", None), "TransferSyntaxUID", ""))
    plugin = DECODE_PLUGINS.get(syntax, "")
    if plugin and plugin not in get_decoder(syntax).available_plugins:
        raise ValueError(f"Required DICOM decoder '{plugin}' is unavailable for transfer syntax {syntax}")
    try:
        # raw=False owns YBR-to-RGB conversion. Callers must not convert it again.
        return _isotome_decode_pixels(dataset, raw=False)
    except PixelDecodeError as exc:
        if exc.code == "codec.missing":
            missing_plugin = exc.params.get("plugin") or plugin
            raise ValueError(
                f"Required DICOM decoder '{missing_plugin}' is unavailable for transfer syntax {syntax}"
            ) from exc
        raise
