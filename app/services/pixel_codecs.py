"""Shared stored-pixel decoding backed by radforge_core.pixel_codecs. Color output is RGB, never modality-scaled."""

from pydicom.pixels import get_decoder

from radforge_core.pixel_codecs import (
    PLUGINS as DECODE_PLUGINS,
    PixelDecodeError,
    decode_pixels as _radforge_decode_pixels,
)

__all__ = ["DECODE_PLUGINS", "PixelDecodeError", "decode_pixels", "get_decoder"]


def decode_pixels(dataset):
    syntax = str(getattr(getattr(dataset, "file_meta", None), "TransferSyntaxUID", ""))
    plugin = DECODE_PLUGINS.get(syntax, "")
    if plugin and plugin not in get_decoder(syntax).available_plugins:
        raise ValueError(f"Required DICOM decoder '{plugin}' is unavailable for transfer syntax {syntax}")
    try:
        # raw=False owns YBR-to-RGB conversion. Callers must not convert it again.
        return _radforge_decode_pixels(dataset, raw=False)
    except PixelDecodeError as exc:
        if exc.code == "codec.missing":
            missing_plugin = exc.params.get("plugin") or plugin
            raise ValueError(
                f"Required DICOM decoder '{missing_plugin}' is unavailable for transfer syntax {syntax}"
            ) from exc
        raise
