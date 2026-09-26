"""Shared stored-pixel decoding. Color output is RGB, never modality-scaled."""

from pydicom.pixels import get_decoder, pixel_array


# Installing GDCM must not silently take over formats previously decoded by
# Pillow. Pin those existing choices as well as the newly supported codecs.
DECODE_PLUGINS = {
    "1.2.840.10008.1.2.5": "pydicom",
    **{f"1.2.840.10008.1.2.4.{suffix}": "pillow" for suffix in (50, 51, 90, 91)},
    "1.2.840.10008.1.2.4.80": "pyjpegls",
    "1.2.840.10008.1.2.4.81": "pyjpegls",
    "1.2.840.10008.1.2.4.57": "gdcm",
    "1.2.840.10008.1.2.4.70": "gdcm",
}


def decode_pixels(dataset):
    syntax = str(getattr(getattr(dataset, "file_meta", None), "TransferSyntaxUID", ""))
    plugin = DECODE_PLUGINS.get(syntax, "")
    if plugin and plugin not in get_decoder(syntax).available_plugins:
        raise ValueError(f"Required DICOM decoder '{plugin}' is unavailable for transfer syntax {syntax}")
    # raw=False owns YBR-to-RGB conversion. Callers must not convert it again.
    return pixel_array(dataset, decoding_plugin=plugin, raw=False)
