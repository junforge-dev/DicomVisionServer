"""Classify declared pixel identity risks, not the contents of the pixels."""
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from isotome_core.image_facts import pixel_identity_flag
from pydicom.filereader import read_partial

from app.core.source_file import FileStamp

PixelHeaderRisk = Literal["noDeclaredRisk", "unmarked", "declaredRisk"]


class HeaderUnavailable(Exception):
    """The source headers could not be verified within the read budget."""


class HeaderSourceChanged(Exception):
    """The registered source does not match the instance being checked."""


_GROUPS = range(0x6000, 0x6020, 2)
_OVERLAY_SCALARS = (0x0010, 0x0011, 0x0015, 0x0100, 0x0102)
_TAGS = [0x00080016, 0x00080018, 0x00280301, 0x00280302,
         *(group << 16 | elem for group in _GROUPS for elem in _OVERLAY_SCALARS)]
_PIXELS = {0x7FE00008, 0x7FE00009, 0x7FE00010}
_MAX_HEADER_BYTES = 4 * 1024 * 1024
_MAX_INSTANCES = 32768


class _HeaderReader:
    """Limit parser reads (including file meta, undefined sequences and transfer syntaxes)."""

    def __init__(self, stream):
        self.stream = stream
        self.remaining = _MAX_HEADER_BYTES

    def read(self, size=-1):
        # In particular do not allow pydicom to inflate an entire deflated dataset.
        if size < 0 or size > self.remaining:
            raise HeaderUnavailable
        data = self.stream.read(size)
        self.remaining -= len(data)
        return data

    def seek(self, offset, whence=0):
        return self.stream.seek(offset, whence)

    def tell(self):
        return self.stream.tell()


def _instance_risk(path: Path, expected_uid: str) -> PixelHeaderRisk:
    groups: set[int] = set()
    data_lengths: dict[int, int] = {}
    seen: set[int] = set()
    unsafe = False
    reached_pixels = False

    def opener(name, flags):
        return os.open(name, flags | getattr(os, "O_NONBLOCK", 0))

    with open(path, "rb", opener=opener) as stream:
        size = FileStamp.from_stat(os.fstat(stream.fileno())).size

        def inspect(tag, vr, length):
            nonlocal unsafe, reached_pixels
            if length != 0xFFFFFFFF and stream.tell() + length > size:
                raise HeaderUnavailable
            if tag in _PIXELS:
                if not length or reached_pixels:
                    raise HeaderUnavailable
                reached_pixels = True
            if tag in (0x00280301, 0x00280302):
                unsafe |= vr not in (None, "CS")
            if tag.group in _GROUPS and tag.element != 0:
                groups.add(tag.group)
                if tag.element == 0x3000:
                    # PS3.3 C.9.2: standalone OW/OB data, not a retired bit plane.
                    if length == 0xFFFFFFFF:
                        raise HeaderUnavailable
                    unsafe |= tag.group in data_lengths or vr not in (None, "OW", "OB")
                    data_lengths[tag.group] = length
            if tag in _TAGS:
                unsafe |= tag in seen
                seen.add(tag)
                if length > 64:
                    raise HeaderUnavailable
                if tag.group in _GROUPS and tag.element != 0x0015:
                    unsafe |= vr not in (None, "US") or length != 2
            return False

        # Inspect the whole top-level dataset, including declarations after
        # Pixel Data. Skip native samples and defer encapsulated fragments.
        ds = read_partial(_HeaderReader(stream), stop_when=inspect, specific_tags=_TAGS, defer_size=64)
        # A top-level item delimiter can stop pydicom before the callback.
        if not reached_pixels or stream.tell() != size:
            raise HeaderUnavailable
        if not expected_uid or ds.get("SOPInstanceUID") != expected_uid:
            raise HeaderSourceChanged
        sop = ds.get("SOPClassUID")
        burned = pixel_identity_flag(ds, "BurnedInAnnotation")
        features = str(ds.get("RecognizableVisualFeatures", "")).strip().upper()
        if (unsafe or not sop or sop.type != "SOP Class" or "Image Storage" not in sop.name
                or burned == "YES" or features not in {"", "NO"}):
            return "declaredRisk"
        for group in groups:
            def value(elem, default=None):
                return ds[group, elem].value if (group, elem) in ds else default

            rows, cols, frames = value(0x0010), value(0x0011), value(0x0015, 1)
            if (value(0x0100) != 1 or value(0x0102) != 0
                    or not all(isinstance(n, int) and n > 0 for n in (rows, cols, frames))
                    or data_lengths.get(group) != 2 * ((rows * cols * frames + 15) // 16)):
                return "declaredRisk"
        return "noDeclaredRisk" if burned == "NO" else "unmarked"


def classify_pixel_headers(instances: Iterable[tuple[Path, str]]) -> PixelHeaderRisk:
    """Check regular files only; callers own authorization and version checks.

    Whole-dataset deflate is unsupported. Exceeding the 4 MiB read budget per
    header or 32,768 distinct instances is unverifiable, not a clear result.
    """
    seen = set()
    result: PixelHeaderRisk = "noDeclaredRisk"
    for path, uid in instances:
        if (path, uid) in seen:
            continue
        if len(seen) >= _MAX_INSTANCES:
            raise HeaderUnavailable
        seen.add((path, uid))
        try:
            risk = _instance_risk(path, uid)
        except (HeaderUnavailable, HeaderSourceChanged):
            raise
        except Exception:
            # Parser errors can contain source paths or raw DICOM values.
            raise HeaderUnavailable from None
        if risk == "declaredRisk" or result == "noDeclaredRisk":
            result = risk
    if not seen:
        raise HeaderUnavailable
    return result
