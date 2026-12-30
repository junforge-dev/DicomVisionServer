from __future__ import annotations

import numpy as np


def exact_16bit_volume(source: np.ndarray, *, allow_unsigned: bool) -> np.ndarray | None:
    """Compact calibrated samples only if every value is exactly representable."""
    if source.dtype == np.int16 or (allow_unsigned and source.dtype == np.uint16):
        return np.ascontiguousarray(source)
    if not source.size or source.dtype.kind not in "iuf":
        return None

    # NaN padding and infinities fail both range checks. Do not round near a
    # window or surface threshold: even a one-ulp change can cross it.
    low, high = float(np.min(source)), float(np.max(source))
    if -32768 <= low and high <= 32767:
        dtype = np.int16
    elif allow_unsigned and 0 <= low and high <= 65535:
        dtype = np.uint16
    else:
        return None

    # Check bounded blocks before allocating an output. A strided LOD can
    # refer to a much larger volume, so keep any scratch space independent
    # of the full grid size.
    if source.dtype.kind == "f":
        for block in np.nditer(source, flags=["external_loop", "buffered"], buffersize=262_144):
            if not np.array_equal(block, np.rint(block)):
                return None
    return np.ascontiguousarray(source, dtype=dtype)


def prepare_vtk_volume(volume: np.ndarray) -> np.ndarray:
    """Use 16-bit storage where exact, otherwise keep the float32 display domain."""
    source = np.asarray(volume)
    if source.ndim != 3 or source.size == 0:
        raise ValueError("volume must be a non-empty 3D array")
    compact = exact_16bit_volume(source, allow_unsigned=True)
    return compact if compact is not None else np.ascontiguousarray(source, dtype=np.float32)
