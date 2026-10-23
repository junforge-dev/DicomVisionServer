"""Bounded attached scalar NRRD exchange, independent of inference runtimes.

Arrays are [k,j,i]; affine columns are I/J/K in LPS millimetres. NRRD axis
zero is fastest, so its sizes/directions are I/J/K, never K/J/I. Only regular
orthogonal 3D grids are supported. Omitted space units mean mm in this exchange
profile; explicit units must be mm. No geometry is inferred from spacing alone.

``fields`` stores standard identifiers in lowercase and custom keys with a
``:=`` suffix (e.g. ``ITK_InputFilterName:=``), with escaped values unchanged.
Writers default to raw/little-endian/LPS. Supplied structural fields must agree
with the array and affine; they cannot replace geometry. File paths are trusted
caller-owned job paths, not public input. Detached payloads are never opened.
"""

from dataclasses import dataclass
from itertools import product
import math
import os
from pathlib import Path
import re
import tempfile
from typing import BinaryIO
import zlib

import numpy as np

from app.models.segmentation import SegmentationValidationError, SourceSnapshot


_MAX_VOXELS = 256_000_000
_MAX_BYTES = 4 * 1024**3
_MAX_HEADER = 1024**2
_CHUNK = 64 * 1024
_TYPE_NAMES = {
    "i1": ("int8", "int8_t", "signed char", "char"),
    "u1": ("uint8", "uint8_t", "unsigned char", "uchar"),
    "i2": ("int16", "int16_t", "short", "short int", "signed short", "signed short int"),
    "u2": ("uint16", "uint16_t", "ushort", "unsigned short", "unsigned short int"),
    "i4": ("int32", "int32_t", "int", "signed int"),
    "u4": ("uint32", "uint32_t", "uint", "unsigned int"),
    "i8": ("int64", "int64_t", "longlong", "long long", "long long int", "signed long long", "signed long long int"),
    "u8": ("uint64", "uint64_t", "ulonglong", "unsigned long long", "unsigned long long int"),
    "f4": ("float",), "f8": ("double",),
}
_DTYPES = {name: np.dtype(dtype) for dtype, names in _TYPE_NAMES.items() for name in names}
_FIELDS = {
    "type", "dimension", "space", "space dimension", "sizes", "space directions",
    "space origin", "space units", "kinds", "endian", "encoding", "content", "sample units",
}


def _error(message: str) -> SegmentationValidationError:
    return SegmentationValidationError("invalid-nrrd", message)


@dataclass(frozen=True)
class ExchangeLimits:
    max_voxels: int
    max_uncompressed_bytes: int
    max_header_bytes: int

    def __post_init__(self) -> None:
        for value in (self.max_voxels, self.max_uncompressed_bytes, self.max_header_bytes):
            if type(value) is not int or value <= 0:
                raise _error("Exchange limits must be positive integers.")


@dataclass(frozen=True)
class NrrdVolume:
    data: np.ndarray
    ijk_to_lps: np.ndarray
    fields: dict[str, str]


def _byte_count(shape: tuple[int, ...], dtype: np.dtype, limits: ExchangeLimits) -> int:
    if len(shape) != 3 or any(n <= 0 for n in shape):
        raise _error("Scalar NRRD requires three positive sizes.")
    count = math.prod(shape)
    size = count * dtype.itemsize
    if count > min(limits.max_voxels, _MAX_VOXELS):
        raise _error("NRRD voxel limit exceeded before allocation.")
    if size > min(limits.max_uncompressed_bytes, _MAX_BYTES):
        raise _error("NRRD uncompressed byte limit exceeded before allocation.")
    return size


def _corners(shape: tuple[int, ...], affine: np.ndarray) -> np.ndarray:
    indices = np.array([(*ijk, 1) for ijk in product(*((0, n - 1) for n in shape[::-1]))], dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        corners = (indices @ affine.T)[:, :3]
    if not np.all(np.isfinite(corners)):
        raise _error("NRRD grid corners must be finite.")
    return corners


def _affine(value: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    affine = np.asarray(value, dtype=np.float64)
    if affine.shape != (4, 4) or not np.all(np.isfinite(affine)) or not np.array_equal(affine[3], [0, 0, 0, 1]):
        raise _error("NRRD requires a finite homogeneous 4x4 affine.")
    axes = affine[:3, :3]
    lengths = np.hypot.reduce(axes, axis=0)
    if np.any(lengths == 0) or not np.all(np.isfinite(lengths)):
        raise _error("NRRD grid axes must be finite and nonzero.")
    unit = axes / lengths
    if not np.allclose(unit.T @ unit, np.eye(3), rtol=0, atol=1e-6):
        raise _error("NRRD grid must be orthogonal; shear is unsupported.")
    _corners(shape, affine)
    return affine


def _space_sign(space: str) -> np.ndarray:
    space = space.lower()
    if space in ("lps", "left-posterior-superior"):
        return np.array([1, 1, 1])
    if space in ("ras", "right-anterior-superior"):
        return np.array([-1, -1, 1])
    raise _error("NRRD space must explicitly be LPS or RAS.")


def _vectors(text: str, count: int) -> np.ndarray:
    parts = re.findall(r"\([^()]*\)", text)
    if len(parts) != count or re.sub(r"\([^()]*\)", "", text).strip():
        raise _error("NRRD requires explicit three-component spatial vectors.")
    try:
        values = np.array([[float(v) for v in part[1:-1].split(",")] for part in parts], dtype=np.float64)
    except ValueError as exc:
        raise _error("Invalid NRRD spatial vector.") from exc
    if values.shape != (count, 3) or not np.all(np.isfinite(values)):
        raise _error("NRRD spatial vectors must have three finite components.")
    return values


def _parse_header(header: bytes) -> dict[str, str]:
    try:
        text = header.decode("ascii").replace("\r\n", "\n")
    except UnicodeError as exc:
        raise _error("NRRD header must be ASCII.") from exc
    if re.search(r"[\x00-\x08\x0b-\x1f\x7f]", text):
        raise _error("NRRD header contains an unsupported control character.")
    lines = text.split("\n")
    if not lines or lines[0] not in ("NRRD0004", "NRRD0005"):
        raise _error("Only spatial NRRD versions 4 and 5 are supported.")
    fields: dict[str, str] = {}
    for line in lines[1:]:
        if not line or line.startswith("#"):
            continue
        if ":=" in line and line.index(":=") == line.index(":"):
            key, value = line.split(":=", 1)
            key += ":="
            if key == ":=":
                raise _error("Empty NRRD custom key.")
        else:
            key, separator, value = line.partition(":")
            key = key.lower()
            value = value.strip()
            if not separator or key not in _FIELDS:
                raise _error("Unsupported NRRD field (detached data, skips and nonspatial axes are prohibited).")
        if key in fields:
            raise _error("Duplicate NRRD field.")
        fields[key] = value
    return fields


def _layout(fields: dict[str, str], limits: ExchangeLimits) -> tuple[tuple[int, ...], np.dtype, np.ndarray, int]:
    required = {"type", "dimension", "sizes", "encoding", "space", "space directions", "space origin"}
    if not required <= fields.keys():
        raise _error("Missing required NRRD scalar or geometry field.")
    if fields["dimension"] != "3" or fields.get("space dimension", "3") != "3":
        raise _error("Only scalar three-dimensional NRRD is supported.")
    sizes = fields["sizes"].split()
    if len(sizes) != 3 or any(not re.fullmatch(r"[0-9]{1,10}", size) for size in sizes):
        raise _error("NRRD sizes must be three bounded positive integers.")
    shape = tuple(int(size) for size in sizes[::-1])
    dtype = _DTYPES.get(fields["type"].lower())
    if dtype is None:
        raise _error("Unsupported NRRD scalar type.")
    endian = fields.get("endian", "")
    if (dtype.itemsize > 1 and endian not in ("little", "big")) or (endian and endian not in ("little", "big")):
        raise _error("NRRD multi-byte scalars require explicit little or big endian.")
    dtype = dtype.newbyteorder(">" if endian == "big" else "<")
    size = _byte_count(shape, dtype, limits)
    if fields["encoding"].lower() not in ("raw", "gzip", "gz"):
        raise _error("Only attached raw/gzip NRRD is supported.")
    if "kinds" in fields:
        kinds = fields["kinds"].lower().split()
        if len(kinds) != 3 or any(kind not in ("domain", "space") for kind in kinds):
            raise _error("NRRD list/vector/nonspatial axes are unsupported.")
    if "space units" in fields and fields["space units"].split() != ['"mm"'] * 3:
        raise _error("NRRD exchange space units must be mm.")
    affine = np.eye(4, dtype=np.float64)
    sign = _space_sign(fields["space"])
    affine[:3, :3] = sign[:, None] * _vectors(fields["space directions"], 3).T
    affine[:3, 3] = sign * _vectors(fields["space origin"], 1)[0]
    return shape, dtype, _affine(affine, shape), size


def _read_header(stream: BinaryIO, limits: ExchangeLimits) -> bytes:
    cap = min(limits.max_header_bytes, _MAX_HEADER)
    header = bytearray()
    while True:
        line = stream.readline(cap - len(header) + 1)
        if not line or len(header) + len(line) > cap:
            raise _error("NRRD header is truncated or exceeds its byte limit.")
        header.extend(line)
        if line in (b"\n", b"\r\n"):
            return bytes(header)


def _encoded_cap(size: int, header_size: int) -> int:
    # Bound gzip headers/padding as well as output. This intentionally excludes
    # pathologically inefficient but otherwise legal gzip streams.
    return min(_MAX_BYTES - header_size, size + max(_CHUNK, size // 1000))


def _read_payload(stream: BinaryIO, size: int, encoding: str, cap: int) -> bytearray:
    output = bytearray()
    decoder = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding != "raw" else None
    consumed = 0
    while True:
        chunk = stream.read(min(_CHUNK, cap - consumed + 1))
        consumed += len(chunk)
        if consumed > cap:
            raise _error("NRRD compressed payload exceeds its byte limit.")
        if not chunk:
            break
        if decoder is None:
            if len(output) + len(chunk) > size:
                raise _error("NRRD payload exceeds declared size.")
            output.extend(chunk)
        else:
            if decoder.eof:
                raise _error("Trailing data or concatenated gzip members are unsupported.")
            while chunk:
                try:
                    decoded = decoder.decompress(chunk, min(_CHUNK, size - len(output) + 1))
                except zlib.error as exc:
                    raise _error("Invalid gzip payload or checksum.") from exc
                if len(output) + len(decoded) > size:
                    raise _error("NRRD decompressed payload exceeds declared size.")
                output.extend(decoded)
                if decoder.unused_data:
                    raise _error("Trailing data or concatenated gzip members are unsupported.")
                chunk = decoder.unconsumed_tail
    if len(output) != size or (decoder is not None and not decoder.eof):
        raise _error("Truncated NRRD payload.")
    return output


def read_nrrd(path: Path, *, limits: ExchangeLimits) -> NrrdVolume:
    """Validate the entire bounded payload before exposing a voxel ndarray."""
    with path.open("rb") as stream:
        header = _read_header(stream, limits)
        fields = _parse_header(header)
        shape, dtype, affine, size = _layout(fields, limits)
        if len(header) + size > _MAX_BYTES:
            raise _error("NRRD exceeds the per-file temporary byte ceiling.")
        payload = _read_payload(stream, size, fields["encoding"].lower(), _encoded_cap(size, len(header)))
    # This reshape only decodes NRRD's specified fastest-axis storage, not a
    # shape/geometry repair. No voxel array exists until full validation above.
    data = np.frombuffer(payload, dtype=dtype).reshape(shape)
    if not dtype.isnative:
        data.byteswap(inplace=True)
        data = data.view(dtype.newbyteorder("="))
    return NrrdVolume(data, affine, fields)


def _vector_text(vector: np.ndarray) -> str:
    return "(" + ",".join(format(float(value), ".17g") for value in vector) + ")"


def _write_header(volume: NrrdVolume, limits: ExchangeLimits) -> tuple[bytes, np.dtype, int, str]:
    data = volume.data
    if not isinstance(data, np.ndarray) or data.dtype.kind + str(data.dtype.itemsize) not in _TYPE_NAMES:
        raise _error("NRRD data must be a supported scalar NumPy array.")
    size = _byte_count(data.shape, data.dtype, limits)
    affine = _affine(volume.ijk_to_lps, data.shape)
    cap = min(limits.max_header_bytes, _MAX_HEADER)
    supplied: dict[str, str] = {}
    budget = 0
    for key, value in volume.fields.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise _error("NRRD fields must contain strings.")
        budget += len(key) + len(value) + 3
        if budget > cap or any(c in key + value for c in ("\r", "\n", "\0")):
            raise _error("NRRD field exceeds header bounds or contains a control character.")
        key = key if key.endswith(":=") else key.lower()
        if key.startswith("#") or key in supplied or (not key.endswith(":=") and key not in _FIELDS):
            raise _error("Duplicate or unsupported NRRD field.")
        supplied[key] = value
    space = supplied.get("space", "left-posterior-superior")
    sign = _space_sign(space)
    fields = {
        "type": _TYPE_NAMES[data.dtype.kind + str(data.dtype.itemsize)][0],
        "dimension": "3", "space": space, "sizes": " ".join(str(n) for n in data.shape[::-1]),
        "space directions": " ".join(_vector_text(sign * affine[:3, i]) for i in range(3)),
        "kinds": "domain domain domain", "endian": "little", "encoding": "raw",
        "space units": '"mm" "mm" "mm"', "space origin": _vector_text(sign * affine[:3, 3]),
    }
    fields.update(supplied)
    try:
        header = ("NRRD0005\n" + "".join(
            f"{key}{value}\n" if key.endswith(":=") else f"{key}: {value}\n"
            for key, value in fields.items()
        ) + "\n").encode("ascii")
    except UnicodeError as exc:
        raise _error("NRRD header must be ASCII.") from exc
    if len(header) > cap or len(header) + size > _MAX_BYTES:
        raise _error("NRRD header or per-file byte limit exceeded.")
    parsed = _parse_header(header)
    shape, dtype, encoded_affine, _ = _layout(parsed, limits)
    if (shape != data.shape or dtype.newbyteorder("=") != data.dtype.newbyteorder("=")
            or not np.array_equal(encoded_affine, affine)):
        raise _error("Supplied NRRD fields conflict with array or grid geometry.")
    return header, dtype, size, parsed["encoding"].lower()


def write_nrrd(path: Path, volume: NrrdVolume, *, limits: ExchangeLimits) -> None:
    """Stream bounded chunks to a sibling temp file; replace only on success."""
    header, dtype, size, encoding = _write_header(volume, limits)
    cap = _encoded_cap(size, len(header))
    encoder = zlib.compressobj(wbits=16 + zlib.MAX_WBITS) if encoding != "raw" else None
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".nrrd-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(header)
            written = 0
            iterator = np.nditer(volume.data, flags=["external_loop", "buffered"],
                                 op_flags=["readonly"], op_dtypes=[dtype], order="C",
                                 buffersize=_CHUNK // dtype.itemsize)
            for chunk in iterator:
                payload = chunk.tobytes()
                if encoder is not None:
                    payload = encoder.compress(payload)
                written += len(payload)
                if written > cap:
                    raise _error("NRRD encoded payload exceeds its byte limit.")
                stream.write(payload)
            if encoder is not None:
                payload = encoder.flush()
                if written + len(payload) > cap:
                    raise _error("NRRD encoded payload exceeds its byte limit.")
                stream.write(payload)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def assert_matching_grid(source: SourceSnapshot, result: NrrdVolume) -> None:
    """Require the same shape and <=0.001 mm Euclidean error at every corner."""
    if result.data.shape != source.hu_zyx.shape or len(result.data.shape) != 3:
        raise _error("Result grid shape does not match the source.")
    shape = result.data.shape
    first = _corners(shape, _affine(source.ijk_to_lps, shape))
    second = _corners(shape, _affine(result.ijk_to_lps, shape))
    with np.errstate(over="ignore", invalid="ignore"):
        errors = np.hypot.reduce(first - second, axis=1)
    if np.any(errors > 0.001) or not np.all(np.isfinite(errors)):
        raise _error("Result grid corners differ from source by more than 0.001 mm.")
