"""Native CT source contracts, independent of viewer/display geometry."""

from dataclasses import dataclass, field
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np

from app.core.upload_lease import UploadLease


class _ImmutableArray(np.ndarray):
    """Protect grid metadata as well as the immutable backing bytes."""

    def __setattr__(self, name: str, value: object) -> None:
        raise ValueError("Source array metadata is immutable")

    def resize(self, *args: object, **kwargs: object) -> None:
        raise ValueError("Source array shape is immutable")


class SegmentationValidationError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class SourceKey:
    workspace_id: str
    series_id: str
    phase_id: str | None
    data_revision: str


@dataclass(frozen=True)
class SourceFrame:
    sop_class_uid: str
    sop_instance_uid: str
    frame_number: int | None
    position_lps: tuple[float, float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "position_lps", tuple(self.position_lps))


@dataclass(frozen=True)
class SourceSnapshot:
    key: SourceKey
    fingerprint: str
    hu_zyx: np.ndarray = field(repr=False, compare=False)
    ijk_to_lps: np.ndarray = field(repr=False, compare=False)
    frame_of_reference_uid: str
    frames: tuple[SourceFrame, ...]
    source_leases: tuple[UploadLease, ...] = field(repr=False, compare=False)
    padding_hu_ranges: tuple[tuple[float, float] | None, ...] = ()
    # Exact stored-domain padding for planes where float32 HU cannot identify it.
    stored_padding_planes: Mapping[int, bytes] = field(default_factory=dict, repr=False, compare=False)
    # Portable masks also bind to the registered owner. Existing workspace
    # references and in-memory masks still use the original source fingerprint.
    archive_fingerprint: str | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        # A readonly owning ndarray can be made writable again. A bytes buffer cannot.
        for name, dtype in (("hu_zyx", np.float32), ("ijk_to_lps", np.float64)):
            array = np.asarray(getattr(self, name), dtype=dtype)
            frozen = np.frombuffer(array.tobytes(order="C"), dtype=dtype).reshape(array.shape).view(_ImmutableArray)
            object.__setattr__(self, name, frozen)
        object.__setattr__(self, "frames", tuple(self.frames))
        object.__setattr__(self, "source_leases", tuple(self.source_leases))
        ranges = tuple(None if item is None else tuple(item) for item in self.padding_hu_ranges)
        if ranges and (len(ranges) != self.hu_zyx.shape[0] or any(
            item is not None and (len(item) != 2 or not np.isfinite(item).all() or item[0] > item[1])
            for item in ranges
        )):
            raise SegmentationValidationError("invalid-padding", "Padding ranges must match the immutable source frames.")
        object.__setattr__(self, "padding_hu_ranges", ranges)
        planes = dict(self.stored_padding_planes)
        if planes:
            depth, height, width = self.hu_zyx.shape
            packed_bytes = height * ((width + 7) // 8)
            if any(type(k) is not int or not 0 <= k < depth or
                   not isinstance(data, bytes) or len(data) != packed_bytes for k, data in planes.items()):
                raise SegmentationValidationError("invalid-padding", "Stored padding must match the immutable source grid.")
        object.__setattr__(self, "stored_padding_planes", MappingProxyType(planes))

    @property
    def pixel_bytes(self) -> int:
        return self.hu_zyx.nbytes + sum(map(len, self.stored_padding_planes.values()))


MAX_MASK_BYTES = 512 * 1024 * 1024


def _mask_text(value: str) -> None:
    if not isinstance(value, str) or not value.strip() or len(value) > 4096:
        raise SegmentationValidationError("invalid-mask-metadata", "Mask text must be nonempty and at most 4096 characters.")


@dataclass(frozen=True)
class MaskProvenance:
    engine: str
    model: str
    versions: Mapping[str, str]
    device: str
    created_at: str
    manually_edited: bool

    def __post_init__(self) -> None:
        for value in (self.engine, self.model, self.device, self.created_at):
            _mask_text(value)
        if type(self.manually_edited) is not bool or not isinstance(self.versions, Mapping) or len(self.versions) > 64:
            raise SegmentationValidationError("invalid-mask-metadata", "Invalid mask provenance.")
        versions = dict(self.versions)
        for key, value in versions.items():
            _mask_text(key)
            _mask_text(value)
        object.__setattr__(self, "versions", MappingProxyType(versions))


@dataclass(frozen=True)
class MaskRecord:
    id: str
    organ_code: str
    label: str
    color: str
    visible: bool
    revision: int
    source_key: SourceKey
    source_fingerprint: str
    offset_zyx: tuple[int, int, int]
    voxels_zyx: np.ndarray = field(repr=False, compare=False)
    provenance: MaskProvenance
    manual_empty: bool = False

    def __post_init__(self) -> None:
        for value in (self.id, self.organ_code, self.label, self.color, self.source_fingerprint):
            _mask_text(value)
        if len(self.color) != 7 or self.color[0] != "#" or any(c not in "0123456789abcdefABCDEF" for c in self.color[1:]):
            raise SegmentationValidationError("invalid-mask-metadata", "Mask color must be #RRGGBB.")
        if (type(self.visible) is not bool or type(self.revision) is not int or self.revision < 1
                or not isinstance(self.source_key, SourceKey) or not isinstance(self.provenance, MaskProvenance)):
            raise SegmentationValidationError("invalid-mask-metadata", "Invalid mask revision, source or provenance.")
        try:
            offset = tuple(self.offset_zyx)
        except TypeError as exc:
            raise SegmentationValidationError("invalid-mask-offset", "Mask offset must contain three nonnegative integers.") from exc
        if len(offset) != 3 or any(type(v) is not int or v < 0 for v in offset):
            raise SegmentationValidationError("invalid-mask-offset", "Mask offset must contain three nonnegative integers.")
        array = np.asarray(self.voxels_zyx)
        if array.ndim != 3 or array.dtype != np.bool_ or any(n == 0 for n in array.shape):
            raise SegmentationValidationError("invalid-mask-voxels", "Mask must be a nonempty three-dimensional boolean array.")
        if array.nbytes > MAX_MASK_BYTES:
            raise SegmentationValidationError("mask-byte-limit", "Mask input exceeds 512 MiB before allocation.")
        # Axis projections avoid allocating coordinates for every foreground voxel.
        occupied = [np.flatnonzero(array.any(axis=axes)) for axes in ((1, 2), (0, 2), (0, 1))]
        if type(self.manual_empty) is not bool:
            raise SegmentationValidationError("invalid-mask-metadata", "Invalid manual-empty flag.")
        if not occupied[0].size:
            if not self.manual_empty or not self.provenance.manually_edited:
                raise SegmentationValidationError("empty-mask", "Empty structures must be reported separately, not published.")
            starts, offset, crop = (0, 0, 0), (0, 0, 0), np.zeros((1, 1, 1), dtype=bool)
        else:
            starts = tuple(int(indices[0]) for indices in occupied)
            slices = tuple(slice(start, int(indices[-1]) + 1) for start, indices in zip(starts, occupied))
            crop = array[slices]
            object.__setattr__(self, "manual_empty", False)
        frozen = np.frombuffer(crop.tobytes(order="C"), dtype=np.bool_).reshape(crop.shape).view(_ImmutableArray)
        object.__setattr__(self, "voxels_zyx", frozen)
        object.__setattr__(self, "offset_zyx", tuple(base + start for base, start in zip(offset, starts)))


@dataclass(frozen=True)
class MaskChange:
    mask_id: str
    before: MaskRecord | None
    after: MaskRecord | None


@dataclass(frozen=True)
class MaskMetadataReceipt:
    id: str
    organ_code: str
    label: str
    color: str
    visible: bool
    revision: int
    provenance: MaskProvenance


@dataclass(frozen=True)
class MaskTransaction:
    id: str
    source_key: SourceKey
    changes: tuple[MaskChange, ...]
    collection_revision: int = 0
    masks: tuple[MaskMetadataReceipt, ...] = ()
    mask_epoch: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "changes", tuple(self.changes))
        object.__setattr__(self, "masks", tuple(self.masks))


@dataclass(frozen=True)
class MaskCollection:
    revision: int
    masks: tuple[MaskRecord, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "masks", tuple(self.masks))
