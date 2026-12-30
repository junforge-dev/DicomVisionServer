from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from math import isfinite
import os
from pathlib import Path
from threading import RLock

import numpy as np
import pydicom
from fastapi import HTTPException
from pydicom.dataset import Dataset
from pydicom.multival import MultiValue
from isotome_core.color_image import color_pixels, is_color
from isotome_core.ct import ct_uses_stored_values
from isotome_core.dicom_loader import source_voi_lut
from isotome_core.pixel_calibration import apply_modality_transform, invalid_scalar_rescale
from isotome_core.model.dicom_types import VoiLut
from app.services.pixel_codecs import ENHANCED_SCALAR_CLASSES, decode_pixels

from app.core.source_file import FileStamp
from app.core.logging import get_logger
from app.models.viewer import InstanceRecord
from app.services.mr_display import automatic_mr_window, is_mr, mr_image_error, stored_padding_mask, without_padding


logger = get_logger(__name__)

DEFAULT_MAX_CACHE_ENTRIES = 128
DEFAULT_MAX_CACHE_BYTES = 512 * 1024 * 1024


@dataclass
class CachedDicom:
    dataset: Dataset
    source_pixels: np.ndarray
    window_width: float | None
    window_center: float | None
    pixel_min: float
    pixel_max: float
    byte_size: int
    ramp_source_proofs: tuple[str | None, str | None] | None = None
    source_instance_content_key: str | None = None
    padding_mask: np.ndarray | None = None
    pet_stored_range: tuple[float, float] | None = None
    voi_lut: VoiLut | None = None
    source_fingerprint: str | None = None

    def numeric_pixels(self) -> np.ndarray:
        return without_padding(self.source_pixels, self.dataset, stored_mask=self.padding_mask)


class DicomCache:
    def __init__(self, max_entries: int = DEFAULT_MAX_CACHE_ENTRIES, max_bytes: int = DEFAULT_MAX_CACHE_BYTES) -> None:
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self._cache: OrderedDict[str, CachedDicom] = OrderedDict()
        self._fingerprints_by_path: dict[Path, tuple[FileStamp, str]] = {}
        self._paths_by_key: dict[str, set[Path]] = {}
        self._removals = 0
        self._current_bytes = 0
        self._lock = RLock()

    def _lookup(self, key: str, path: Path, fingerprint: str) -> CachedDicom | None:
        # Called under the cache lock, both before decoding and before publication.
        # A reader finishing after cleanup must not repopulate a removed source.
        current = self._fingerprints_by_path.get(path)
        if current is None or current[1] != fingerprint:
            raise HTTPException(409, "DICOM source changed during reading; reload the series.")
        cached = self._cache.get(key)
        if cached is not None:
            self._paths_by_key[key].add(path)
            self._cache.move_to_end(key)
        return cached

    def get(self, instance_uid: str | None, path: Path) -> CachedDicom:
        resolved = path.resolve()
        fingerprint = self._get_file_fingerprint(resolved)
        cache_key = f"{instance_uid or resolved.as_posix()}::{fingerprint}"
        with self._lock:
            cached = self._lookup(cache_key, resolved, fingerprint)
            if cached is not None:
                logger.debug("dicom cache hit entries=%d bytes=%d", len(self._cache), cached.byte_size)
                return cached
            entries = len(self._cache)

        # Cache keys may contain an SOP UID, file digest, or an absolute path.
        logger.info("dicom cache miss entries=%d", entries)
        try:
            dataset = pydicom.dcmread(str(path), force=True)
            if self._build_cache_key(instance_uid, path) != cache_key:
                raise HTTPException(409, "DICOM source changed during reading; reload the series.")
            stored = self._decode_source_pixels(dataset)
            source_pixels = self._convert_source_pixels(dataset, stored)
        except Exception as exc:
            logger.warning("dicom cache read failed error_type=%s", type(exc.__cause__ or exc).__name__)
            raise
        padding_mask = stored_padding_mask(stored, dataset) if source_pixels.ndim == 2 else None
        pet_stored_range = None
        if (str(dataset.get("Modality", "")).upper() in {"PT", "PET"}
                and dataset.get("RealWorldValueMappingSequence") and stored.ndim == 2):
            valid = stored if padding_mask is None else stored[~padding_mask]
            if valid.size:
                pet_stored_range = (float(valid.min()), float(valid.max()))
        window_width = self._get_first_number(getattr(dataset, "WindowWidth", None))
        window_center = self._get_first_number(getattr(dataset, "WindowCenter", None))
        if ct_uses_stored_values(dataset) or invalid_scalar_rescale(dataset):
            # A window for physical values does not apply to unscaled samples.
            window_width = window_center = None
        if is_mr(dataset) and (window_width is None or window_width <= 0 or window_center is None):
            window_width, window_center = automatic_mr_window(without_padding(source_pixels, dataset, stored_mask=padding_mask))
        valid_pixels = source_pixels if padding_mask is None else source_pixels[~padding_mask]
        # Only explicit padding can be excluded. A NaN/inf in the actual
        # image cannot be silently treated as a gap in a numeric volume.
        pixel_min, pixel_max = (float(valid_pixels.min()), float(valid_pixels.max())) if valid_pixels.size else (0., 1.)
        if not isfinite(pixel_min) or not isfinite(pixel_max):
            raise HTTPException(422, "Invalid pixel calibration produced non-finite values.")
        voi_lut = source_voi_lut(dataset)
        cached = CachedDicom(
            dataset=dataset,
            source_instance_content_key=cache_key if instance_uid else None,
            # No SOP UID means the internal key contains a local path. Check
            # the bytes without exposing that path in slice metadata.
            source_fingerprint=fingerprint,
            source_pixels=source_pixels,
            window_width=window_width,
            window_center=window_center,
            pixel_min=pixel_min,
            pixel_max=pixel_max,
            byte_size=int(source_pixels.nbytes + (padding_mask.nbytes if padding_mask is not None else 0)
                          + (len(voi_lut.values) if voi_lut else 0)),
            voi_lut=voi_lut,
            padding_mask=padding_mask,
            pet_stored_range=pet_stored_range,
        )
        with self._lock:
            existing = self._lookup(cache_key, resolved, fingerprint)
            if existing is not None:
                return existing

            self._cache[cache_key] = cached
            self._paths_by_key[cache_key] = {resolved}
            self._current_bytes += cached.byte_size
            self._evict_if_needed()
        return cached

    @staticmethod
    def _check_registered_key(instance: InstanceRecord, key: str | None) -> None:
        digest = getattr(instance, "content_digest", None)
        if digest is not None and key is not None:
            expected = f"{instance.registered_stamp.size}:{digest.hex()}"
            if key.rsplit("::", 1)[-1] != expected:
                raise HTTPException(409, "Registered DICOM source changed; reload the series.")

    def build_registered_content_key(self, instance: InstanceRecord) -> str:
        try:
            key = self.build_instance_content_key(instance.sop_instance_uid, instance.path)
        except OSError as exc:
            if getattr(instance, "registered_stamp", None) is None:
                raise
            raise HTTPException(409, "Registered DICOM source is unavailable; reload the series.") from exc
        self._check_registered_key(instance, key)
        return key

    def get_registered(self, instance: InstanceRecord, cache_uid: str | None = None) -> CachedDicom:
        try:
            cached = self.get(cache_uid or instance.sop_instance_uid, instance.path)
        except OSError as exc:
            raise HTTPException(409, "Registered DICOM source is unavailable; reload the series.") from exc
        except HTTPException:
            # An overwritten file can also fail decoding. Report a source conflict
            # in that case and preserve decoding errors for the registered bytes.
            if getattr(instance, "content_digest", None) is not None:
                self.build_registered_content_key(instance)
            raise
        self._check_registered_key(
            instance, getattr(cached, "source_fingerprint", None) or getattr(cached, "source_instance_content_key", None)
        )
        return cached

    def _evict_if_needed(self) -> None:
        while len(self._cache) > self.max_entries or (self._current_bytes > self.max_bytes and len(self._cache) > 1):
            key, evicted = self._cache.popitem(last=False)
            del self._paths_by_key[key]
            self._current_bytes = max(0, self._current_bytes - evicted.byte_size)
            logger.debug("dicom cache evict bytes=%d entries=%d", evicted.byte_size, len(self._cache))

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._cache),
                "max_entries": self.max_entries,
                "current_bytes": self._current_bytes,
                "max_bytes": self.max_bytes,
            }

    def discard_removed_upload(self, directory: Path) -> None:
        """Forget the resolved session directory after its managed deletion succeeded."""
        # Both paths are resolved. Include the separator so a sibling sharing the
        # name prefix stays live, without constructing every ancestor under the lock.
        prefix = os.path.normcase(directory) + os.sep
        with self._lock:
            self._removals += 1
            retired = {path for path in self._fingerprints_by_path if os.path.normcase(path).startswith(prefix)}
            for path in retired:
                del self._fingerprints_by_path[path]
            # The same SOP and file bytes may be in use via a different upload or local source.
            for key, paths in list(self._paths_by_key.items()):
                paths.difference_update(retired)
                if not paths:
                    del self._paths_by_key[key]
                    self._current_bytes -= self._cache.pop(key).byte_size

    def clear(self) -> None:
        with self._lock:
            self._removals += 1
            self._paths_by_key.clear()
            self._cache.clear()
            self._fingerprints_by_path.clear()
            self._current_bytes = 0
        logger.info("dicom cache cleared")

    def _extract_source_pixels(self, dataset: Dataset) -> np.ndarray:
        return self._convert_source_pixels(dataset, self._decode_source_pixels(dataset))

    @staticmethod
    def _decode_source_pixels(dataset: Dataset) -> np.ndarray:
        if (getattr(dataset, "SOPClassUID", None) in ENHANCED_SCALAR_CLASSES
                or int(getattr(dataset, "NumberOfFrames", 1) or 1) > 1):
            raise HTTPException(
                status_code=422,
                detail=(
                    "Enhanced or multi-frame DICOM is not supported yet. "
                    "Shared and per-frame functional groups must be decoded before display."
                ),
            )
        if error := mr_image_error(dataset):
            raise HTTPException(status_code=422, detail=error)
        if "PixelData" not in dataset:
            raise HTTPException(status_code=400, detail="DICOM file does not contain pixel data")
        try:
            return decode_pixels(dataset)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Failed to decode pixel data: {exc}") from exc

    def _convert_source_pixels(self, dataset: Dataset, pixels: np.ndarray) -> np.ndarray:
        if pixels.ndim == 4:
            pixels = pixels[0]

        if is_color(dataset):
            try:
                return np.ascontiguousarray(color_pixels(pixels, dataset)[..., :3])
            except (ValueError, AttributeError, TypeError, IndexError, NotImplementedError) as exc:
                raise HTTPException(422, "Invalid or unsupported DICOM color encoding.") from exc

        # Retain calibrated values separately from the stored-domain padding mask.
        if ct_uses_stored_values(dataset) or invalid_scalar_rescale(dataset):
            return np.asarray(pixels, dtype=np.float32)
        # Round once after the modality transform, including fractional CT rescale.
        with np.errstate(invalid="ignore", over="ignore"):
            return np.asarray(apply_modality_transform(pixels, dataset), dtype=np.float32)

    def registered_content_key(
        self, instance_uid: str | None, path: Path, registered_stamp: FileStamp | None,
    ) -> str | None:
        """Last observed content of this registration, if it is still memoized."""
        resolved = path.resolve()
        with self._lock:
            entry = self._fingerprints_by_path.get(resolved)
            if entry is None or entry[0] != registered_stamp:
                return None
            return f"{instance_uid or resolved.as_posix()}::{entry[1]}"

    def build_instance_content_key(self, instance_uid: str | None, path: Path) -> str:
        return self._build_cache_key(instance_uid, path)

    def _build_cache_key(self, instance_uid: str | None, path: Path) -> str:
        resolved_path = path.resolve()
        fingerprint = self._get_file_fingerprint(resolved_path)
        return f"{instance_uid or resolved_path.as_posix()}::{fingerprint}"

    def _get_file_fingerprint(self, path: Path) -> str:
        stamp = FileStamp.from_path(path)
        with self._lock:
            removals = self._removals
            cached = self._fingerprints_by_path.get(path)
            if cached is not None and cached[0] == stamp:
                return cached[1]

        with path.open("rb") as input_file:
            digest = hashlib.file_digest(input_file, "sha256").hexdigest()
            if FileStamp.from_stream(path, input_file) != stamp or FileStamp.from_path(path) != stamp:
                raise HTTPException(409, "DICOM source changed during reading; reload the series.")
        fingerprint = f"{stamp.size}:{digest}"
        while True:
            with self._lock:
                if removals == self._removals:
                    self._fingerprints_by_path[path] = (stamp, fingerprint)
                    return fingerprint
                removals = self._removals
            # Cleanup also covers paths still being hashed, with no memoized entry yet.
            # Recheck only on overlap, outside the lock, so unrelated readers can finish.
            if FileStamp.from_path(path) != stamp:
                raise HTTPException(409, "DICOM source changed during reading; reload the series.")

    @staticmethod
    def _get_first_number(value: object) -> float | None:
        if value is None:
            return None
        if isinstance(value, MultiValue):
            if not value:
                return None
            value = value[0]
        try:
            parsed_value = float(value)
        except (TypeError, ValueError):
            return None
        return parsed_value if np.isfinite(parsed_value) else None


dicom_cache = DicomCache()
