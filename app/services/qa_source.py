"""Identity of calibrated samples and source geometry, independent of display or path."""
import hashlib
import json

import numpy as np
from pydicom.dataset import Dataset

from app.core.patient_identity import dataset_patient_key


def qa_source_fingerprint(dataset: Dataset | None, pixels: np.ndarray,
                          spacing_xy: tuple[float, float], *, domain: str) -> str | None:
    return qa_source_proofs(dataset, pixels, spacing_xy, domain=domain)[0]


def qa_source_proofs(dataset: Dataset | None, pixels: np.ndarray, spacing_xy: tuple[float, float],
                     *, domain: str) -> tuple[str | None, str | None]:
    """Current identity and, only for explicit import of old QA files, the legacy digest."""
    if dataset is None or int(getattr(dataset, "NumberOfFrames", 1) or 1) != 1:
        return None, None
    identifiers = [str(getattr(dataset, tag, "") or "") for tag in
                   ("StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID", "FrameOfReferenceUID")]
    if not all(identifiers[:3]):
        return None, None
    geometry = []
    for tag, length in (("ImageOrientationPatient", 6), ("ImagePositionPatient", 3)):
        values = getattr(dataset, tag, None)
        if values is None:
            geometry.append(None)
            continue
        try:
            numbers = tuple(float(v) for v in values)
        except (TypeError, ValueError):
            return None, None
        if len(numbers) != length or not np.isfinite(numbers).all():
            return None, None
        geometry.append(numbers)
    header = [domain, identifiers, pixels.shape, spacing_xy, geometry]
    patient_key = dataset_patient_key(dataset)
    if patient_key is None:
        return None, None
    digest = hashlib.sha256(json.dumps(header, separators=(",", ":")).encode("ascii"))
    # Include the calibrated samples and their validity, not transfer syntax, path or window.
    for offset in range(0, pixels.shape[0], 64):
        block = np.array(pixels[offset:offset+64], dtype="<f8", order="C", copy=True)
        block[~np.isfinite(block)] = np.nan
        block[block == 0] = 0.
        digest.update(memoryview(block).cast("B"))
    # Hash the samples once. A document without issuer qualifiers cannot
    # establish an association with a qualified patient identifier.
    legacy = None if patient_key.scope else digest.hexdigest()
    digest.update(json.dumps(["qa-owner-v2", patient_key], separators=(",", ":")).encode("ascii"))
    return digest.hexdigest(), legacy
