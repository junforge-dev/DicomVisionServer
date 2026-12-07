"""Bounded KJI volume transfer for Hybrid-Volume local oblique reslicing."""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import numpy as np
from fastapi import HTTPException

from app.schemas.slice import VolumeHeader, VolumeRequest
from app.services.mr_display import scalar_unit, without_padding as _without_padding
from app.services.series_registry import series_registry

if TYPE_CHECKING:
    from app.services.viewer_service import ViewerService


@dataclass(frozen=True)
class NumericVolume:
    header: VolumeHeader
    payload: bytes

    def http_bytes(self) -> bytes:
        metadata = self.header.model_dump_json(by_alias=True).encode("utf-8")
        return struct.pack("<I", len(metadata)) + metadata + self.payload


def choose_lod_stride(
    shape_kji: tuple[int, int, int],
    itemsize: int,
    max_bytes: int,
) -> tuple[int, int, int]:
    """Compute integer KJI strides so the transferred payload fits inside max_bytes."""
    if itemsize <= 0 or max_bytes < itemsize or any(dim <= 0 for dim in shape_kji):
        raise HTTPException(status_code=413, detail="Volume budget cannot fit any voxel payload")
    strides = [1, 1, 1]
    while True:
        downsampled = [math.ceil(dim / step) for dim, step in zip(shape_kji, strides)]
        if downsampled[0] * downsampled[1] * downsampled[2] * itemsize <= max_bytes:
            return (strides[0], strides[1], strides[2])
        candidates = [idx for idx in range(3) if downsampled[idx] > 1]
        if not candidates:
            raise HTTPException(status_code=413, detail="Volume budget cannot fit single-voxel payload")
        widest_axis = max(candidates, key=lambda idx: downsampled[idx])
        strides[widest_axis] += 1


def _matrix_payload(matrix: np.ndarray):
    return tuple(tuple(float(value) for value in row) for row in matrix)


def _encode_payload(
    volume_kji: np.ndarray,
    preferred_dtype: Literal["float32", "int16"],
) -> tuple[Literal["float32", "int16"], np.ndarray]:
    if preferred_dtype == "int16" and np.all(np.isfinite(volume_kji)):
        min_val = float(np.min(volume_kji))
        max_val = float(np.max(volume_kji))
        if min_val >= -32768.0 and max_val <= 32767.0:
            rounded = np.rint(volume_kji)
            if np.allclose(volume_kji, rounded, atol=1e-6, rtol=0.0):
                return "int16", np.ascontiguousarray(rounded.astype("<i2"))
    return "float32", np.ascontiguousarray(np.asarray(volume_kji, dtype="<f4"))


def request_volume(
    service: ViewerService,
    payload: VolumeRequest,
    workspace_id: str,
) -> NumericVolume:
    series = series_registry.get(payload.series_id, workspace_id=workspace_id)
    if not series.instances:
        raise HTTPException(status_code=404, detail="Series has no instances")
    raw_volume = np.asarray(service._get_series_volume(series), dtype=np.float32)
    entries = [service._get_indexed_instance_and_cache(series, idx)[1] for idx in range(len(series.instances))]
    if any(hasattr(item.dataset, "PixelPaddingValue") for item in entries):
        raw_volume = np.asarray(
            service._build_standardized_volume(
                [
                    (
                        _without_padding(item.source_pixels, item.dataset),
                        service._get_dataset_orientation(item.dataset),
                        service._get_dataset_position(item.dataset),
                    )
                    for item in entries
                ]
            ),
            dtype=np.float32,
        )
    full_shape = (int(raw_volume.shape[0]), int(raw_volume.shape[1]), int(raw_volume.shape[2]))
    geometry = service._get_series_volume_geometry(series, full_shape)
    dtype_name, _ = _encode_payload(raw_volume[:1, :1, :1], payload.preferred_dtype)
    itemsize = 2 if dtype_name == "int16" else 4
    sz, sy, sx = choose_lod_stride(full_shape, itemsize, payload.max_bytes)
    sampled = raw_volume[::sz, ::sy, ::sx]
    out_dtype, encoded_array = _encode_payload(sampled, payload.preferred_dtype)
    if encoded_array.nbytes > payload.max_bytes:
        sz, sy, sx = choose_lod_stride(full_shape, 4, payload.max_bytes)
        sampled = raw_volume[::sz, ::sy, ::sx]
        out_dtype, encoded_array = ("float32", np.ascontiguousarray(np.asarray(sampled, dtype="<f4")))

    kji_to_patient = np.array(geometry.ijk_to_world, dtype=np.float64, copy=True)
    kji_to_patient[:3, 0] *= float(sz)
    kji_to_patient[:3, 1] *= float(sy)
    kji_to_patient[:3, 2] *= float(sx)
    patient_to_kji = np.linalg.inv(kji_to_patient)

    ref_dataset = entries[0].dataset
    photometric = str(getattr(ref_dataset, "PhotometricInterpretation", "") or "").upper()
    instance_seed = "|".join(
        str(getattr(inst, "instance_key", None) or getattr(inst, "sop_instance_uid", ""))
        for inst in series.instances
    )
    data_version = hashlib.sha256(
        f"{series.series_id}|{series.series_instance_uid}|{full_shape}|{sz},{sy},{sx}|{instance_seed}".encode("utf-8")
    ).hexdigest()[:24]

    raw_bytes = encoded_array.tobytes(order="C")
    header = VolumeHeader(
        seriesId=series.series_id,
        dataVersion=data_version,
        dtype=out_dtype,
        shapeKji=(int(encoded_array.shape[0]), int(encoded_array.shape[1]), int(encoded_array.shape[2])),
        fullShapeKji=full_shape,
        lodStrideKji=(sz, sy, sx),
        kjiToPatient=_matrix_payload(kji_to_patient),
        patientToKji=_matrix_payload(patient_to_kji),
        frameOfReferenceUid=str(getattr(ref_dataset, "FrameOfReferenceUID", "") or "") or None,
        unit=scalar_unit(ref_dataset),
        rescaleSlope=1.0,
        rescaleIntercept=0.0,
        monochrome1=photometric == "MONOCHROME1",
        byteLength=len(raw_bytes),
        quantitativeFullResRequired=any(stride > 1 for stride in (sz, sy, sx)),
    )
    return NumericVolume(header=header, payload=raw_bytes)
