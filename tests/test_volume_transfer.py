from __future__ import annotations

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pydicom.dataset import Dataset

from app.models.viewer import InstanceRecord, SeriesRecord
from app.schemas.slice import VolumeRequest
from app.services.mpr.geometry import VolumeGeometry
from app.services.series_registry import series_registry
from app.services.viewer_service import ViewerService
from app.services.volume_transfer_service import choose_lod_stride, request_volume


def _decode_wire_volume(blob: bytes) -> tuple[dict, np.ndarray]:
    header_len = struct.unpack("<I", blob[:4])[0]
    header = json.loads(blob[4 : 4 + header_len].decode("utf-8"))
    dtype = np.dtype("<f4") if header["dtype"] == "float32" else np.dtype("<i2")
    array = np.frombuffer(blob[4 + header_len :], dtype=dtype).reshape(tuple(header["shapeKji"]))
    return header, array


def test_volume_transfer_full_res_and_lod_budget(monkeypatch) -> None:
    volume_kji = np.arange(8 * 10 * 12, dtype=np.float32).reshape((8, 10, 12))
    kji_to_patient = np.array(
        [
            [0.0, 0.0, 0.4, 10.0],
            [0.0, 0.9, 0.0, 20.0],
            [2.5, 0.0, 0.0, 30.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    geometry = VolumeGeometry(
        shape_ijk=(8, 10, 12),
        ijk_to_world=kji_to_patient,
        world_to_ijk=np.linalg.inv(kji_to_patient),
        spacing_hint_mm=(2.5, 0.9, 0.4),
    )
    dataset = Dataset()
    dataset.Modality = "CT"
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.FrameOfReferenceUID = "2.25.777"
    series = SeriesRecord(
        series_id="s-vol",
        folder_path="/tmp/s-vol",
        series_instance_uid="2.25.555",
        study_instance_uid="2.25.554",
        patient_id="P1",
        patient_name="Vol^Test",
        study_date="20260101",
        study_description="CT",
        accession_number="ACC",
        modality="CT",
        series_description="CT",
        instances=[
            InstanceRecord(
                path=Path("/tmp/v0.dcm"),
                sop_instance_uid="2.25.1",
                instance_number=1,
                rows=10,
                columns=12,
                instance_key="vk-0",
            )
        ],
    )
    service = ViewerService()
    monkeypatch.setattr(series_registry, "get", lambda series_id, workspace_id=None: series)
    monkeypatch.setattr(service, "_get_series_volume", lambda s: volume_kji)
    monkeypatch.setattr(service, "_get_series_volume_geometry", lambda s, shape: geometry)
    monkeypatch.setattr(service, "_get_indexed_instance_and_cache", lambda s, idx: (s.instances[0], SimpleNamespace(dataset=dataset, source_pixels=volume_kji[0])))

    # Full-resolution roundtrip
    full = request_volume(service, VolumeRequest(seriesId="s-vol", maxBytes=1024 * 1024), workspace_id="default")
    header, decoded = _decode_wire_volume(full.http_bytes())
    assert header["protocol"] == "volume-v1"
    assert header["shapeKji"] == [8, 10, 12]
    assert header["lodStrideKji"] == [1, 1, 1]
    assert header["quantitativeFullResRequired"] is False
    np.testing.assert_array_equal(decoded, volume_kji)
    np.testing.assert_allclose(np.asarray(header["kjiToPatient"]) @ np.asarray(header["patientToKji"]), np.eye(4), atol=1e-9)

    # Tight budget forces LOD striding & scales affine columns proportionally
    assert choose_lod_stride((8, 10, 12), 4, 4096) == (1, 1, 1)
    assert choose_lod_stride((64, 64, 64), 4, 32768) != (1, 1, 1)

    large_vol = np.zeros((16, 32, 32), dtype=np.float32)
    large_geom = VolumeGeometry(
        shape_ijk=(16, 32, 32),
        ijk_to_world=kji_to_patient,
        world_to_ijk=np.linalg.inv(kji_to_patient),
        spacing_hint_mm=(2.5, 0.9, 0.4),
    )
    monkeypatch.setattr(service, "_get_series_volume", lambda s: large_vol)
    monkeypatch.setattr(service, "_get_series_volume_geometry", lambda s, shape: large_geom)
    lod = request_volume(service, VolumeRequest(seriesId="s-vol", maxBytes=8192), workspace_id="default")
    lod_header, lod_array = _decode_wire_volume(lod.http_bytes())
    assert lod_header["byteLength"] <= 8192
    assert lod_header["quantitativeFullResRequired"] is True
    sz, sy, sx = lod_header["lodStrideKji"]
    assert any(s > 1 for s in (sz, sy, sx))
    # Voxel (1, 2, 3) in LOD space maps to exact same LPS point as (1*sz, 2*sy, 3*sx) in full volume
    lod_lps = (np.asarray(lod_header["kjiToPatient"]) @ np.array([1.0, 2.0, 3.0, 1.0]))[:3]
    full_lps = (kji_to_patient @ np.array([float(sz), float(2 * sy), float(3 * sx), 1.0]))[:3]
    np.testing.assert_allclose(lod_lps, full_lps, atol=1e-9)
    assert lod_array.shape == tuple(lod_header["shapeKji"])

    # Do not expand a whole 16-bit CT to float32 just to send one strided preview.
    integral = np.arange(large_vol.size, dtype=np.int16).reshape(large_vol.shape)
    monkeypatch.setattr(service, "_get_series_volume", lambda s: integral)
    asarray = np.asarray

    def check_conversion(data, *args, **kwargs):
        result = asarray(data, *args, **kwargs)
        if data is integral:
            assert result.dtype == integral.dtype
        return result

    with monkeypatch.context() as patch:
        patch.setattr(np, "asarray", check_conversion)
        for preferred in ("int16", "float32"):
            request = VolumeRequest(seriesId="s-vol", maxBytes=8192, preferredDtype=preferred)
            result = request_volume(service, request, workspace_id="default")
            info, grid = _decode_wire_volume(result.http_bytes())
            assert info["dtype"] == preferred
            assert info["lodStrideKji"] == lod_header["lodStrideKji"]
            np.testing.assert_array_equal(grid, integral[::sz, ::sy, ::sx])
