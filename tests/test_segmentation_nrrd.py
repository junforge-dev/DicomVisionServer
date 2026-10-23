"""Synthetic scalar exchange fixtures; no patient data or inference dependencies."""

import gzip
import importlib
import io
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from app.models.segmentation import SegmentationValidationError, SourceKey, SourceSnapshot


def _api():
    return importlib.import_module("app.services.segmentation.nrrd")


def _limits(**overrides):
    return _api().ExchangeLimits(**{
        "max_voxels": 1000, "max_uncompressed_bytes": 8000,
        "max_header_bytes": 4096, **overrides,
    })


def _data():
    return np.array([[[1, 2, 4, 8], [16, 32, 64, 128], [3, 5, 7, 9]],
                     [[11, 13, 17, 19], [23, 29, 31, 37], [41, 43, 47, 53]]], dtype=np.float32)


def _affine(grid="oblique"):
    axes = {
        "anisotropic": [[0.5, 0, 0], [0, 2, 0], [0, 0, 3]],
        "reversed": [[-0.5, 0, 0], [0, 2, 0], [0, 0, -3]],
        "oblique": [[0.3, -1.6, 0], [0.4, 1.2, 0], [0, 0, 3]],
    }
    affine = np.eye(4)
    affine[:3, :3] = axes[grid]
    affine[:3, 3] = [10, -20, 30]
    return affine


def _source():
    return SourceSnapshot(SourceKey("w", "s", None, "r"), "fingerprint", _data(),
                          _affine(), "1.2.3", (), ())


def _fixture(*, updates=None, extra="", payload=None):
    fields = {
        "type": "float", "dimension": "3", "space": "left-posterior-superior",
        "sizes": "4 3 2", "space directions": "(0.3,0.4,0) (-1.6,1.2,0) (0,0,3)",
        "kinds": "domain domain domain", "endian": "little", "encoding": "raw",
        "space origin": "(10,-20,30)",
    }
    fields.update(updates or {})
    header = "NRRD0005\n" + "".join(f"{k}: {v}\n" for k, v in fields.items() if v is not None)
    return (header + extra + "\n").encode("ascii") + (_data().astype("<f4").tobytes() if payload is None else payload)


@pytest.mark.parametrize("encoding", ["raw", "gzip"])
@pytest.mark.parametrize("grid", ["anisotropic", "reversed", "oblique"])
def test_nrrd_lps_axis_order_roundtrip(tmp_path, encoding, grid):
    api = _api()
    path = tmp_path / "volume.nrrd"
    api.write_nrrd(path, api.NrrdVolume(_data(), _affine(grid), {"encoding": encoding}), limits=_limits())
    header, payload = path.read_bytes().split(b"\n\n", 1)
    assert b"sizes: 4 3 2\n" in header + b"\n"
    assert (gzip.decompress(payload) if encoding == "gzip" else payload) == _data().astype("<f4").tobytes()
    result = api.read_nrrd(path, limits=_limits())
    np.testing.assert_array_equal(result.data, _data())
    assert result.data.dtype == np.float32
    assert result.ijk_to_lps.dtype == np.float64
    for i, j, k in product((0, 3), (0, 2), (0, 1)):
        if grid == "oblique":
            expected = [10 + 0.3*i - 1.6*j, -20 + 0.4*i + 1.2*j, 30 + 3*k, 1]
        else:
            sign = -1 if grid == "reversed" else 1
            expected = [10 + sign*0.5*i, -20 + 2*j, 30 + sign*3*k, 1]
        np.testing.assert_allclose(result.ijk_to_lps @ [i, j, k, 1], expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("encoding", ["raw", "gzip", "gz"])
@pytest.mark.parametrize("endian", ["little", "big"])
def test_independent_ras_fixture_preserves_voxels(tmp_path, encoding, endian):
    api = _api()
    data = _data().astype("<f4" if endian == "little" else ">f4").tobytes()
    path = tmp_path / "ras.nrrd"
    path.write_bytes(_fixture(updates={
        "space": "RAS", "space directions": "(-0.3,-0.4,0) (1.6,-1.2,0) (0,0,3)",
        "space origin": "(-10,20,30)", "encoding": encoding, "endian": endian,
    }, payload=data if encoding == "raw" else gzip.compress(data)))
    result = api.read_nrrd(path, limits=_limits())
    np.testing.assert_array_equal(result.data, _data())
    np.testing.assert_allclose(result.ijk_to_lps, _affine(), rtol=0, atol=1e-12)
    api.assert_matching_grid(_source(), result)
    api.write_nrrd(tmp_path / "again.nrrd", result, limits=_limits())
    np.testing.assert_array_equal(api.read_nrrd(tmp_path / "again.nrrd", limits=_limits()).data, _data())


BAD_PAYLOADS = [
    ({}, b"", ""), ({}, b"\0"*95, ""), ({}, b"\0"*97, ""),
    ({"sizes": "1000000000 3 2"}, b"", ""),
    ({"sizes": "0 3 2"}, b"", ""), ({"sizes": "-1 3 2"}, b"", ""),
    ({"sizes": "4 3 2 1"}, b"", ""), ({"sizes": "4.0 3 2"}, b"", ""),
    ({"space directions": "(nan,0,0) (0,2,0) (0,0,3)"}, None, ""),
    ({"space directions": "(inf,0,0) (0,2,0) (0,0,3)"}, None, ""),
    ({"space directions": "(0,0,0) (0,2,0) (0,0,3)"}, None, ""),
    ({"space directions": "(1,0,0) (1,1,0) (0,0,3)"}, None, ""),
    ({"space directions": "none (0,2,0) (0,0,3)"}, None, ""),
    ({"space origin": "(0,0,inf)"}, None, ""),
    ({"space origin": None}, None, ""), ({"space directions": None}, None, ""),
    ({"space": None}, None, ""), ({"space": "scanner-xyz"}, None, ""),
    ({"space units": '"cm" "cm" "cm"'}, None, ""),
    ({"space dimension": "4"}, None, ""),
    ({"dimension": "4"}, None, ""), ({"kinds": "list domain domain"}, None, ""),
    ({"kinds": "vector domain domain"}, None, ""),
    ({"data file": "../../secret"}, None, ""), ({"datafile": "/tmp/private"}, None, ""),
    ({"data file": "safe.raw"}, None, ""), ({"data file": "LIST"}, None, ""),
    ({"encoding": "ascii"}, None, ""), ({"encoding": "bzip2"}, None, ""),
    ({"type": "block"}, None, ""), ({"endian": None}, None, ""),
    ({"endian": "middle"}, None, ""), ({"byte skip": "-1"}, None, ""),
    ({"line skip": "1"}, None, ""), ({"byteskip": "1"}, None, ""),
    ({}, None, "sizes: 4 3 2\n"), ({}, None, "mystery field: 3\n"),
    ({"encoding": "gzip"}, gzip.compress(b"\0" * 2_000_000), ""),
    ({"encoding": "gzip"}, gzip.compress(b"\0" * 95), ""),
    ({"encoding": "gzip"}, gzip.compress(b"\0" * 96)[:-1], ""),
    ({"encoding": "gzip"}, gzip.compress(b"\0" * 96) + b"junk", ""),
    ({"encoding": "gzip"}, gzip.compress(b"\0" * 96) + gzip.compress(b""), ""),
    ({"encoding": "gzip"}, b"not gzip", ""),
]


@pytest.mark.parametrize("updates,payload,extra", BAD_PAYLOADS, ids=[f"invalid-{i}" for i in range(len(BAD_PAYLOADS))])
def test_bad_payloads_fail_before_allocation(tmp_path, monkeypatch, updates, payload, extra):
    api = _api()
    path = tmp_path / "bad.nrrd"
    path.write_bytes(_fixture(updates=updates, payload=payload, extra=extra))

    def no_voxel_array(*args, **kwargs):
        pytest.fail("Invalid payload reached voxel array construction")

    monkeypatch.setattr(api.np, "frombuffer", no_voxel_array)
    with pytest.raises(SegmentationValidationError):
        api.read_nrrd(path, limits=_limits())


@pytest.mark.parametrize("delta,accept", [(0.0005, True), (0.002, False)])
@pytest.mark.parametrize("perturb", ["origin", "far-corner", "diagonal"])
def test_grid_uses_all_eight_corners_and_absolute_mm(delta, accept, perturb):
    api = _api()
    affine = _affine()
    if perturb == "origin":
        affine[0, 3] += delta
    elif perturb == "far-corner":
        affine[:3, 0] *= 1 + delta / 1.5
    else:
        affine[:3, 3] += delta / np.sqrt(3)
    result = api.NrrdVolume(_data(), affine, {})
    if accept:
        api.assert_matching_grid(_source(), result)
    else:
        with pytest.raises(SegmentationValidationError, match="grid|corner"):
            api.assert_matching_grid(_source(), result)


def test_grid_rejects_shape_and_euclidean_corner_mismatch():
    api = _api()
    with pytest.raises(SegmentationValidationError):
        api.assert_matching_grid(_source(), api.NrrdVolume(_data().reshape(3, 2, 4), _affine(), {}))
    affine = _affine()
    affine[:3, 3] += 0.0008  # Each coordinate passes 0.001, Euclidean distance does not.
    with pytest.raises(SegmentationValidationError):
        api.assert_matching_grid(_source(), api.NrrdVolume(_data(), affine, {}))


@pytest.mark.parametrize("dtype", ["i1", "u1", "i2", "u2", "i4", "u4", "i8", "u8", "f4", "f8"])
def test_scalar_types_noncontiguous_data_and_crlf(tmp_path, dtype):
    api = _api()
    path = tmp_path / "types.nrrd"
    data = _data().astype(dtype)[:, :, ::-1]
    api.write_nrrd(path, api.NrrdVolume(data, _affine(), {"encoding": "gzip"}), limits=_limits())
    header, payload = path.read_bytes().split(b"\n\n", 1)
    path.write_bytes(header.replace(b"\n", b"\r\n") + b"\r\n\r\n" + payload)
    result = api.read_nrrd(path, limits=_limits())
    np.testing.assert_array_equal(result.data, data)
    assert result.data.dtype == data.dtype


@pytest.mark.parametrize("limit,value", [("max_voxels", 23), ("max_uncompressed_bytes", 95), ("max_header_bytes", 20)])
def test_limits_apply_before_read_allocation_or_destination_changes(tmp_path, limit, value):
    api = _api()
    path = tmp_path / "bounded.nrrd"
    original = _fixture()
    path.write_bytes(original)
    with pytest.raises(SegmentationValidationError):
        api.read_nrrd(path, limits=_limits(**{limit: value}))
    with pytest.raises(SegmentationValidationError):
        api.write_nrrd(path, api.NrrdVolume(_data(), _affine(), {}), limits=_limits(**{limit: value}))
    assert path.read_bytes() == original


@pytest.mark.parametrize("updates", [
    {"sizes": "2 3 4"}, {"space origin": "(0,0,0)"}, {"type": "short"},
    {"data file": "../bad"}, {"encoding": "ascii"}, {"kinds": "list domain domain"},
    {"content": "oops\n\ndata file: /tmp/bad"}, {"content\nencoding": "raw"},
])
def test_writer_rejects_conflicting_or_unsafe_fields(tmp_path, updates):
    api = _api()
    path = tmp_path / "not-created.nrrd"
    with pytest.raises(SegmentationValidationError):
        api.write_nrrd(path, api.NrrdVolume(_data(), _affine(), updates), limits=_limits())
    assert not path.exists()


@pytest.mark.parametrize("bad", [0, -1, 1.5, True])
def test_invalid_limits(bad):
    with pytest.raises((ValueError, TypeError)):
        _limits(max_voxels=bad)


def test_header_cap_and_stream_reads_are_bounded(tmp_path, monkeypatch):
    api = _api()
    class BoundedStream(io.BytesIO):
        def read(self, size=-1):
            assert 0 <= size <= 65536
            return super().read(size)

        def readline(self, size=-1):
            assert 0 < size <= 1024*1024 + 1
            return super().readline(size)

    for blob, limits in [
        (_fixture(payload=b"x"*200000), _limits()),
        (b"NRRD0005\n#" + b"x"*(1024*1024) + b"\n\n", _limits(max_header_bytes=2*1024*1024)),
        (b"NRRD0005\n# no terminator", _limits()),
    ]:
        monkeypatch.setattr(Path, "open", lambda *a, **kw: BoundedStream(blob))
        with pytest.raises(SegmentationValidationError):
            api.read_nrrd(tmp_path / "virtual", limits=limits)


def test_hard_voxel_cap_precedes_materialization(tmp_path):
    api = _api()
    huge = np.broadcast_to(np.uint8(0), (1, 1, 256_000_001))
    limits = api.ExchangeLimits(1_000_000_000, 8*1024**3, 2*1024**2)
    with pytest.raises(SegmentationValidationError):
        api.write_nrrd(tmp_path / "huge.nrrd", api.NrrdVolume(huge, _affine(), {}), limits=limits)
    path = tmp_path / "header-only.nrrd"
    path.write_bytes(_fixture(updates={"sizes": "256000001 1 1", "type": "uchar"}, payload=b""))
    with pytest.raises(SegmentationValidationError):
        api.read_nrrd(path, limits=limits)


def test_metadata_is_preserved_without_overriding_geometry(tmp_path):
    api = _api()
    path = tmp_path / "metadata.nrrd"
    path.write_bytes(_fixture(extra="# comment\nITK_InputFilterName:=NrrdImageIO\ncontent: phantom\n"))
    result = api.read_nrrd(path, limits=_limits())
    assert result.fields["ITK_InputFilterName:="] == "NrrdImageIO"
    api.write_nrrd(tmp_path / "copy.nrrd", result, limits=_limits())
    copy = api.read_nrrd(tmp_path / "copy.nrrd", limits=_limits())
    assert copy.fields["content"] == "phantom"
    assert copy.fields["ITK_InputFilterName:="] == "NrrdImageIO"
    np.testing.assert_array_equal(copy.data, _data())


@pytest.mark.parametrize("encoding", [" raw ", "RAW ", " gzip "])
def test_writer_encoding_matches_normalized_header(tmp_path, encoding):
    api = _api()
    path = tmp_path / "normalized.nrrd"
    api.write_nrrd(path, api.NrrdVolume(_data(), _affine(), {"encoding": encoding}), limits=_limits())
    np.testing.assert_array_equal(api.read_nrrd(path, limits=_limits()).data, _data())


@pytest.mark.parametrize("control", ["\0", "\v", "\f", "\x1c", "\r"])
def test_header_rejects_embedded_control_characters(tmp_path, control):
    api = _api()
    path = tmp_path / "control.nrrd"
    original = _fixture(extra=f"content: before{control}#after\n")
    path.write_bytes(original)
    with pytest.raises(SegmentationValidationError):
        api.read_nrrd(path, limits=_limits())
    with pytest.raises(SegmentationValidationError):
        api.write_nrrd(path, api.NrrdVolume(_data(), _affine(), {"content": f"before{control}#after"}), limits=_limits())
    assert path.read_bytes() == original


def test_writer_rejects_custom_key_that_becomes_comment(tmp_path):
    api = _api()
    with pytest.raises(SegmentationValidationError):
        api.write_nrrd(tmp_path / "comment.nrrd", api.NrrdVolume(_data(), _affine(), {"#name:=": "lost"}), limits=_limits())


@pytest.mark.parametrize("encoding", ["raw", "gzip"])
@pytest.mark.parametrize("compressible", [True, False])
def test_multichunk_payloads_are_exact(tmp_path, encoding, compressible):
    api = _api()
    rng = np.random.default_rng(3)
    data = np.zeros((3, 200, 300), dtype=np.uint8) if compressible else rng.integers(0, 256, (3, 200, 300), dtype=np.uint8)
    limits = api.ExchangeLimits(data.size, data.nbytes, 4096)
    path = tmp_path / "multichunk.nrrd"
    api.write_nrrd(path, api.NrrdVolume(data, _affine(), {"encoding": encoding}), limits=limits)
    np.testing.assert_array_equal(api.read_nrrd(path, limits=limits).data, data)


def test_compressed_input_and_decompressed_output_are_bounded(tmp_path, monkeypatch):
    api = _api()
    total_read = 0
    # Gzip FNAME is legal but this unterminated filename exceeds our exchange cap.
    header = _fixture(updates={"encoding": "gzip"}, payload=b"")
    blob = header + b"\x1f\x8b\x08\x08\0\0\0\0\0\xff" + b"a"*200000

    class CountedStream(io.BytesIO):
        def read(self, size=-1):
            nonlocal total_read
            assert 0 <= size <= 65536
            result = super().read(size)
            total_read += len(result)
            return result

    monkeypatch.setattr(Path, "open", lambda *a, **kw: CountedStream(blob))
    with pytest.raises(SegmentationValidationError, match="compressed payload"):
        api.read_nrrd(tmp_path / "bounded-gzip", limits=_limits())
    assert total_read <= 96 + 65536 + 1

    real_decoder = api.zlib.decompressobj
    produced = 0

    class CountedDecoder:
        def __init__(self, *args):
            self.decoder = real_decoder(*args)

        def __getattr__(self, name):
            return getattr(self.decoder, name)

        def decompress(self, chunk, max_length=0):
            nonlocal produced
            assert 0 < max_length <= 65536
            result = self.decoder.decompress(chunk, max_length)
            produced += len(result)
            return result

    blob = header + gzip.compress(b"x"*2000000)
    monkeypatch.setattr(api.zlib, "decompressobj", CountedDecoder)
    with pytest.raises(SegmentationValidationError, match="decompressed payload"):
        api.read_nrrd(tmp_path / "bounded-bomb", limits=_limits())
    assert produced <= 97


def test_checksum_failure_never_exposes_voxels(tmp_path, monkeypatch):
    api = _api()
    payload = bytearray(gzip.compress(_data().tobytes()))
    payload[-8] ^= 1
    path = tmp_path / "checksum.nrrd"
    path.write_bytes(_fixture(updates={"encoding": "gzip"}, payload=payload))
    monkeypatch.setattr(api.np, "frombuffer", lambda *a, **kw: pytest.fail("Bad checksum reached voxel array"))
    with pytest.raises(SegmentationValidationError):
        api.read_nrrd(path, limits=_limits())


def test_atomic_writer_cleans_up_on_io_failure(tmp_path, monkeypatch):
    api = _api()
    path = tmp_path / "existing.nrrd"
    path.write_bytes(b"existing content")

    def failed_replace(*args):
        raise OSError("simulated replace failure")

    monkeypatch.setattr(api.os, "replace", failed_replace)
    with pytest.raises(OSError, match="simulated replace failure"):
        api.write_nrrd(path, api.NrrdVolume(_data(), _affine(), {}), limits=_limits())
    assert path.read_bytes() == b"existing content"
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("affine", [np.eye(3), np.zeros((4, 4)), np.full((4, 4), np.nan)])
def test_writer_and_grid_reject_invalid_affines(tmp_path, affine):
    api = _api()
    volume = api.NrrdVolume(_data(), affine, {})
    with pytest.raises(SegmentationValidationError):
        api.write_nrrd(tmp_path / "invalid.nrrd", volume, limits=_limits())
    with pytest.raises(SegmentationValidationError):
        api.assert_matching_grid(_source(), volume)


def test_supplied_budget_cannot_relax_hard_header_ceiling(tmp_path):
    api = _api()
    limits = _limits(max_header_bytes=2*1024**2)
    with pytest.raises(SegmentationValidationError):
        api.write_nrrd(tmp_path / "header.nrrd", api.NrrdVolume(_data(), _affine(), {"content": "x"*1024**2}), limits=limits)


def test_per_file_ceiling_includes_header_and_payload(tmp_path, monkeypatch):
    api = _api()
    path = tmp_path / "file-cap.nrrd"
    fixture = _fixture()
    path.write_bytes(fixture)
    monkeypatch.setattr(api, "_MAX_BYTES", len(fixture) - 1)
    with pytest.raises(SegmentationValidationError):
        api.read_nrrd(path, limits=_limits())
    with pytest.raises(SegmentationValidationError):
        api.write_nrrd(path, api.NrrdVolume(_data(), _affine(), {}), limits=_limits())
    assert path.read_bytes() == fixture
