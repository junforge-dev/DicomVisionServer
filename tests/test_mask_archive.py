import hashlib
import json
import struct
from dataclasses import replace

import numpy as np
import pytest

from app.models.segmentation import MaskProvenance, MaskRecord, SegmentationValidationError, SourceKey, SourceSnapshot
from app.services.segmentation import mask_archive as codec


PREFIX = struct.Struct(">8sI32s")
KEY = "b" * 64


def source():
    return SourceSnapshot(SourceKey("private-ws", "private-series", None, "private-rev"), "a" * 64,
                          np.zeros((3, 4, 6)), np.diag([2., 3., 4., 1.]), "private-frame", (), ())


def mask(s, name="private-id"):
    crop = np.array([[[1, 0, 1], [0, 0, 1]], [[0, 1, 0], [0, 0, 1]]], dtype=bool)
    return MaskRecord(name, "kidney_left", "Left kidney", "#Aabb00", False, 9, s.key, s.fingerprint,
                      (1, 1, 2), crop, MaskProvenance("trusted-model", "private-path", {"token":"private"},
                                                     "cuda", "private-time", False))


def parts(data):
    magic, length, digest = PREFIX.unpack_from(data)
    body = data[PREFIX.size:]
    assert digest == hashlib.sha256(body).digest()
    return magic, json.loads(body[:length]), body[length:]


def build(magic, header, bits):
    if not isinstance(header, bytes):
        header = json.dumps(header, separators=(",", ":")).encode()
    body = header + bits
    return PREFIX.pack(magic, len(header), hashlib.sha256(body).digest()) + body


def test_roundtrip_exact_crop_selection_overlap_empty_and_no_authority():
    s = source()
    m = mask(s)
    empty = replace(m, id="private-empty", manual_empty=True, voxels_zyx=np.zeros((1,1,1), bool),
                    provenance=replace(m.provenance, manually_edited=True))
    masks = (m, replace(m, id="private-2"), empty)
    data = codec.encode_mask_archive(s, masks, None, masks[1].id)
    assert parts(data)[2] == bytes.fromhex("a510a51000")
    assert b"private" not in data and b"trusted-model" not in data
    reopened = replace(s, key=replace(s.key, workspace_id="reopened"))
    result, selected = codec.decode_mask_archive(data, reopened, None)
    assert isinstance(result, tuple) and selected == result[1].id
    assert len({r.id for r in result}) == 3
    again, _ = codec.decode_mask_archive(data, reopened, None)
    assert not {r.id for r in result}.intersection(r.id for r in again)
    for old, new in zip(masks, result, strict=True):
        assert old.id != new.id and new.revision == 1 and new.source_key == reopened.key
        assert new.source_fingerprint == reopened.fingerprint
        assert new.provenance.engine == "mask-archive" and new.provenance.versions == {}
        for field in ("manual_empty", "offset_zyx", "organ_code", "label", "color", "visible"):
            assert getattr(old, field) == getattr(new, field)
        np.testing.assert_array_equal(old.voxels_zyx, new.voxels_zyx)


@pytest.mark.parametrize("series,phase", [("member", "1"), ("parent::phase::0", None)])
def test_phase_proof_and_grid_authority(series, phase):
    base = source()
    s = replace(base, key=replace(base.key, series_id=series, phase_id=phase))
    for key in (None, "", "x"*64, "0"*63):
        with pytest.raises(SegmentationValidationError):
            codec.encode_mask_archive(s, (mask(s),), key)
    data = codec.encode_mask_archive(s, (mask(s),), KEY)
    assert codec.decode_mask_archive(data, replace(s, key=replace(s.key, phase_id="2")), KEY)[1] is None
    for target, key in [(s, None), (s, "c"*64), (base, None), (replace(s, fingerprint="f"*64), KEY),
                        (replace(s, hu_zyx=np.zeros((4,4,6))), KEY), (replace(s, ijk_to_lps=np.eye(4)), KEY)]:
        with pytest.raises(SegmentationValidationError):
            codec.decode_mask_archive(data, target, key)


def test_encoder_guards_and_budgets(monkeypatch):
    s = source()
    m = mask(s)
    for masks, selection in [((m,), "unknown"), ((m,m), None), ((replace(m, offset_zyx=(3,0,0)),), None),
                             ((mask(replace(s, key=replace(s.key, series_id="other"))),), None),
                             ((replace(m, source_fingerprint="e"*64),), None)]:
        with pytest.raises(SegmentationValidationError):
            codec.encode_mask_archive(s, masks, None, selection)
    many = tuple(replace(m, id=str(i)) for i in range(129))
    data = codec.encode_mask_archive(s, many[:128], None)
    assert len(codec.decode_mask_archive(data,s,None)[0]) == 128
    with pytest.raises(SegmentationValidationError):
        codec.encode_mask_archive(s, many, None)
    assert codec.MAX_ARCHIVE_BYTES <= 66 * 1024**2
    assert codec.MAX_RAW_BYTES == 512 * 1024**2
    monkeypatch.setattr(codec, "MAX_RAW_BYTES", m.voxels_zyx.size * 127)
    with pytest.raises(SegmentationValidationError):
        codec.encode_mask_archive(s, many[:128], None)
    with pytest.raises(SegmentationValidationError):
        codec.decode_mask_archive(data, s, None)


def test_reject_corrupt_and_rehashed_malformed_archives_before_materialization(monkeypatch):
    s = source()
    data = codec.encode_mask_archive(s, (mask(s), mask(s,"second")), None)
    magic, h, bits = parts(data)
    def bad_header(**changes):
        return build(magic, h | changes, bits)
    def bad_mask(**changes):
        return bad_header(masks=[h["masks"][0], h["masks"][1] | changes])
    malformed = [data[:-1], data+b"x", data.replace(b"Left kidney", b"left kidney"),
                 data[:-1]+bytes([data[-1]^16]), build(b"badmagic", h, bits),
                 build(magic, h, bits[:-1]), build(magic, h, bits+b"x"),
                 build(magic, h, bits[:-1]+b"\x11"),  # Nonzero trailing padding.
                 build(magic, h, bits[:2]+b"\xa4\x00"),  # Last Z face empty.
                 build(magic, h, bits[:2]+b"\x00\x00"),
                 build(magic, b'{"version":1,'+json.dumps(h).encode()[1:], bits),
                 bad_header(version=2), bad_header(credential="no"), bad_header(selected=True),
                 bad_header(selected=2), bad_mask(shape=[2**63,2,3]), bad_mask(shape=[True,2,3]),
                 bad_mask(offset=[1,1,4]), bad_mask(offset=[1,-1,2]), bad_mask(path="/etc"),
                 bad_mask(empty=True), bad_mask(color="red"), bad_mask(visible=0), bad_mask(label="x"*4097)]
    monkeypatch.setattr(codec, "MaskRecord", lambda *a, **k: pytest.fail("materialized before preflight"))
    for blob in malformed:
        with pytest.raises(SegmentationValidationError):
            codec.decode_mask_archive(blob, s, None)


def test_header_and_file_size_limits(monkeypatch):
    s = source()
    masks = (mask(s),)
    data = codec.encode_mask_archive(s, masks, None)
    for limit, size in [("MAX_ARCHIVE_BYTES", len(data)), ("_MAX_HEADER", PREFIX.unpack_from(data)[1])]:
        with monkeypatch.context() as patch:
            patch.setattr(codec, limit, size)
            assert codec.encode_mask_archive(s, masks, None) == data
            assert codec.decode_mask_archive(data, s, None)[0]
            patch.setattr(codec, limit, size-1)
            with pytest.raises(SegmentationValidationError):
                codec.encode_mask_archive(s, masks, None)
            with pytest.raises(SegmentationValidationError):
                codec.decode_mask_archive(data, s, None)


def test_faces_may_be_witnessed_in_separate_packed_windows():
    s = replace(source(), hu_zyx=np.zeros((5, 201, 137)))
    crop = np.zeros(s.hu_zyx.shape, dtype=bool)
    for z,y,x in [(0,1,1),(4,1,1),(2,0,0),(2,200,136)]:
        crop[z,y,x] = True
    m = replace(mask(s), offset_zyx=(0,0,0), voxels_zyx=crop)
    data = codec.encode_mask_archive(s, (m,), None)
    result, _ = codec.decode_mask_archive(data, s, None)
    np.testing.assert_array_equal(result[0].voxels_zyx, crop)
    magic, header, _ = parts(data)
    crop[2,200,136] = False
    with pytest.raises(SegmentationValidationError):
        codec.decode_mask_archive(build(magic, header, np.packbits(crop).tobytes()), s, None)
