"""A live fusion pair, delayed file IO and a saved pose must use the same registered sources."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from threading import Barrier, Event

import pytest
from fastapi import HTTPException
from pydicom import dcmread

from app.schemas.view import FusionRegistrationArtifactExportRequest, FusionRegistrationExportRequest, ViewOperationRequest
from app.services.viewer_service import viewer_service
from app.services.view_group_registry import ViewGroupRegistry
from app.services.view_registry import view_registry
from tests.test_fusion_registration_source import _export, _load, _load_registration, _open_pair, clean  # noqa: F401


def _replace(root: Path, side: str):
    path = sorted((root / side).glob("*.dcm"))[1]
    original = path.read_bytes()
    ds = dcmread(path)
    ds.PixelData = (ds.pixel_array + 1).tobytes()
    ds.save_as(path, enforce_file_format=True)
    _load(root)
    return lambda: path.write_bytes(original)


def _save(view, mode="br", directory=None):
    if directory is None:
        return viewer_service.export_fusion_registration_artifact(
            FusionRegistrationArtifactExportRequest(viewId=view.view_id, mode=mode))
    return viewer_service.export_fusion_registration(
        FusionRegistrationExportRequest(viewId=view.view_id, mode=mode, outputDirectory=str(directory)))


def _expect_stale(view, operation):
    with pytest.raises(HTTPException) as exc:
        operation()
    assert exc.value.status_code == 409
    assert view.series_id not in str(exc.value.detail)


@pytest.mark.parametrize("side", ["ct", "pet"])
@pytest.mark.parametrize("closed", [True, False])
def test_saved_pose_follows_unchanged_sources_only(tmp_path, side, closed):
    root = tmp_path / "input"
    view, original = _export(root)
    viewer_service.close_view_by_id(view.view_id)
    view = _open_pair(root)
    assert view.view_group.fusion_registration.translate_row_mm == 8
    if closed:
        viewer_service.close_view_by_id(view.view_id)
    restore = _replace(root, side)
    if not closed:
        for mode in ("br", "newDicom"):
            for dest in (None, tmp_path / "output"):
                _expect_stale(view, lambda: _save(view, mode, dest))
        assert not (tmp_path / "output").exists()
    second = _open_pair(root)
    assert (second.series_id, second.secondary_series_id) == (view.series_id, view.secondary_series_id)
    assert second.view_group is not view.view_group
    assert not second.view_group.fusion_registration.saved
    assert second.view_group.fusion_registration.translate_row_mm == 0
    with pytest.raises(HTTPException):
        _load_registration(second, original)

    second.view_group.fusion_registration.translate_row_mm = 27
    _save(second)
    restore()
    final = _open_pair(root)
    for stale in (second,) if closed else (view, second):
        _expect_stale(stale, lambda: _save(stale))
        _expect_stale(stale, lambda: _load_registration(stale, original))
        for action in ("save", "reset"):
            _expect_stale(stale, lambda: viewer_service._handle_fusion_registration(stale, ViewOperationRequest(
                viewId=stale.view_id, opType="fusionRegistration", subOpType=action)))
        viewer_service.close_view_by_id(stale.view_id)
    assert final.view_group.fusion_registration.translate_row_mm == 0
    assert _load_registration(final, original)
    assert final.view_group.fusion_registration.translate_row_mm == 8
    viewer_service.close_view_by_id(final.view_id)
    assert _open_pair(root).view_group.fusion_registration.translate_row_mm == 8


@pytest.mark.parametrize("mode", ["br", "newDicom"])
@pytest.mark.parametrize("local", [True, False])
@pytest.mark.parametrize("change", ["reregister", "move", "file"])
def test_source_change_while_encoding_does_not_publish(tmp_path, monkeypatch, mode, local, change):
    root = tmp_path / "input"
    view, _ = _export(root)
    group = view.view_group
    group.fusion_registration.saved = False
    dest = tmp_path / "output" if local else None
    method = ("_build_fusion_registration_sidecar_payload" if mode == "br"
              else "_build_fusion_registration_dicom_datasets")
    original = getattr(viewer_service, method)

    def encode(**kwargs):
        result = original(**kwargs)
        if change == "reregister":
            _replace(root, "ct")
        elif change == "file":
            next((root / "pet").glob("*.dcm")).unlink()
        else:
            group.fusion_registration.translate_row_mm += 1
        return result

    monkeypatch.setattr(viewer_service, method, encode)
    _expect_stale(view, lambda: _save(view, mode, dest))
    assert not group.fusion_registration.saved
    if dest is not None:
        assert not dest.exists() or not list(dest.iterdir())


def test_reload_while_reading_sidecar_cannot_write_late_pose(tmp_path, monkeypatch):
    view, payload = _export(tmp_path)
    check = viewer_service._fusion_registration_sidecar_matches_series
    before = deepcopy(view.view_group.fusion_registration)

    def verify(source, series, version):
        result = check(source, series, version)
        if series.series_id == view.secondary_series_id:
            _replace(tmp_path, "ct")
        return result

    monkeypatch.setattr(viewer_service, "_fusion_registration_sidecar_matches_series", verify)
    _expect_stale(view, lambda: _load_registration(view, payload))
    assert view.view_group.fusion_registration == before


@pytest.mark.parametrize("mode", ["br", "newDicom"])
def test_failed_local_write_keeps_old_output_and_no_partial_files(tmp_path, monkeypatch, mode):
    view, _ = _export(tmp_path / "input")
    output = tmp_path / "output"
    _save(view, mode, output)
    before = {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
    assert before
    view.view_group.fusion_registration.saved = False

    def fail_after_write(path, *_args, **_kwargs):
        Path(path).write_bytes(b"partial")
        raise OSError(str(output))

    if mode == "br":
        monkeypatch.setattr(Path, "write_text", fail_after_write)
    else:
        monkeypatch.setattr("app.services.viewer.export.dcmwrite", fail_after_write)
    with pytest.raises(HTTPException) as exc:
        _save(view, mode, output)
    assert str(output) not in exc.value.detail
    assert before == {p: p.read_bytes() for p in output.rglob("*") if p.is_file()}
    assert not view.view_group.fusion_registration.saved



def test_legacy_uid_only_pose_does_not_cross_a_replaced_source_or_become_valid_on_rescan(tmp_path):
    view, payload = _export(tmp_path, authority=None)
    payload["version"] = 1
    for role in ("ct", "pet"):
        del payload[role]["sourceFingerprint"]
    assert _load_registration(view, payload)
    restore = _replace(tmp_path, "pet")
    for unchanged in (False, True):
        if unchanged:
            restore()
        # A subsequent unchanged rescan must not erase the fact that these IDs were rebound.
        _load(tmp_path)
        opened = _open_pair(tmp_path)
        assert opened.secondary_series_id == view.secondary_series_id
        with pytest.raises(HTTPException) as exc:
            _load_registration(opened, payload)
        assert exc.value.status_code in (400, 409)
        assert not opened.view_group.fusion_registration.saved


def test_delayed_replacement_then_restore_cannot_publish_original_pose(tmp_path, monkeypatch):
    root = tmp_path / "input"
    view, _ = _export(root)
    make = viewer_service._build_fusion_registration_sidecar_payload

    def replace_twice(**kwargs):
        result = make(**kwargs)
        restore = _replace(root, "ct")
        other = _open_pair(root)
        other.view_group.fusion_registration.translate_col_mm = 29
        viewer_service._handle_fusion_registration(other, ViewOperationRequest(
            viewId=other.view_id, opType="fusionRegistration", subOpType="save"))
        restore()
        _load(root)
        return result

    monkeypatch.setattr(viewer_service, "_build_fusion_registration_sidecar_payload", replace_twice)
    _expect_stale(view, lambda: _save(view))
    final = _open_pair(root)
    assert not final.view_group.fusion_registration.saved
    assert final.view_group.fusion_registration.translate_col_mm == 0


def test_unrelated_scope_and_multiple_owners_keep_their_own_pose():
    registry = ViewGroupRegistry()

    def open_group(owner, pane):
        return registry.get_or_create_fusion_group_for_pair("ct", "pet", workspace_id=owner, view_group_key=pane)

    first = open_group("A", "fusion:ct:pet")
    second = open_group("A", "secondary")
    other = open_group("B", "fusion:ct:pet")
    for group in first, second, other:
        group.fusion_registration.translate_row_mm = 9
        registry.save_fusion_registration(group)
    registry.delete(second.group_id)
    registry.retire_fusion_sources("A", {"different"})
    registry.retire_fusion_sources("A", {"ct"})
    assert not open_group("A", "fusion:ct:pet").fusion_registration.saved
    assert not open_group("A", "secondary").fusion_registration.saved
    assert open_group("B", "fusion:ct:pet") is other
    assert other.fusion_registration.translate_row_mm == 9
    with pytest.raises(HTTPException):
        registry.save_fusion_registration(first)
    registry.delete(other.group_id)
    registry.delete_workspace("B")
    assert not open_group("B", "fusion:ct:pet").fusion_registration.saved


@pytest.mark.parametrize("mode", ["br", "newDicom"])
def test_close_during_write_leaves_no_result_and_preserves_last_success(tmp_path, monkeypatch, mode):
    root, dest = tmp_path / "input", tmp_path / "output"
    view, _ = _export(root)
    # Retain physical overlap so this test reaches the final write.
    view.view_group.fusion_registration.translate_row_mm = 1.3
    view.view_group.fusion_registration.saved = False
    method = "_write_fusion_registration_" + ("sidecar" if mode == "br" else "dicom_series")
    make = getattr(viewer_service, method)

    def close_after(*args, **kwargs):
        result = make(*args, **kwargs)
        viewer_service.close_view_by_id(view.view_id)
        return result

    monkeypatch.setattr(viewer_service, method, close_after)
    _expect_stale(view, lambda: _save(view, mode, dest))
    assert not list(dest.iterdir())
    assert _open_pair(root).view_group.fusion_registration.translate_row_mm == 8


def test_re_registration_during_view_creation_does_not_bind_stale_sources(tmp_path, monkeypatch):
    from app.schemas.view import ViewCreateRequest
    from app.services import view_registry as registry_module

    view, _ = _export(tmp_path)
    validate = registry_module._require_volume_compatible

    def reregister(record):
        validate(record)
        if record.series_id == view.secondary_series_id:
            _replace(tmp_path, "ct")

    monkeypatch.setattr(registry_module, "_require_volume_compatible", reregister)
    initial = [v.view_id for v in view_registry.list_all()]
    _expect_stale(view, lambda: view_registry.create(ViewCreateRequest(
        seriesId=view.series_id, secondarySeriesId=view.secondary_series_id, viewType="FusionOverlayAxial")))
    assert initial == [v.view_id for v in view_registry.list_all()]


def test_reregistration_can_publish_while_io_is_blocked(tmp_path, monkeypatch):
    root, dest = tmp_path / "input", tmp_path / "output"
    view, _ = _export(root)
    staged, resume = Event(), Event()
    write = viewer_service._write_fusion_registration_sidecar

    def delayed_write(*args, **kwargs):
        result = write(*args, **kwargs)
        staged.set()
        assert resume.wait(8)
        return result

    monkeypatch.setattr(viewer_service, "_write_fusion_registration_sidecar", delayed_write)
    with ThreadPoolExecutor(max_workers=2) as pool:
        save = pool.submit(_save, view, "br", dest)
        try:
            assert staged.wait(5)
            pool.submit(_replace, root, "pet").result(timeout=5)
        finally:
            resume.set()
        _expect_stale(view, lambda: save.result(timeout=5))
    assert not list(dest.iterdir())


def test_concurrent_unchanged_writes_preserve_both_results(tmp_path, monkeypatch):
    root, dest = tmp_path / "input", tmp_path / "output"
    view, _ = _export(root)
    view.view_group.fusion_registration.saved = False
    barrier = Barrier(2, timeout=5)
    write = viewer_service._write_fusion_registration_sidecar

    def delayed_write(*args, **kwargs):
        result = write(*args, **kwargs)
        barrier.wait()
        return result

    monkeypatch.setattr(viewer_service, "_write_fusion_registration_sidecar", delayed_write)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(_save, view, "br", dest) for _ in range(2)]
        first, second = (Path(future.result(timeout=8).file_path) for future in futures)
    assert first != second
    assert first.read_bytes() == second.read_bytes()
    assert set(dest.iterdir()) == {first, second}
