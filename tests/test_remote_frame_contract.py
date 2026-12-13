from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from app.models.viewer import InstanceRecord, SeriesRecord, ViewGroupRecord, ViewRecord
from app.schemas.view import ViewHoverRequest
from app.services.viewer.shared import compat
from app.services.viewer_service import ViewerService


def test_dead_stage5_server_overlay_layers_retired() -> None:
    render_layers = Path(__file__).resolve().parents[1] / "app" / "services" / "render_layers"
    assert not (render_layers / "measurement_layer.py").exists()
    assert not (render_layers / "mpr_crosshair_layer.py").exists()
    assert not (render_layers / "orientation_layer.py").exists()


def test_remote_frame_identity_and_hover_staleness(monkeypatch) -> None:
    service = ViewerService()
    group = ViewGroupRecord(group_id="g1", group_type="mpr", series_id="s1", mpr_revision=3)
    series = SeriesRecord(
        series_id="s1",
        folder_path="/tmp/series",
        series_instance_uid="2.25.10",
        study_instance_uid="2.25.9",
        patient_id="P1",
        patient_name="Test^Patient",
        study_date="20260101",
        study_description="CT",
        accession_number="ACC1",
        modality="CT",
        series_description="CT Thin",
        instances=[
            InstanceRecord(path=Path("/tmp/a.dcm"), sop_instance_uid="2.25.11", instance_number=1, rows=64, columns=64, instance_key="k-0"),
            InstanceRecord(path=Path("/tmp/b.dcm"), sop_instance_uid="2.25.12", instance_number=2, rows=64, columns=64, instance_key="k-1"),
        ],
    )
    view = ViewRecord(view_id="v1", series_id="s1", view_type="Stack", width=64, height=64, current_index=0, view_group=group)

    frame0, version0 = service._build_remote_frame_identity(view, series)
    view.current_index = 1
    frame1, version1 = service._build_remote_frame_identity(view, series)
    assert frame0 and frame1 and frame0 != frame1
    assert version0 and version0 == version1

    monkeypatch.setattr(compat.view_registry, "get", lambda view_id, workspace_id=None: view)
    monkeypatch.setattr(compat.series_registry, "get", lambda series_id, workspace_id=None: series)
    monkeypatch.setattr(
        service,
        "_resolve_hover_sample_for_workspace",
        lambda *_args, **_kwargs: (1, 1, 42.0, "CT", "HU"),
    )

    fresh = service.handle_view_hover(
        ViewHoverRequest(viewId="v1", x=0.5, y=0.5, frameId=frame1, dataVersion=version1),
    )
    assert fresh.frame_id == frame1
    assert fresh.data_version == version1
    assert fresh.mpr_revision == 3
    assert fresh.stale is False

    stale_slice = service.handle_view_hover(
        ViewHoverRequest(viewId="v1", x=0.5, y=0.5, frameId=frame0, dataVersion=version1),
    )
    assert stale_slice.stale is True
    assert stale_slice.frame_id == frame1

    stale_version = service.handle_view_hover(
        ViewHoverRequest(viewId="v1", x=0.5, y=0.5, frameId=frame1, dataVersion="outdated-version"),
    )
    assert stale_version.stale is True


def test_presented_mpr_and_stack_hover_follow_actual_plane_and_transform(tmp_path, monkeypatch):
    import numpy as np
    from app.schemas.dicom import LoadFolderRequest
    from app.schemas.view import ViewCreateRequest
    from tests.support.dicom_phantoms import write_ct_series

    z, y, x = np.indices((5, 16, 16))
    write_ct_series(tmp_path, 100 * z + 2 * y + x)
    service = ViewerService()
    sid = compat.series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_id
    for kind in ('Stack', 'AX', 'COR', 'SAG'):
        created = compat.view_registry.create(ViewCreateRequest(seriesId=sid, viewType=kind, viewGroupKey='hover'))
        view = compat.view_registry.get(created.view_id)
        view.width = view.height = 256
        frame = service.render_view_by_id(view.view_id, image_format='png').meta
        request = ViewHoverRequest(viewId=view.view_id, x=.5, y=.5, frameId=frame.frame_id, dataVersion=frame.data_version)
        assert not service.handle_view_hover(request).stale
        assert frame.data_version == service._build_series_volume_cache_key(compat.series_registry.get(sid))
        if kind == 'Stack':
            view.offset_x += 48
            assert service.handle_view_hover(request).stale
            view.offset_x -= 48
            sample = service._resolve_hover_sample_for_workspace
            def sample_during_pan(snapshot, *args, **kwargs):
                view.offset_x += 48
                assert snapshot.offset_x == 0
                return sample(snapshot, *args, **kwargs)
            with monkeypatch.context() as patch:
                patch.setattr(service, '_resolve_hover_sample_for_workspace', sample_during_pan)
                delayed = service.handle_view_hover(request)
                assert delayed.stale and delayed.pixel_value is None



def test_remote_hover_omits_marked_mr_padding(tmp_path):
    import numpy as np
    from app.schemas.dicom import LoadFolderRequest
    from app.schemas.view import ViewCreateRequest
    from tests.support.dicom_phantoms import write_mr_series

    values = np.full((3, 16, 16), -32768)
    values[:, :4, :4] = np.arange(16).reshape((4, 4))
    write_mr_series(tmp_path, values, padding=-32768, photometric='MONOCHROME1')
    service = ViewerService()
    sid = compat.series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_id
    for kind in ('Stack', 'AX'):
        created = compat.view_registry.create(ViewCreateRequest(seriesId=sid, viewType=kind))
        view = compat.view_registry.get(created.view_id)
        view.width = view.height = 256
        frame = service.render_view_by_id(view.view_id, image_format='png').meta
        request = ViewHoverRequest(viewId=view.view_id, x=.5, y=.5, frameId=frame.frame_id, dataVersion=frame.data_version)
        sample = service.handle_view_hover(request)
        assert not sample.stale
        assert sample.pixel_value is None and sample.display_text is None
