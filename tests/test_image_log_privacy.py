"""Keep patient and file details out of routine diagnostics, including exception chains."""
import asyncio
import io
import logging
from zipfile import ZipFile

import numpy as np
import pytest
from fastapi import UploadFile
from pydicom import dcmread
from pydicom.uid import generate_uid

from app.services.dicom_cache import DicomCache
from app.services.dicom_upload_service import DicomUploadService
from app.services.four_d_service import FourDService
from app.services.series_registry import series_registry
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import CT_PATIENT_ID, write_ct_series, write_pet_bqml_series
from tests.test_fusion_registration_source import _open_pair, _export, clean
from tests.test_registration_command_ack import _connect

PRIVATE = "SYNTH-PRIVATE-QUERY"
DETAIL = f"/private/{PRIVATE}.dcm http://127.0.0.1/profile?PatientID={PRIVATE} Bearer {PRIVATE}"


def _diagnostics(caplog, *private):
    records = [record for record in caplog.records if record.name.startswith("app.")]
    assert records
    text = "\n".join(logging.Formatter().format(record) for record in records)
    assert not any(value in text for value in (PRIVATE, "PatientID=", "Bearer ", *private))
    return text


@pytest.mark.parametrize("present", [True, False])
def test_cache_miss_hit_and_evict_keep_counts_without_file_or_uid(tmp_path, caplog, present):
    paths = write_ct_series(tmp_path / PRIVATE, np.ones((2, 8, 8))).paths
    uid = str(dcmread(paths[0]).SOPInstanceUID)
    cache = DicomCache(max_entries=1)
    with caplog.at_level(logging.DEBUG, logger="app.services.dicom_cache"):
        first = cache.get(uid if present else None, paths[0])
        assert cache.get(uid if present else None, paths[0]) is first
        cache.get(None, paths[1])
    text = _diagnostics(caplog, uid, str(tmp_path), first.source_fingerprint.split(":")[-1])
    assert text.count("dicom cache miss") == 2 and text.count("dicom cache hit") == 1
    assert f"dicom cache evict bytes={first.byte_size}" in text


def test_failed_source_and_phase_read_keep_error_class_only(tmp_path, caplog, monkeypatch):
    path, = write_ct_series(tmp_path / PRIVATE, np.ones((1, 8, 8))).paths

    def fail(*args, **kwargs):
        raise OSError(DETAIL)

    monkeypatch.setattr("pydicom.dcmread", fail)
    with caplog.at_level(logging.DEBUG, logger="app.services"):
        with pytest.raises(OSError):
            DicomCache().get(None, path)
        assert FourDService._read_header(path) is None
    text = _diagnostics(caplog, str(tmp_path))
    assert "4D phase" in text and "dicom cache" in text and text.count("OSError") == 2


def test_fusion_warns_on_mismatched_geometry_without_exposing_either_uid(tmp_path, caplog):
    volume = np.ones((3, 5, 5))
    ct_frame, pt_frame = generate_uid(), generate_uid()
    write_ct_series(tmp_path / "ct", volume, frame_of_reference_uid=ct_frame)
    write_pet_bqml_series(tmp_path / "pet", volume, patient_id=CT_PATIENT_ID)
    for path in (tmp_path / "pet").glob("*.dcm"):
        ds = dcmread(path)
        ds.FrameOfReferenceUID = pt_frame
        ds.save_as(path, enforce_file_format=True)
    view = _open_pair(tmp_path)
    view.width, view.height = 256, 192
    viewer_service._initialize_fusion_viewport(view)
    assert not view.view_group.fusion_frame_of_reference_matched
    assert "Frame of Reference mismatch" in _diagnostics(caplog, ct_frame, pt_frame, str(tmp_path))


@pytest.mark.parametrize("archive", [True, False])
def test_upload_reports_counts_without_paths(tmp_path, caplog, archive):
    path, = write_ct_series(tmp_path / "source", np.ones((1, 8, 8))).paths
    service = DicomUploadService(upload_root=tmp_path / PRIVATE)
    workspace = "safe-logging-test"
    try:
        with caplog.at_level(logging.INFO, logger="app.services"):
            if archive:
                zipped = tmp_path / f"{PRIVATE}.zip"
                with ZipFile(zipped, "w") as bundle:
                    bundle.write(path, "sample.dcm")
                result = service.load_archive_path(str(zipped), workspace_id=workspace)
            else:
                source = UploadFile(io.BytesIO(path.read_bytes()), filename=f"{PRIVATE}.dcm")
                result = asyncio.run(service.upload_and_load([source], workspace_id=workspace))
        assert result.series_list[0].instance_count == 1
        text = _diagnostics(caplog, str(tmp_path))
        assert "files=1" in text and "bytes=" in text
    finally:
        series_registry.clear(workspace)


def test_socket_failed_registration_retains_error_class_but_no_raw_exception(tmp_path, caplog, monkeypatch):
    view, file = _export(tmp_path)

    def fail(*args, **kwargs):
        raise ValueError(DETAIL)

    monkeypatch.setattr(viewer_service, "handle_view_operation", fail)
    caplog.clear()

    async def run():
        send = _connect(monkeypatch, view)
        assert not (await send("load", fusionRegistrationFile=file))["ok"]

    asyncio.run(run())
    text = _diagnostics(caplog, str(tmp_path))
    assert "view_operation" in text and "ValueError" in text


def test_production_access_logging_does_not_echo_query_strings():
    # Run with independent logging state, exactly as Uvicorn loading an application.
    import os
    import subprocess
    import sys

    program = """
import logging
from uvicorn import Config
config = Config('app.main:app', access_log=True)
config.load()
logging.getLogger('uvicorn.access').info('%s - "%s %s HTTP/%s" %d', '127.0.0.1', 'GET',
     '/health?PatientID=SYNTH-PRIVATE-QUERY', '1.1', 200)
"""
    proc = subprocess.run([sys.executable, "-B", "-c", program], capture_output=True, text=True,
                          env={**os.environ, "APP_ENV": "production"}, check=True, timeout=30)
    assert PRIVATE not in proc.stdout + proc.stderr


def test_dimse_logs_never_include_request_response_or_warning_payloads():
    import os
    import subprocess
    import sys

    program = """
import logging
from uvicorn import Config
from app.core.logging import setup_logging
Config('app.main:app', access_log=True).load()
setup_logging()
association = logging.getLogger('pynetdicom.association')
association.info('(0010,0010) PN [%s] # 1 PatientName', 'SYNTH-PRIVATE-QUERY')
association.warning('C-FIND peer detail %s', 'SYNTH-PRIVATE-QUERY')
try:
    raise ValueError('SYNTH-PRIVATE-QUERY')
except ValueError:
    association.exception('C-GET failed at /private/SYNTH-PRIVATE-QUERY')
"""
    proc = subprocess.run(
        [sys.executable, "-B", "-c", program], capture_output=True, text=True,
        env={**os.environ, "APP_ENV": "production", "LOG_LEVEL": "DEBUG"}, check=True, timeout=30,
    )
    text = proc.stdout + proc.stderr
    assert PRIVATE not in text and "PatientName" not in text
    assert text.count("DIMSE stage=pynetdicom.association category=WARNING") == 1
    assert text.count("DIMSE stage=pynetdicom.association category=ValueError") == 1


def _render_failure(*args, **kwargs):
    raise OSError(DETAIL)


def test_vtk_startup_failure_keeps_stage_and_error_type(caplog, monkeypatch):
    from fastapi import FastAPI
    from app import main
    from app.services.volume_rendering import gpu_render_process

    monkeypatch.setattr(main, "start_local_ai", lambda *args: None)
    monkeypatch.setattr(main, "revoke_local_ai", lambda *args: None)
    monkeypatch.setattr(gpu_render_process, "start_gpu_render_process_if_enabled", _render_failure)
    monkeypatch.setattr(gpu_render_process, "shutdown_gpu_render_process", lambda: None)

    async def run():
        async with main.application_lifespan(FastAPI()):
            pass

    asyncio.run(run())
    text = _diagnostics(caplog, "Traceback")
    assert "VTK render diagnostics" in text and "OSError" in text


def test_vtk_probe_hides_platform_error_details(monkeypatch):
    from types import SimpleNamespace
    from app.services.volume_rendering import diagnostics

    window = SimpleNamespace(
        SetOffScreenRendering=lambda flag: None, SetSize=lambda w, h: None,
        AddRenderer=lambda renderer: None, Render=_render_failure, Finalize=lambda: None,
    )
    monkeypatch.setattr(diagnostics, "vtkRenderWindow", lambda: window)
    assert diagnostics.collect_vtk_render_diagnostics()["error"] == "OSError"


def test_3d_teardown_failure_keeps_stage_and_error_type(caplog, monkeypatch):
    from types import SimpleNamespace
    from app.services import viewer_service as module

    view = SimpleNamespace(view_id="closed-view", view_type="3D", view_group=None)
    monkeypatch.setattr(module.view_registry, "delete", lambda *a, **kw: view)
    monkeypatch.setattr(module, "_get_vtk_volume_renderer", _render_failure)
    assert viewer_service.close_view_by_id(view.view_id).view_id == view.view_id
    text = _diagnostics(caplog, "Traceback")
    assert "release 3D render session" in text and "OSError" in text


def test_3d_progress_and_webrtc_callbacks_keep_safe_debug_details(caplog):
    from types import SimpleNamespace
    from app.services.webrtc_3d_transport import WebRtc3DTransportManager

    session = SimpleNamespace(sender=SimpleNamespace(_send_keyframe=_render_failure))
    with caplog.at_level(logging.DEBUG, logger="app.services"):
        viewer_service._emit_render_progress(_render_failure, "loading", loaded_count=1)
        assert not WebRtc3DTransportManager._request_sender_keyframe(session, sid="session", view_id="view")
    text = _diagnostics(caplog, "Traceback")
    assert "render progress" in text and "keyframe" in text and text.count("OSError") == 2
