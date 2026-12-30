import asyncio
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread
from pydicom.uid import generate_uid

from app.schemas.dicom import LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import ViewCreateRequest, ViewOperationRequest
from app.services.four_d_service import four_d_service
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service as service
from app.sockets import handlers
from tests.support.dicom_phantoms import write_ct_series
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_mpr_window_delivery import bind_panes


ORIGIN = np.array([70., -30., 17.])
IOP = (.8, .6, 0., -.6, .8, 0.)
SPACING = (3., 1.5, .5)
SHIFT = np.array(IOP[:3]) * .5 + [0, 0, 3.]
NEW_SPACING = (2.5, 1.2, .4)


@pytest.fixture(autouse=True)
def clean():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def phase_pair(root, change=None):
    study, frame = generate_uid(), generate_uid()
    for phase in (0, 1):
        mismatch = ('heterogrid' if change == 'unknown-heterogrid' else change) if phase else None
        z, y, x = np.indices((6 if mismatch == 'heterogrid' else 5, 7, 9))
        phantom = write_ct_series(root / str(phase), x + 10*y + 100*z + 1000*phase,
            series_description=f"Gated phase {phase}", study_uid=study,
            frame_of_reference_uid=generate_uid() if mismatch == 'frame' else frame,
            spacing_zyx_mm=NEW_SPACING if mismatch == 'heterogrid' else SPACING,
            orientation=(1.,0.,0.,0.,1.,0.) if mismatch == 'orientation' else IOP,
            origin_patient_mm=ORIGIN + (SHIFT if mismatch == 'heterogrid' else
                                        [20,0,0] if mismatch == 'origin' else np.zeros(3)),
            file_order=tuple(reversed(range(len(z)))) if phase else None)
        missing_all = change in ('unknown-grid', 'unknown-heterogrid')
        edited_paths = phantom.paths if missing_all else ()
        if mismatch in ('patient', 'issuer'):
            edited_paths = phantom.paths
        if mismatch in ('mixed-frame', 'missing-frame'):
            edited_paths = phantom.paths[-1:]
        for path in edited_paths:
            ds = dcmread(path)
            if mismatch == 'patient':
                ds.PatientID = 'OTHER'
            elif mismatch == 'issuer':
                ds.IssuerOfPatientID = 'OTHER'
            elif mismatch == 'mixed-frame':
                ds.FrameOfReferenceUID = generate_uid()
            elif missing_all or mismatch == 'missing-frame':
                del ds.FrameOfReferenceUID
            ds.save_as(path, enforce_file_format=True)
    loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(root)))
    return sorted(loaded.series_list, key=lambda s: s.series_description)


def view(summary, pane="AX"):
    vid = view_registry.create(ViewCreateRequest(seriesId=summary.series_id, viewType=pane,
        viewGroupKey=summary.series_id)).view_id
    v = view_registry.get(vid)
    v.width, v.height = 240, 240
    return v


def sync(source, target):
    return service.handle_view_operation(ViewOperationRequest(viewId=target.view_id,
        sourceViewId=source.view_id, opType="mprStateSync"))


@pytest.mark.parametrize('change', ['patient', 'issuer'])
def test_matching_study_and_geometry_cannot_join_different_patients(tmp_path, change):
    a, b = phase_pair(tmp_path, change)
    assert not a.is_four_d_series and not b.is_four_d_series
    source, target = view(a), view(b, 'COR')
    before = deepcopy(target.view_group)
    with pytest.raises(HTTPException) as error:
        sync(source, target)
    assert error.value.status_code == 422
    assert target.view_group == before


@pytest.mark.parametrize('change', ['unknown-grid', None])
def test_direct_sync_rejects_incomplete_geometry(tmp_path, change):
    a, b = phase_pair(tmp_path, change)
    source, target = view(a), view(b, 'COR')
    service._initialize_mpr_viewport(target)
    # An existing view and cached volume must not bypass validation of current source tags.
    instances = series_registry.get(b.series_id).instances
    instances[-1] = replace(instances[-1], image_position_patient=None)
    before = deepcopy(target.view_group)
    with pytest.raises(HTTPException) as error:
        sync(source, target)
    assert error.value.status_code == 422
    assert target.view_group == before


@pytest.mark.parametrize('change', ['mixed-frame', 'missing-frame'])
def test_phase_with_inconsistent_frame_of_reference_cannot_be_reconstructed(tmp_path, change):
    valid, mixed = phase_pair(tmp_path, change)
    assert valid.view_capabilities['mpr'].supported
    assert mixed.view_capabilities['stack'].supported
    assert mixed.view_capabilities['mpr'].blocked_code == 'mixed-frame-of-reference'
    with pytest.raises(HTTPException) as error:
        view(mixed)
    assert error.value.status_code == 422
    for phase in (valid, mixed):
        manifest = four_d_service.get_four_d_phases(phase.series_id, series_registry.list_all())
        assert manifest.view_capability == phase.view_capabilities['4d']
        assert manifest.view_capability.blocked_code == 'phase-mpr-unavailable'


@pytest.mark.parametrize('change', ['origin', 'orientation', 'frame', 'unknown-heterogrid'])
def test_valid_individual_volumes_are_not_necessarily_synchronizable(tmp_path, change):
    a, b = phase_pair(tmp_path, change)
    assert a.view_capabilities['mpr'].supported and b.view_capabilities['mpr'].supported
    source, target = view(a), view(b, 'COR')
    group = target.view_group
    before = deepcopy(group)
    with pytest.raises(HTTPException) as error:
        sync(source, target)
    assert error.value.status_code == 422
    assert group == before
    for s in (a, b):
        manifest = four_d_service.get_four_d_phases(s.series_id, series_registry.list_all())
        assert manifest.is_four_d_series
        capability = manifest.view_capability
        assert capability == s.view_capabilities['4d']
        if change == 'origin':
            assert capability.supported  # Coverage is evaluated for the current patient point.
        else:
            assert not capability.supported and capability.blocked_code == 'phase-geometry-mismatch'


@pytest.mark.parametrize('change', [None, 'unknown-grid', 'heterogrid'])
def test_sync_keeps_source_patient_pose_but_samples_target_phase(tmp_path, change):
    a,b = phase_pair(tmp_path, change)
    assert a.view_capabilities['4d'].supported
    src = [view(a, pane) for pane in ('AX','COR','SAG')]
    dst = [view(b, pane) for pane in ('AX','COR','SAG')]
    service._initialize_mpr_viewport(src[0])
    group = src[0].view_group
    record = series_registry.get(a.series_id)
    shape = service._get_series_volume(record).shape
    context = service._build_mpr_pose_context(src[0], shape, series=record)
    rotation = np.array([[1,0,0],[0,.8,-.6],[0,.6,.8]])
    pivot = context.cursor.center_world
    wanted = ORIGIN + np.array(IOP[:3])*2.5 + np.array(IOP[3:])*3 + [0,0,9]
    cursor = replace(context.cursor, center_world=pivot + rotation @ (wanted-pivot),
                     orientation_world=rotation @ context.cursor.orientation_world)
    service._sync_group_from_mpr_cursor(group, cursor, context.geometry, shape)
    group.mpr_model_rotation_world = tuple(map(tuple, rotation))
    group.mpr_model_rotation_pivot_world = tuple(pivot)
    sync(src[0], dst[0])
    for s,t in zip(src,dst):
        def sample(v):
            return request_slice(service, SliceRequest(viewId=v.view_id), v.workspace_id)
        f,g = sample(s), sample(t)
        affine = np.array(g.header.geometry.pixel_to_patient)
        source_axes = np.array(f.header.geometry.pixel_to_patient)[:3,:2]
        axes = affine[:3,:2]
        np.testing.assert_allclose(axes / np.linalg.norm(axes, axis=0),
                                   source_axes / np.linalg.norm(source_axes, axis=0), atol=1e-8)
        normal = np.cross(*axes.T)
        assert abs((wanted - affine[:3,3]) @ normal / np.linalg.norm(normal)) < 1e-6
        np.testing.assert_allclose(g.header.metadata['crosshairPatient']['center'], wanted, atol=1e-8)
        pixels = np.frombuffer(g.pixels, dtype='<f4').reshape(g.header.geometry.height, g.header.geometry.width)
        y,x = np.nonzero(np.isfinite(pixels))
        assert len(x) > 0
        delta = (affine[:3,:2] @ [x,y]).T + affine[:3,3] - ORIGIN
        dz,dy,dx = NEW_SPACING if change == 'heterogrid' else SPACING
        if change == 'heterogrid':
            delta -= SHIFT
        expected = 1000 + delta @ IOP[:3] / dx + 10*(delta @ IOP[3:])/dy + 100*delta[:,2]/dz
        np.testing.assert_allclose(pixels[y,x], expected, atol=1e-3)


def test_overlap_is_checked_at_source_patient_point_not_displayed_cursor(tmp_path):
    a, b = phase_pair(tmp_path, 'heterogrid')
    source, target = view(a), view(b, 'COR')
    service._initialize_mpr_viewport(source)
    record = series_registry.get(a.series_id)
    shape = service._get_series_volume(record).shape
    ctx = service._build_mpr_pose_context(source, shape, series=record)
    rotation = np.diag([-1., 1., -1.])
    inside = ORIGIN + np.array(IOP[:3])*2 + np.array(IOP[3:])*3 + [0,0,6]
    outside = inside - [0,0,6]  # Still in source; target starts 3 mm higher.
    pivot = (inside + outside) / 2
    group = source.view_group
    group.mpr_model_rotation_world = tuple(map(tuple, rotation))
    group.mpr_model_rotation_pivot_world = tuple(pivot)

    def set_patient(point):
        cursor = replace(ctx.cursor, center_world=pivot + rotation @ (point-pivot),
                         orientation_world=rotation @ ctx.cursor.orientation_world)
        service._sync_group_from_mpr_cursor(group, cursor, ctx.geometry, shape)

    set_patient(inside)  # Displayed center is outside the target.
    sync(source, target)
    before = deepcopy(target.view_group)
    set_patient(outside)  # Displayed center is inside the target.
    with pytest.raises(HTTPException, match='outside the target phase') as error:
        sync(source, target)
    assert error.value.status_code == 422
    assert target.view_group == before


def test_phase_sync_before_first_frame_loads_the_target_window(tmp_path):
    a, b = phase_pair(tmp_path)
    for instance in series_registry.get(b.series_id).instances:
        ds = dcmread(instance.path)
        ds.WindowWidth, ds.WindowCenter, ds.VOILUTFunction = 1, 1234.26, "SIGMOID"
        ds.save_as(instance.path, enforce_file_format=True)
    series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    src, dst = view(a), view(b)
    service.snapshot_view_by_id_for_render(src.view_id)
    assert not dst.is_initialized
    sync(src, dst)
    frame = request_slice(service, SliceRequest(viewId=dst.view_id), dst.workspace_id)
    assert frame.header.metadata["window_info"] == dict(ww=1, wl=1234.26)
    assert frame.header.metadata["sourceWindow"] == dict(ww=1, wl=1234.26, windowFunction="SIGMOID")
    assert frame.header.metadata["windowFunction"] == "SIGMOID"


@pytest.mark.parametrize(('previous', 'pane'), [('window', 'AX'), ('pan', 'COR'), ('zoom', 'SAG')])
def test_returning_to_resized_phase_after_gesture_delivers_three_confirmed_frames(tmp_path, monkeypatch, previous, pane):
    a, b = phase_pair(tmp_path)
    source = view(b)
    targets = {p: view(a, p) for p in ('AX', 'COR', 'SAG')}
    _, hub, send, frames, tasks = bind_panes(monkeypatch, targets)

    async def run():
        await send(pane, previous, 'start', 0, 0)
        await send(pane, previous, 'end', 10, -10)
        window = targets['AX'].window_center
        assert frames()
        for target in targets.values():
            target.width, target.height = 220, 320
        for sync_id in ('phase-sync-4', 'again'):
            response = await handlers._handle_operation(hub._server, 'reader', {
                'viewId': targets['AX'].view_id, 'opType': 'mprStateSync',
                'sourceViewId': source.view_id, 'interactionId': sync_id,
            })
            assert response['ok'] is True
            await asyncio.gather(*tasks)
            arrived = frames()
            assert set(arrived) == {v.view_id for v in targets.values()}
            for frame in arrived.values():
                assert frame.get('interactionId') == sync_id
                assert frame['mprRevision'] == response['mprRevision']
                assert not frame['fastPreview']
        # A late drop from before the sync cannot change this phase.
        if previous == 'window':
            await send('AX', 'window', 'end', 99, 77, stale=True)
            assert targets['AX'].window_center == window
        await send('COR', 'window', 'start', 0, 0, interactionId='new-drag')
        await send('COR', 'window', 'end', 3, 4, interactionId='new-drag')
        assert all(frame.get('interactionId') == 'new-drag' for frame in frames().values())

    asyncio.run(run())


@pytest.mark.parametrize('supersede', ['new-window', 'new-sync', 'unbind', 'late-error', 'cancel'])
def test_phase_reply_cannot_preempt_new_activity(tmp_path, monkeypatch, supersede):
    a, b = phase_pair(tmp_path)
    source = view(b)
    targets = {p: view(a, p) for p in ('AX', 'COR', 'SAG')}
    _, hub, send, frames, tasks = bind_panes(monkeypatch, targets)
    original = handlers._handle_view_operation_for_socket

    async def run():
        paused = asyncio.Event()
        resume = asyncio.Event()

        async def pause_first(payload, *args):
            if payload.interaction_id == 'first':
                paused.set()
                await resume.wait()
                if supersede == 'late-error':
                    raise HTTPException(status_code=422, detail='previous phase')
            return await original(payload, *args)

        monkeypatch.setattr(handlers, '_handle_view_operation_for_socket', pause_first)

        def switch(receipt):
            return asyncio.create_task(handlers._handle_operation(hub._server, 'reader', {
                'opType': 'mprStateSync', 'viewId': targets['AX'].view_id,
                'sourceViewId': source.view_id, 'interactionId': receipt,
            }))

        first = switch('first')
        await asyncio.wait_for(paused.wait(), 3)
        if supersede == 'unbind':
            hub.unbind_sid('reader')
        elif supersede == 'cancel':
            first.cancel()
        elif supersede == 'new-sync':
            second = switch('second')
            await asyncio.sleep(0)
        else:
            await send('COR', 'window', 'start', 0, 0, interactionId='drag', enqueue_only=True)
        resume.set()
        if supersede == 'cancel':
            with pytest.raises(asyncio.CancelledError):
                await first
        else:
            assert await first == {'ok': False, 'code': 'stale-interaction'}
        if supersede == 'new-sync':
            assert (await second)['ok']
        if supersede in ('new-window', 'late-error'):
            await send('COR', 'window', 'end', 10, -10, interactionId='drag')
        await asyncio.gather(*tasks)
        received = frames()
        if supersede in ('unbind', 'cancel'):
            assert not received
        else:
            assert len(received) == 3
            assert {f['interactionId'] for f in received.values()} == {'second' if supersede == 'new-sync' else 'drag'}
        assert not any(call.args[0] in ('image_error', 'render_error') for call in hub._server.emit.await_args_list)
        assert not hub._phase_syncs

    asyncio.run(asyncio.wait_for(run(), 8))


def test_rejected_phase_sync_leaves_the_original_gesture_usable(tmp_path, monkeypatch):
    a, b = phase_pair(tmp_path, 'patient')
    source = view(b)
    targets = {p: view(a, p) for p in ('AX', 'COR', 'SAG')}
    _, hub, send, frames, _ = bind_panes(monkeypatch, targets)

    async def run():
        await send('COR', 'window', 'start', 0, 0)
        reply = await handlers._handle_operation(hub._server, 'reader', {
            'opType': 'mprStateSync', 'viewId': targets['AX'].view_id,
            'sourceViewId': source.view_id, 'interactionId': 'refused',
        })
        assert not reply['ok']
        hub._server.emit.reset_mock()
        await send('COR', 'window', 'end', 2, 1)
        assert len(frames()) == 3
        assert all(frame['interactionId'] == 'COR-window' for frame in frames().values())
        assert not hub._phase_syncs

    asyncio.run(run())
