"""A standalone PET interval belongs to the displayed unit and registered data."""
import asyncio
from unittest.mock import AsyncMock

import numpy as np
from pydicom import dcmread
import pytest

from app.schemas.view import ViewOperationRequest
from app.services.view_registry import view_registry
from app.services.viewer_service import viewer_service
from app.sockets import handlers
from app.sockets.runtime import ViewSocketHub
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_pet_auto_windows import _sparse_pair
from tests.test_pet_resampled_grid import numeric, open_view


@pytest.fixture
def pet(tmp_path):
    _clear_viewer_state()
    client, ids = _sparse_pair(tmp_path, -3.)
    try:
        yield client, ids
    finally:
        _clear_viewer_state()


def _view(pet, kind):
    return open_view(pet[0], pet[1]["PT"], kind, viewGroupKey="pet-range")


def _change(view, op="petConfig", **fields):
    return viewer_service.handle_view_operation(
        ViewOperationRequest(viewId=view, opType=op, **fields), defer_render=True,
    )


def _image(view):
    return viewer_service.render_view_by_id(view, image_format="png")


def _proof(view):
    meta = _image(view).meta
    return dict(expectedPetUnit=meta.pet_info.pet_unit, expectedDataVersion=meta.data_version)


def _assert_range(info, bounds):
    assert (info["petWindowMin"], info["petWindowMax"]) == pytest.approx(bounds, abs=1e-10)


@pytest.mark.parametrize("kind", ["PET", "AX"])
def test_drag_and_control_change_keep_signed_and_positive_lower_bounds(pet, kind):
    view = _view(pet, kind)
    _assert_range(_image(view).meta.pet_info.model_dump(by_alias=True), (-3, 17))
    for low in (-3., 2.125):
        _change(view, petWindowMin=low, petWindowMax=10.)
        _change(view, "window", actionType="start")
        _change(view, "window", actionType="move", x=10, y=0)
        _change(view, "window", actionType="end")
        _assert_range(_image(view).meta.pet_info.model_dump(by_alias=True), (low, 11.))
        _change(view, petControlWindowMax=8.)
        _assert_range(_image(view).meta.pet_info.model_dump(by_alias=True), (low, 8.))
        _change(view, petWindowMin=low, petWindowMax=17., petControlWindowMax=30.)
        _assert_range(_image(view).meta.pet_info.model_dump(by_alias=True), (low, 17.))


@pytest.mark.parametrize("kind", ["PET", "AX"])
def test_pet_range_metadata_and_raw_values_follow_both_endpoints(pet, kind):
    view = _view(pet, kind)
    peers = [_view(pet, plane) for plane in ("COR", "SAG")] if kind == "AX" else []
    client = pet[0]
    originals = {}
    for target in [view, *peers]:
        image = _image(target)
        originals[target] = (image.image_bytes, numeric(client.post("/api/v1/view/slice", json={"viewId": target}))[1])
    receipt = _change(view, petWindowMin=1.25, petWindowMax=17., petControlWindowMax=25.)
    if peers:
        assert set(receipt.broadcast_view_ids) == {view, *peers}
    for target in [view, *peers]:
        image = _image(target)
        header, samples = numeric(client.post("/api/v1/view/slice", json={"viewId": target}))
        np.testing.assert_array_equal(samples, originals[target][1])
        assert image.meta.data_version == header["dataVersion"]
        for info in (image.meta.pet_info.model_dump(by_alias=True), header["metadata"]["petInfo"]):
            _assert_range(info, (1.25, 17.))
            assert info["rangeIsAutoSuggestion"] is False
            assert info["controlWindowMax"] == 25.
            assert info["supportsPetWindowCheck"] is True
    _change(view, **_proof(view), petWindowMin=-3., petWindowMax=17., petControlWindowMax=30.)
    for target in [view, *peers]:
        image = _image(target)
        assert image.image_bytes == originals[target][0]
        assert image.meta.pet_info.range_is_auto_suggestion is True


@pytest.mark.parametrize("kind", ["PET", "AX"])
def test_manual_range_may_raise_the_control_ceiling_in_one_command(pet, kind):
    view = _view(pet, kind)
    _change(view, petWindowMin=-1., petWindowMax=42., petControlWindowMax=45.)
    _assert_range(_image(view).meta.pet_info.model_dump(by_alias=True), (-1., 42.))


def _socket(monkeypatch, view):
    server = AsyncMock()
    hub = ViewSocketHub()
    hub.attach_server(server)
    hub.bind_sid_workspace("sid", view_registry.get(view).workspace_id)
    hub.bind_view("sid", view)
    hub.set_slice_transport("sid", view, True)
    monkeypatch.setattr(handlers, "view_socket_hub", hub)

    async def send(op="petConfig", **fields):
        return await handlers._handle_operation(server, "sid", dict(viewId=view, opType=op, **fields))
    return server, send


@pytest.mark.parametrize("kind", ["PET", "AX"])
def test_pet_unit_switch_stale_replay_and_bad_bounds_are_atomic(pet, kind, monkeypatch):
    view = _view(pet, kind)
    server, send = _socket(monkeypatch, view)

    async def exercise():
        initial = _proof(view)
        assert initial["expectedPetUnit"] == "SUVbw"
        published = asyncio.Event()

        async def capture(event, data, **_kwargs):
            if event == "slice_result" and data[0]["metadata"]["petInfo"]["petUnit"] == "source":
                published.set()

        server.emit.side_effect = capture
        assert (await send(**initial, petUnit="source"))["ok"]
        await asyncio.wait_for(published.wait(), 2)
        before = _image(view)
        _assert_range(before.meta.pet_info.model_dump(by_alias=True), (0., 20000.))
        current = _proof(view)
        server.emit.reset_mock()
        for op, fields in [
            ("petConfig", dict(petUnit="SUVbw")), ("petConfig", dict(petWindowMin=-1., petWindowMax=4.)),
            ("window", dict(actionType="start")), ("window", dict(actionType="move", x=5)),
            ("window", dict(actionType="end", x=5)), ("window", dict(ww=11., wl=1.)),
        ]:
            assert await send(op, **initial, **fields) == {"ok": False, "code": "window-source-changed"}
        for fields in [
            dict(petWindowMin=3., petWindowMax=3.), dict(petWindowMin=3., petWindowMax=2.),
            dict(petWindowMin=False), dict(petWindowMax="3"), dict(petUnit=None), dict(petControlWindowMax=None),
            dict(petWindowMin=float("nan"), petWindowMax=3.), dict(petWindowMin=-1., petWindowMax=float("inf")),
            dict(petControlWindowMax=0.), dict(petUnit="SUVbw", petWindowMin=12., petWindowMax=31.),
            dict(petUnit="unknown"), dict(petUnit="kBqml"), dict(petWindowMin=1e308, petWindowMax=1.5e308),
        ]:
            result = await send(**current, pseudocolorPreset="bw", **fields)
            assert result == {"ok": False, "code": "invalid-window"}
        assert _image(view).meta.pet_info == before.meta.pet_info
        assert _image(view).image_bytes == before.image_bytes
        server.emit.assert_not_called()
        assert (await send(**current, petUnit="SUVbw"))["ok"]
        assert (await send(**initial, petWindowMin=-.5, petWindowMax=1.25))["ok"]
        _assert_range(_image(view).meta.pet_info.model_dump(by_alias=True), (-.5, 1.25))

    asyncio.run(exercise())


@pytest.mark.parametrize("kind", ["PET", "AX"])
def test_cross_slice_reopen_and_reset_use_the_expected_control(pet, kind):
    view = _view(pet, kind)
    proof = _proof(view)
    _change(view, **proof, petWindowMin=.011, petWindowMax=.0147, petControlWindowMax=4.)
    _change(view, "scroll", delta=1)
    _change(view, **proof, pseudocolorPreset="hotmetal")
    _assert_range(_image(view).meta.pet_info.model_dump(by_alias=True), (.011, .0147))
    assert _image(view).meta.pet_info.control_window_max == 4.
    _change(view, **proof, petUnit="source")
    assert _image(view).meta.pet_info.control_window_max == 20000.
    _change(view, "reset", subOpType="view")
    meta = _image(view).meta
    assert meta.pet_info.pet_unit == "SUVbw"
    _assert_range(meta.pet_info.model_dump(by_alias=True), (-3., 17.))
    assert meta.pet_info.control_window_max == 30.
    _change(view, **proof, petWindowMin=-1.5, petWindowMax=5.)
    if kind == "AX":
        # A pane opened later on the existing shared group uses the group's settings.
        peer = _view(pet, "COR")
        _assert_range(_image(peer).meta.pet_info.model_dump(by_alias=True), (-1.5, 5.))
        viewer_service.close_view_by_id(peer)
    viewer_service.close_view_by_id(view)
    fresh = _view(pet, kind)
    _assert_range(_image(fresh).meta.pet_info.model_dump(by_alias=True), (-3., 17.))
    _change(fresh, **_proof(fresh), petWindowMin=-1.5, petWindowMax=5.)
    _assert_range(_image(fresh).meta.pet_info.model_dump(by_alias=True), (-1.5, 5.))


@pytest.mark.parametrize("kind", ["PET", "AX"])
def test_queued_unit_change_cannot_apply_a_late_gesture_or_previous_unit(pet, kind, monkeypatch):
    view = _view(pet, kind)
    proof = _proof(view)
    _, send = _socket(monkeypatch, view)
    original = handlers._process_queued_mpr_operation

    async def exercise():
        entered, proceed = asyncio.Event(), asyncio.Event()

        async def hold(op):
            entered.set()
            await proceed.wait()
            await original(op)

        monkeypatch.setattr(handlers, "_process_queued_mpr_operation", hold)
        switch = asyncio.create_task(send(**proof, petUnit="source"))
        await asyncio.wait_for(entered.wait(), 2)
        stale = [asyncio.create_task(send("window", **proof, actionType=a, x=2, y=3))
                 for a in ("start", "move", "end")]
        stale.append(asyncio.create_task(send(**proof, petWindowMin=-.1, petWindowMax=.2)))
        await asyncio.sleep(0)
        proceed.set()
        results = await asyncio.wait_for(asyncio.gather(switch, *stale), 2)
        assert results[0]["ok"]
        assert results[1:] == [{"ok": False, "code": "window-source-changed"}] * 4
        _assert_range(_image(view).meta.pet_info.model_dump(by_alias=True), (0., 20000.))
        assert (await send(**_proof(view), petWindowMin=123., petWindowMax=456.))["ok"]
        _assert_range(_image(view).meta.pet_info.model_dump(by_alias=True), (123., 456.))

    asyncio.run(exercise())


@pytest.mark.parametrize("kind", ["PET", "AX"])
def test_unchanged_then_replaced_registration_during_conversion(pet, kind, tmp_path, monkeypatch):
    from app.schemas.dicom import LoadFolderRequest
    from app.services.series_registry import series_registry

    def register():
        rows = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path))).series_list
        assert next(row.series_id for row in rows if row.modality == "PT") == pet[1]["PT"]

    view = _view(pet, kind)
    initial = _proof(view)
    _, send = _socket(monkeypatch, view)
    original = viewer_service._build_fusion_pet_display_volume
    path = next((tmp_path / "pet").glob("*.dcm"))
    replaced = False

    def refresh(*args, **kwargs):
        nonlocal replaced
        display = original(*args, **kwargs)
        if not replaced and display.unit == "source":
            replaced = True
            ds = dcmread(path)
            pixels = ds.pixel_array.copy()
            pixels[1, 1] = 777
            ds.PixelData = pixels.tobytes()
            ds.save_as(path, enforce_file_format=True)
            register()
        return display

    async def exercise():
        register()
        # Apply synchronously before installing the conversion probe. A deferred
        # numeric frame also requests a source mapping when it builds its header.
        _change(view, **initial, petWindowMin=-.1, petWindowMax=.25)
        _assert_range(_image(view).meta.pet_info.model_dump(by_alias=True), (-.1, .25))
        # A guarded publication must not trust the record captured before conversion.
        with monkeypatch.context() as local:
            local.setattr(viewer_service, "_build_fusion_pet_display_volume", refresh)
            result = await send(**initial, petUnit="source", pseudocolorPreset="bw")
        assert replaced and result == {"ok": False, "code": "window-source-changed"}
        current = _proof(view)
        assert current["expectedPetUnit"] == "SUVbw"
        assert current["expectedDataVersion"] != initial["expectedDataVersion"]
        before = _image(view).meta.pet_info
        assert before.pseudocolor_preset != "bw"
        assert await send(**initial, petWindowMin=-2., petWindowMax=6.) == {
            "ok": False, "code": "window-source-changed",
        }
        assert _image(view).meta.pet_info == before
        assert (await send(**current, petWindowMin=-2., petWindowMax=6.))["ok"]
        _assert_range(_image(view).meta.pet_info.model_dump(by_alias=True), (-2., 6.))

    asyncio.run(exercise())


def test_grayscale_and_fusion_have_no_standalone_pet_window_capability(pet, monkeypatch):
    client, ids = pet
    for sid, kind, options in (
        (ids["CT"], "Stack", {}), (ids["CT"], "AX", {}), (ids["PT"], "Stack", {}),
        (ids["CT"], "FusionOverlayAxial", {"secondarySeriesId": ids["PT"]}),
    ):
        view = open_view(client, sid, kind, **options)
        meta = _image(view).meta
        assert meta.pet_info is None or "supportsPetWindowCheck" not in meta.pet_info.model_dump(by_alias=True)
        header, _ = numeric(client.post("/api/v1/view/slice", json={"viewId": view}))
        assert "supportsPetWindowCheck" not in (header["metadata"].get("petInfo") or {})
        server, send = _socket(monkeypatch, view)
        # Even a valid single-series version is insufficient on a fusion view.
        version = meta.source_data_versions[ids["PT"]] if options else meta.data_version
        result = asyncio.run(send(expectedPetUnit="source", expectedDataVersion=version,
                                  petWindowMin=-1., petWindowMax=3.))
        assert result == {"ok": False, "code": "window-source-changed"}
        server.emit.assert_not_called()


def test_malformed_window_evidence_does_not_degrade_to_unchecked(pet, monkeypatch):
    view = _view(pet, "PET")
    before = _image(view)
    proof = _proof(view)
    server, send = _socket(monkeypatch, view)
    for fields in (
        dict(expectedPetUnit="SUVbw"), dict(expectedDataVersion=proof["expectedDataVersion"]),
        dict(**proof, expectedWindowDomain="0"), dict(expectedPetUnit=None, expectedDataVersion=None),
        dict(**proof, numericSliceContext=dict(sliceIndex=1, frameId="old", dataVersion="old", navigationGeneration=0)),
    ):
        result = asyncio.run(send(**fields, petWindowMin=2., petWindowMax=4.))
        assert result == {"ok": False, "code": "invalid-window"}
    server.emit.assert_not_called()
    assert _image(view).image_bytes == before.image_bytes


def test_manual_window_does_not_change_pet_roi_or_threshold_measurements(tmp_path):
    from tests.test_pet_unit_publication import observed, panes
    _clear_viewer_state()
    try:
        views, _ = panes(tmp_path)
        original = [observed(v) for v in views]
        view = views[1].view_id
        _change(view, **_proof(view), petWindowMin=2., petWindowMax=4.)
        assert [observed(v) for v in views] == original
        _change(view, **_proof(view), petUnit="kBqml")
        converted = [observed(v) for v in views]
        assert all(item[:4] == ("kBqml",) * 4 for item in converted)
        assert [item[-1] for item in converted] == [item[-1] for item in original]
    finally:
        _clear_viewer_state()


@pytest.mark.parametrize("kind, mode", [("PET", "stack-pixel-preview"), ("AX", "mpr-pixel-preview")])
def test_checked_drag_pins_the_lower_bound_and_previews_keep_the_evidence(pet, kind, mode):
    from app.sockets.runtime import RenderRequest
    view = _view(pet, kind)
    proof = _proof(view)
    _change(view, **proof, petWindowMin=-2., petWindowMax=-1.)
    for action in ("start", "move", "end"):
        _change(view, "window", **proof, actionType=action, x=-10, y=0,
                interactionId="drag", canvasWidth=80, canvasHeight=80)
    # Delta is cumulative. Repeating a move on release must not apply it twice.
    result = viewer_service.render_view_by_id(
        view, image_format="webp", fast_preview=True, fast_preview_full_resolution=True, metadata_mode=mode,
    )
    meta = ViewSocketHub.build_image_update_payload(
        result.meta, RenderRequest(metadata_mode=mode, fast_preview=True, fast_preview_full_resolution=True),
    )
    assert meta["petInfo"]["supportsPetWindowCheck"]
    assert meta["dataVersion"] == proof["expectedDataVersion"]
    assert meta["petInfo"]["petUnit"] == proof["expectedPetUnit"]
    _assert_range(meta["petInfo"], (-2., -1.1))
    _change(view, "window", **proof, ww=.0147, wl=-.125)
    _assert_range(_image(view).meta.pet_info.model_dump(by_alias=True), (-.13235, -.11765))


@pytest.mark.parametrize("kind", ["PET", "AX"])
def test_small_window_edits_and_impossible_control_change(pet, kind, monkeypatch):
    view = _view(pet, kind)
    proof = _proof(view)
    _change(view, **proof, petWindowMin=2., petWindowMax=3.)
    _change(view, **proof, petWindowMin=2.0000005, petWindowMax=3.)
    before = _image(view).meta.pet_info
    _assert_range(before.model_dump(by_alias=True), (2.0000005, 3.))
    server, send = _socket(monkeypatch, view)
    for fields in (
        dict(petControlWindowMax=1.), dict(petControlWindowMax=float("inf")),
        dict(petWindowMin=.01, petWindowMax=.0100001), dict(petWindowMin=1e100, petWindowMax=2e100, petControlWindowMax=3e100),
        dict(petControlWindowMax=5., petWindowMin=1., petWindowMax=6.),
    ):
        assert asyncio.run(send(**proof, **fields)) == {"ok": False, "code": "invalid-window"}
    assert _image(view).meta.pet_info == before
    server.emit.assert_not_called()


@pytest.mark.parametrize("kind", ["PET", "AX"])
def test_reset_to_verified_sub_micro_auto_range_matches_original_grid(pet, kind, tmp_path, monkeypatch):
    from app.schemas.dicom import LoadFolderRequest
    from app.services.series_registry import series_registry

    for path in (tmp_path / "pet").glob("*.dcm"):
        ds = dcmread(path)
        mapping = ds.RealWorldValueMappingSequence[0]
        mapping.RealWorldValueIntercept, mapping.RealWorldValueSlope = 0., 1e-11
        ds.save_as(path, enforce_file_format=True)
    series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    view = _view(pet, kind)
    proof = _proof(view)
    original = _image(view)
    auto = original.meta.pet_info
    assert auto.auto_window_min == 0 and auto.auto_window_max == pytest.approx(2e-7)
    # Preserve existing native saturation and the standardized MPR minimum width.
    assert original.meta.window_info.ww == pytest.approx(2e-7 if kind == "PET" else 1e-6)
    _change(view, **proof, petWindowMin=0., petWindowMax=.8)
    _change(view, **proof, petWindowMin=auto.auto_window_min, petWindowMax=auto.auto_window_max)
    for switch in (False, True):
        if switch:
            _change(view, **proof, petUnit="source")
            _change(view, **_proof(view), petUnit="SUVbw")
        reset = _image(view)
        assert reset.meta.window_info == original.meta.window_info
        assert reset.image_bytes == original.image_bytes
        assert reset.meta.pet_info.range_is_auto_suggestion
        numeric_header, _ = numeric(pet[0].post("/api/v1/view/slice", json={"viewId": view}))
        assert numeric_header["metadata"]["petInfo"]["rangeIsAutoSuggestion"] is True
    _, send = _socket(monkeypatch, view)
    assert asyncio.run(send(**proof, petWindowMin=0., petWindowMax=3e-7)) == {
        "ok": False, "code": "invalid-window",
    }


@pytest.mark.parametrize("kind", ["PET", "AX", "Stack", "3D"])
def test_legacy_upper_only_command_keeps_zero_as_the_lower_bound(pet, kind):
    from tests.test_numeric_slice import create_view
    view = create_view(pet[1]["PT"], kind)
    _change(view.view_id, petWindowMin=0., petWindowMax=2e-7)
    assert view.window_width == 1e-6
    assert view.window_center == 5e-7
    for value in (1e-6, 1.5e-6, 0.000284, 0.0002845):
        _change(view.view_id, petWindowMin=0., petWindowMax=value)
        assert view.window_width == value
        assert view.window_center == value / 2.


@pytest.mark.parametrize("upper", [17., 16.9999995])
def test_fusion_manual_window_is_not_automatic_when_lower_bound_changes(pet, upper):
    client, ids = pet
    view = open_view(client, ids["CT"], "FusionOverlayAxial", secondarySeriesId=ids["PT"])
    initial = _image(view).meta.pet_info
    assert (initial.pet_window_min, initial.pet_window_max) == (-3., 17.)
    assert initial.range_is_auto_suggestion
    _change(view, "fusionConfig", fusionPetWindowMax=upper)
    meta = _image(view).meta.pet_info
    assert (meta.pet_window_min, meta.pet_window_max) == (0., upper)
    header, _ = numeric(client.post("/api/v1/view/slice", json={"viewId": view}))
    assert (meta.range_is_auto_suggestion, header["metadata"]["petInfo"]["rangeIsAutoSuggestion"]) == (False, False)


def test_fusion_tiny_automatic_window_round_trip(pet, tmp_path):
    from app.schemas.dicom import LoadFolderRequest
    from app.services.series_registry import series_registry

    for path in (tmp_path / "pet").glob("*.dcm"):
        ds = dcmread(path)
        mapping = ds.RealWorldValueMappingSequence[0]
        mapping.RealWorldValueIntercept, mapping.RealWorldValueSlope = 0., 1e-11
        ds.save_as(path, enforce_file_format=True)
    series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    client, ids = pet
    view = open_view(client, ids["CT"], "FusionOverlayAxial", secondarySeriesId=ids["PT"])
    initial = _image(view)
    auto = initial.meta.pet_info
    assert auto.auto_window_min == 0 and 0 < auto.auto_window_max < 1e-6
    assert auto.range_is_auto_suggestion
    _change(view, "fusionConfig", fusionPetWindowMax=.85)
    _change(view, "fusionConfig", fusionPetUnit=auto.pet_unit, fusionPetWindowMin=0.,
            fusionPetWindowMax=auto.auto_window_max)
    reset = _image(view)
    assert reset.meta.pet_info == auto
    assert reset.image_bytes == initial.image_bytes
    _change(view, "fusionConfig", fusionPetWindowMin=0., fusionPetWindowMax=1e-6)
    assert not _image(view).meta.pet_info.range_is_auto_suggestion
    header, _ = numeric(client.post("/api/v1/view/slice", json={"viewId": view}))
    assert not header["metadata"]["petInfo"]["rangeIsAutoSuggestion"]


def test_reset_same_unit_can_restore_a_larger_automatic_range(pet):
    client, ids = pet
    view = open_view(client, ids["CT"], "FusionOverlayAxial", secondarySeriesId=ids["PT"])
    before = _image(view)
    original = before.meta.pet_info
    _change(view, "fusionConfig", fusionPetControlWindowMax=1.5)
    _change(view, "fusionConfig", fusionPetUnit=original.pet_unit,
            fusionPetWindowMin=original.auto_window_min, fusionPetWindowMax=original.auto_window_max)
    reset = _image(view)
    assert reset.meta.pet_info == original
    assert reset.image_bytes == before.image_bytes
