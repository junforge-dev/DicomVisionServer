from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from app.models.viewer import ViewRecord
from app.schemas.dicom import DicomTagsRequest, LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.schemas.view import (
    ViewExportMeasurementOverlayPayload,
    ViewExportOverlaysPayload,
    ViewExportPointPayload,
)
from app.services.dicom_cache import dicom_cache
from app.services.dicom_gsps_export_service import build_gsps_dicom_bytes
from app.services.dicom_gsps_import_service import is_gsps_dataset, parse_gsps_dataset
from app.services.dicom_tag_service import dicom_tag_service
from app.services.series_registry import series_registry


def _create_test_dicom(path: Path) -> Dataset:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    dataset = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
    dataset.PatientName = "GSPS^Tester"
    dataset.PatientID = "patient-001"
    dataset.StudyDate = "20260527"
    dataset.StudyTime = "101112"
    dataset.StudyInstanceUID = generate_uid()
    dataset.SeriesInstanceUID = generate_uid()
    dataset.SOPClassUID = SecondaryCaptureImageStorage
    dataset.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    dataset.SeriesDescription = "GSPS Source"
    dataset.Modality = "OT"
    dataset.InstanceNumber = 1
    dataset.Rows = 512
    dataset.Columns = 256
    dataset.SamplesPerPixel = 1
    dataset.PhotometricInterpretation = "MONOCHROME2"
    dataset.PixelRepresentation = 0
    dataset.BitsStored = 16
    dataset.BitsAllocated = 16
    dataset.HighBit = 15
    dataset.PixelData = np.array([[1, 2], [3, 4]], dtype=np.uint16).tobytes()
    dataset.save_as(str(path), enforce_file_format=True)
    return dataset


def _create_gsps(path: Path, reference_dataset: Dataset) -> None:
    overlays = ViewExportOverlaysPayload(
        measurements=[
            ViewExportMeasurementOverlayPayload(
                measurementId="m-1",
                toolType="line",
                points=[ViewExportPointPayload(x=0.0, y=0.0), ViewExportPointPayload(x=1.0, y=1.0)],
                labelLines=["210.2 mm"],
            )
        ]
    )
    view = ViewRecord(view_id="view-1", series_id="series-1", view_type="Stack")
    path.write_bytes(build_gsps_dicom_bytes(view, overlays, reference_dataset))


def test_parse_gsps_dataset_returns_measurements_for_referenced_image(tmp_path: Path) -> None:
    source_dataset = _create_test_dicom(tmp_path / "source.dcm")
    gsps_path = tmp_path / "source-presentation-state.dcm"
    _create_gsps(gsps_path, source_dataset)
    gsps_dataset = dcmread(str(gsps_path), stop_before_pixels=True)

    assert is_gsps_dataset(gsps_dataset)
    records = parse_gsps_dataset(gsps_dataset, gsps_path)

    assert len(records) == 1
    record = records[0]
    assert record.referenced_sop_instance_uid == source_dataset.SOPInstanceUID
    assert record.measurements[0].label_lines == ("210.2 mm",)
    assert record.measurements[0].points[0].x == 0
    assert record.measurements[0].points[1].x == 255
    assert record.measurements[0].points[1].y == 511


def test_load_folder_attaches_gsps_to_source_series_without_extra_series(tmp_path: Path) -> None:
    series_registry.clear()
    dicom_cache.clear()
    source_dataset = _create_test_dicom(tmp_path / "source.dcm")
    _create_gsps(tmp_path / "source-presentation-state.dcm", source_dataset)

    load_response = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))

    assert len(load_response.series_list) == 1
    series = series_registry.get(load_response.series_list[0].series_id)
    states = series.presentation_states_by_sop_uid[source_dataset.SOPInstanceUID]
    assert len(states) == 1
    assert states[0].measurements[0].label_lines == ("210.2 mm",)


@pytest.mark.parametrize("conflict", ["patient", "study", "series", "class", "graphic-class", "issuer"])
def test_gsps_conflicting_identity_is_kept_in_tag_view(tmp_path, conflict):
    from app.services.series_registry import SeriesRegistry

    registry = SeriesRegistry()
    image_path = tmp_path / "image.dcm"
    source = _create_test_dicom(image_path)
    source.IssuerOfPatientID = "Hospital A"
    source.save_as(image_path, enforce_file_format=True)
    path = tmp_path / "state.dcm"
    _create_gsps(path, source)
    doc = dcmread(path)
    related = doc.ReferencedSeriesSequence[0]
    if conflict == "patient":
        doc.PatientID = "OTHER"
    elif conflict == "issuer":
        doc.IssuerOfPatientID = "Hospital B"
    elif conflict == "study":
        doc.StudyInstanceUID = generate_uid()
    elif conflict == "series":
        related.SeriesInstanceUID = generate_uid()
    elif conflict == "class":
        related.ReferencedImageSequence[0].ReferencedSOPClassUID = generate_uid()
    else:
        doc.GraphicAnnotationSequence[0].ReferencedImageSequence[0].ReferencedSOPClassUID = generate_uid()
    doc.save_as(path, enforce_file_format=True)
    registry.load_folder(LoadFolderRequest(folderPath=str(path)))
    registry.load_folder(LoadFolderRequest(folderPath=str(image_path)))
    image, = [s for s in registry.list_all() if s.is_image_series]
    assert not image.presentation_states_by_sop_uid
    orphan, = [s for s in registry.list_all() if s.standard_object_type == "DICOM_GSPS"]
    _create_gsps(path, source)
    fixed = registry.load_folder(LoadFolderRequest(folderPath=str(path)))
    assert fixed.changed_series_ids == [image.series_id]
    assert set(image.presentation_states_by_sop_uid) == {source.SOPInstanceUID}
    assert registry.list_all() == [image]
    if conflict in {"patient", "issuer"}:
        assert fixed.removed_series_ids == [orphan.series_id]
        with pytest.raises(HTTPException) as error:
            registry.get(orphan.series_id)
        assert error.value.status_code == 404


def test_reselecting_a_replaced_gsps_drops_the_previous_patients_graphic(tmp_path):
    from app.services.series_registry import SeriesRegistry

    registry = SeriesRegistry()
    source = _create_test_dicom(tmp_path / "image.dcm")
    path = tmp_path / "state.dcm"
    _create_gsps(path, source)
    original = registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    image = registry.get(original.series_id)
    assert set(image.presentation_states_by_sop_uid) == {source.SOPInstanceUID}
    doc = dcmread(path)
    doc.PatientID = "OTHER"
    doc.save_as(path, enforce_file_format=True)
    changed = registry.load_folder(LoadFolderRequest(folderPath=str(path)))
    assert changed.changed_series_ids == [image.series_id]
    assert not image.presentation_states_by_sop_uid
    new_doc, = [s for s in registry.list_all() if s.standard_object_type == "DICOM_GSPS"]
    assert new_doc.patient_id == "OTHER"
    assert new_doc.series_id not in changed.retired_mask_series_ids


def test_replacing_one_gsps_among_siblings_requires_folder_reload(tmp_path):
    from app.services.series_registry import SeriesRegistry

    registry = SeriesRegistry()
    source = _create_test_dicom(tmp_path / "image.dcm")
    path = tmp_path / "state.dcm"
    _create_gsps(path, source)
    doc = dcmread(path)
    doc.SOPInstanceUID = generate_uid()
    doc.save_as(tmp_path / "second.dcm", enforce_file_format=True)
    original = registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    image = registry.get(original.series_id)
    assert len(image.presentation_states_by_sop_uid[source.SOPInstanceUID]) == 2
    before = registry.registration_version(image.workspace_id)
    doc = dcmread(path)
    doc.PatientID = "OTHER"
    doc.save_as(path, enforce_file_format=True)
    with pytest.raises(HTTPException) as error:
        registry.load_folder(LoadFolderRequest(folderPath=str(path)))
    assert error.value.status_code == 409 and registry.registration_version(image.workspace_id) is before
    registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
    assert len(registry.get(image.series_id).presentation_states_by_sop_uid[source.SOPInstanceUID]) == 1


@pytest.mark.parametrize("scope", [None, (0, 2)])
def test_load_folder_attaches_gsps_graphic_to_every_applicable_image(tmp_path, scope):
    from copy import deepcopy

    from tests.support.dicom_phantoms import write_ct_series

    phantom = write_ct_series(tmp_path, np.zeros((3, 4, 4), dtype=np.int16))
    source_images = [dcmread(path) for path in phantom.paths]
    state_path = tmp_path / "state.dcm"
    _create_gsps(state_path, source_images[0])
    state = dcmread(state_path)
    related_series = state.ReferencedSeriesSequence[0]
    refs = []
    for image in source_images:
        ref = deepcopy(related_series.ReferencedImageSequence[0])
        ref.ReferencedSOPInstanceUID = image.SOPInstanceUID
        refs.append(ref)
    related_series.ReferencedImageSequence = refs
    graphic = state.GraphicAnnotationSequence[0]
    if scope is None:
        del graphic.ReferencedImageSequence
    else:
        graphic.ReferencedImageSequence = [refs[index] for index in scope]
    state.save_as(state_path, enforce_file_format=True)

    workspace = "gsps-multi-image"
    try:
        loaded = series_registry.load_folder(
            LoadFolderRequest(folderPath=str(tmp_path)), workspace_id=workspace
        )
        image, = loaded.series_list
        series = series_registry.get(image.series_id, workspace_id=workspace)
        expected = [source_images[index].SOPInstanceUID for index in (scope or (0, 1, 2))]
        assert set(series.presentation_states_by_sop_uid) == set(expected)
        for uid in expected:
            overlay, = series.presentation_states_by_sop_uid[uid]
            measurement, = overlay.measurements
            assert [(point.x, point.y) for point in measurement.points] == [(0, 0), (3, 3)]
    finally:
        series_registry.clear(workspace)


def test_numeric_slice_delivers_gsps_measurement_paths_and_text_on_the_source_image(tmp_path):
    from app.services.slice_service import request_slice
    from app.services.viewer_service import viewer_service
    from tests.support.dicom_phantoms import write_ct_series
    from tests.test_numeric_slice import create_view, _clear_viewer_state

    _clear_viewer_state()
    try:
        phantom = write_ct_series(tmp_path, np.zeros((2, 9, 11), dtype=np.int16))
        source = dcmread(phantom.paths[0])
        overlays = ViewExportOverlaysPayload(
            measurements=[
                dict(measurementId="length", toolType="line", points=[],
                     graphicPoints=[[1.5, 2.5], [5.5, 6.5]], labelLines=["20 mm"]),
                dict(measurementId="area", toolType="rect", points=[],
                     graphicPoints=[[2.5, 3.5], [4.5, 3.5], [4.5, 6.5], [2.5, 6.5], [2.5, 3.5]],
                     labelLines=["30 mm²"]),
            ],
            annotations=[
                dict(annotationId="note", toolType="arrow", points=[],
                     graphicPoints=[[3.5, 4.5], [7.5, 5.5]], text="Native note"),
            ],
        )
        state = build_gsps_dicom_bytes(
            ViewRecord(view_id="gsps", series_id="source", view_type="Stack"), overlays, source
        )
        (tmp_path / "state.dcm").write_bytes(state)
        loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
        image, = loaded.series_list
        view = create_view(image.series_id, "Stack")

        first, second = [
            request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=index),
                          view.workspace_id).header.metadata
            for index in range(2)
        ]

        assert first["sourceSopInstanceUid"] == source.SOPInstanceUID
        line, rectangle = first["presentationPolylines"]
        assert line["pixelPoints"] == [(1, 2), (5, 6)]
        assert line["labelLines"] == ["20 mm"]
        assert rectangle["pixelPoints"] == [(2, 3), (4, 3), (4, 6), (2, 6), (2, 3)]
        note, = first["presentationAnnotations"]
        assert note["pixelPoints"] == [(3, 4), (7, 5)]
        assert note["text"] == "Native note"
        assert "presentationPolylines" not in second and "presentationAnnotations" not in second

        (tmp_path / "state.dcm").unlink()
        request = SliceRequest(viewId=view.view_id, sliceIndex=0)
        with pytest.raises(HTTPException) as exc:
            request_slice(viewer_service, request, view.workspace_id)
        assert exc.value.status_code == 409
        series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
        refreshed = request_slice(viewer_service, request, view.workspace_id)
        assert "presentationPolylines" not in refreshed.header.metadata
        assert "presentationAnnotations" not in refreshed.header.metadata
    finally:
        _clear_viewer_state()


def test_open_graphic_preserves_all_vertices_in_legacy_overlay(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from app.services.viewer_service import ViewerService

    source = _create_test_dicom(tmp_path / "source.dcm")
    path = tmp_path / "state.dcm"
    _create_gsps(path, source)
    dataset = dcmread(path)
    graphic = dataset.GraphicAnnotationSequence[0].GraphicObjectSequence[0]
    graphic.NumberOfGraphicPoints = 4
    graphic.GraphicData = [1.5, 2.5, 8.5, 5.5, 10.5, 9.5, 12.5, 4.5]
    record = parse_gsps_dataset(dataset, path)[0].measurements[0]
    assert record.tool_type == "polyline"
    payload, = ViewerService._serialize_measurements(
        (record,), image_transform=SimpleNamespace(matrix=np.eye(3)), canvas_width=16, canvas_height=12,
    )
    assert payload.tool_type == "polyline"
    assert [(p.x*16, p.y*12) for p in payload.points] == [(1,2),(8,5),(10,9),(12,4)]
    assert payload.slice_index is None


def test_old_dicomvision_one_based_centers_remain_compatible(tmp_path: Path) -> None:
    source = _create_test_dicom(tmp_path / "source.dcm")
    path = tmp_path / "old-gsps.dcm"
    _create_gsps(path, source)
    dataset = dcmread(path)
    del dataset.file_meta.ImplementationVersionName
    for annotation in dataset.GraphicAnnotationSequence:
        for graphic in getattr(annotation, "GraphicObjectSequence", []):
            graphic.GraphicData = [float(value) + .5 for value in graphic.GraphicData]
        for text in getattr(annotation, "TextObjectSequence", []):
            text.AnchorPoint = [float(value) + .5 for value in text.AnchorPoint]
    points = parse_gsps_dataset(dataset, path)[0].measurements[0].points
    assert [(point.x, point.y) for point in points] == [(0, 0), (255, 511)]


def test_load_folder_registers_unattached_gsps_as_dicom_document_series(tmp_path: Path) -> None:
    series_registry.clear()
    dicom_cache.clear()
    try:
        source_path = tmp_path / "source.dcm"
        source_dataset = _create_test_dicom(source_path)
        source_path.unlink()
        _create_gsps(tmp_path / "source-presentation-state.dcm", source_dataset)

        load_response = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))

        assert len(load_response.series_list) == 1
        summary = load_response.series_list[0]
        assert summary.modality == "PR"
        assert summary.is_image_series is False
        assert summary.standard_object_type == "DICOM_GSPS"
        assert summary.preferred_view_type == "Tag"
        assert summary.instance_count == 1
        assert summary.thumbnail_url == ""

        tags = dicom_tag_service.get_series_tags(DicomTagsRequest(seriesId=summary.series_id, index=0))
        assert tags.total == 1
        assert any(item.keyword == "GraphicAnnotationSequence" for item in tags.items)

        with pytest.raises(HTTPException) as exc_info:
            series_registry.get_series_thumbnail_png(summary.series_id)
        assert exc_info.value.status_code == 404
    finally:
        series_registry.clear()
        dicom_cache.clear()


def test_duplicate_sop_instance_uid_blocks_gsps_attachment_and_structured_export(tmp_path: Path) -> None:
    from app.services.viewer_service import viewer_service

    series_registry.clear()
    dicom_cache.clear()
    try:
        def _write_valid_slice(path: Path, sop_uid: str, study_uid: str, series_uid: str, instance_num: int) -> Dataset:
            file_meta = FileMetaDataset()
            file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
            file_meta.MediaStorageSOPInstanceUID = generate_uid()
            file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            file_meta.ImplementationClassUID = generate_uid()
            ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\0" * 128)
            ds.PatientName = "GSPS^Tester"
            ds.PatientID = "patient-001"
            ds.StudyDate = "20260527"
            ds.StudyTime = "101112"
            ds.StudyInstanceUID = study_uid
            ds.SeriesInstanceUID = series_uid
            ds.SOPClassUID = SecondaryCaptureImageStorage
            ds.SOPInstanceUID = sop_uid
            ds.SeriesDescription = "GSPS Source"
            ds.Modality = "OT"
            ds.InstanceNumber = instance_num
            ds.Rows = 4
            ds.Columns = 4
            ds.SamplesPerPixel = 1
            ds.PhotometricInterpretation = "MONOCHROME2"
            ds.PixelRepresentation = 0
            ds.BitsStored = 16
            ds.BitsAllocated = 16
            ds.HighBit = 15
            ds.PixelData = np.full((4, 4), instance_num * 10, dtype=np.uint16).tobytes()
            ds.save_as(str(path), enforce_file_format=True)
            return ds

        shared_sop_uid = generate_uid()
        study_uid = generate_uid()
        series_uid = generate_uid()
        ds1 = _write_valid_slice(tmp_path / "slice1.dcm", shared_sop_uid, study_uid, series_uid, 1)
        _write_valid_slice(tmp_path / "slice2.dcm", shared_sop_uid, study_uid, series_uid, 2)

        _create_gsps(tmp_path / "shared-presentation-state.dcm", ds1)

        load_response = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)))
        image_summary = next(item for item in load_response.series_list if item.is_image_series)
        gsps_summary = next(item for item in load_response.series_list if item.standard_object_type == "DICOM_GSPS")
        assert image_summary.instance_count == 2
        assert gsps_summary.instance_count == 1

        image_series = series_registry.get(image_summary.series_id)
        assert shared_sop_uid in image_series.ambiguous_sop_instance_uids
        assert shared_sop_uid not in image_series.presentation_states_by_sop_uid

        view = ViewRecord(
            view_id="dup-view",
            series_id=image_series.series_id,
            view_type="Stack",
            current_index=0,
            width=256,
            height=512,
        )
        from app.services.view_registry import view_registry
        view_registry._view_by_id[view.view_id] = view
        try:
            overlays = ViewExportOverlaysPayload(
                measurements=[
                    ViewExportMeasurementOverlayPayload(
                        measurementId="m-dup",
                        toolType="line",
                        points=[ViewExportPointPayload(x=0.0, y=0.0), ViewExportPointPayload(x=1.0, y=1.0)],
                        labelLines=["10.0 mm"],
                    )
                ]
            )
            for fmt in ("dicom-gsps", "dicom-sr"):
                with pytest.raises(HTTPException) as exc_info:
                    viewer_service.export_view_by_id(view.view_id, fmt, overlays=overlays)
                assert exc_info.value.status_code == 409
        finally:
            view_registry._view_by_id.pop(view.view_id, None)
    finally:
        series_registry.clear()
        dicom_cache.clear()


@pytest.mark.parametrize("first", ["A", "B"])
def test_workspace_rechecks_references_across_loads_and_reloads(tmp_path, first):
    from app.services.viewer_service import viewer_service
    from app.services.view_registry import view_registry

    a, b = tmp_path / "A", tmp_path / "B"
    a.mkdir()
    b.mkdir()
    image = _create_test_dicom(a / "a.dcm")
    image.Rows = image.Columns = 2
    image.save_as(a / "a.dcm", enforce_file_format=True)
    _create_gsps(a / "state.dcm", image)
    image.PixelData = np.full((2, 2), 9, dtype=np.uint16).tobytes()
    image.save_as(b / "b.dcm", enforce_file_format=True)
    uid = image.SOPInstanceUID
    workspace = "reference-test"

    def load(path, ws=workspace):
        return series_registry.load_folder(LoadFolderRequest(folderPath=str(path)), workspace_id=ws)

    def registered_images(ws=workspace):
        return [s for s in series_registry.list_all(ws) if s.is_image_series and not s.is_virtual]

    def exports(series, status):
        from io import BytesIO
        view = ViewRecord(view_id="reference-view", series_id=series.series_id, view_type="Stack",
                          workspace_id=workspace, width=2, height=2, current_index=0)
        view_registry._view_by_id[view.view_id] = view
        overlays = ViewExportOverlaysPayload.model_validate({"measurements": [{
            "measurementId": "line", "toolType": "line", "points": [{"x": 0, "y": 0}, {"x": .5, "y": .5}],
            "labelLines": ["2 mm"]}]})
        for fmt in ("dicom-sr", "dicom-gsps"):
            if status == 409:
                with pytest.raises(HTTPException) as caught:
                    viewer_service.export_view_by_id(view.view_id, fmt, overlays=overlays, workspace_id=workspace)
                assert caught.value.status_code == status
            else:
                result = viewer_service.export_view_by_id(view.view_id, fmt, overlays=overlays, workspace_id=workspace)
                assert dcmread(BytesIO(result.file_bytes)).Modality in {"SR", "PR"}

    try:
        for path in ((a, b) if first == "A" else (b, a)):
            load(path)
        images = registered_images()
        assert len(images) == 2
        for series in images:
            assert uid in series.ambiguous_sop_instance_uids
            assert uid not in series.presentation_states_by_sop_uid
            exports(series, 409)
        load(a, "reference-other")
        other, = registered_images("reference-other")
        assert not other.ambiguous_sop_instance_uids
        assert uid in other.presentation_states_by_sop_uid

        # A re-import after the conflicting slice is removed restores the original binding.
        (b / "b.dcm").unlink()
        replacement = _create_test_dicom(b / "replacement.dcm")
        load(b)
        images = registered_images()
        assert len(images) == 2
        source, = [s for s in images if s.series_instance_uid == image.SeriesInstanceUID]
        assert source.ambiguous_sop_instance_uids == set()
        assert len(source.presentation_states_by_sop_uid[uid]) == 1
        exports(source, 200)
        assert any(s.series_instance_uid == replacement.SeriesInstanceUID for s in images)
    finally:
        view_registry._view_by_id.pop("reference-view", None)
        series_registry.clear(workspace)
        series_registry.clear("reference-other")


def test_identical_file_copy_is_one_slice_and_keeps_gsps(tmp_path):
    from shutil import copyfile
    from tests.support.dicom_phantoms import write_ct_series
    from app.services.dicom_compatibility import get_series_volume_compatibility

    phantom = write_ct_series(tmp_path, np.arange(60).reshape(3, 4, 5))
    source = dcmread(phantom.paths[1])
    copyfile(phantom.paths[1], tmp_path / "duplicate.dcm")
    _create_gsps(tmp_path / "presentation.dcm", source)
    workspace = "exact-copy-test"
    try:
        result = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)), workspace_id=workspace)
        summary, = result.series_list
        assert summary.instance_count == 3
        series = series_registry.get(summary.series_id, workspace_id=workspace)
        assert get_series_volume_compatibility(series).supported
        assert not series.ambiguous_sop_instance_uids
        assert len(series.presentation_states_by_sop_uid[source.SOPInstanceUID]) == 1
    finally:
        series_registry.clear(workspace)


@pytest.mark.parametrize("separate_folders", [False, True])
def test_duplicate_gsps_files_attach_once_and_conflicting_states_stay_in_tag_view(tmp_path, separate_folders):
    from shutil import copyfile

    workspace = "duplicate-pr"
    source = _create_test_dicom(tmp_path / "image.dcm")
    original = tmp_path / "state.dcm"
    _create_gsps(original, source)
    duplicate_folder = tmp_path
    if separate_folders:
        duplicate_folder = tmp_path / "copies"
        duplicate_folder.mkdir()
    copy = duplicate_folder / "state-copy.dcm"
    copyfile(original, copy)

    def reload():
        result = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)), workspace_id=workspace)
        image = next(s for s in result.series_list if s.is_image_series)
        states = series_registry.get(image.series_id, workspace).presentation_states_by_sop_uid
        return states.get(source.SOPInstanceUID, []), [s for s in result.series_list if s.modality == "PR"]

    try:
        states, documents = reload()
        assert len(states) == 1 and not documents
        bad = dcmread(copy)
        bad.GraphicAnnotationSequence[0].GraphicObjectSequence[0].GraphicData = [1., 2., 3., 4.]
        bad.save_as(copy, enforce_file_format=True)
        states, documents = reload()
        assert not states
        assert sum(doc.instance_count for doc in documents) == 2
        copy.unlink()
        states, documents = reload()
        assert len(states) == 1 and not documents
    finally:
        series_registry.clear(workspace)


def test_gsps_with_an_unresolved_image_remains_available_in_tag_view(tmp_path):
    from copy import deepcopy

    workspace = "partly-attached-pr"
    source = _create_test_dicom(tmp_path / "image.dcm")
    path = tmp_path / "state.dcm"
    _create_gsps(path, source)
    document = dcmread(path)
    missing = generate_uid()
    annotation = deepcopy(document.GraphicAnnotationSequence[0])
    annotation.ReferencedImageSequence[0].ReferencedSOPInstanceUID = missing
    document.GraphicAnnotationSequence.append(annotation)
    document.ReferencedSeriesSequence[0].ReferencedImageSequence.append(deepcopy(annotation.ReferencedImageSequence[0]))
    document.save_as(path, enforce_file_format=True)
    try:
        loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)), workspace_id=workspace)
        assert [s.modality for s in loaded.series_list] == ["OT", "PR"]
        image = series_registry.get(loaded.series_list[0].series_id, workspace)
        assert len(image.presentation_states_by_sop_uid[source.SOPInstanceUID]) == 1
        source.SOPInstanceUID = source.file_meta.MediaStorageSOPInstanceUID = missing
        source.save_as(tmp_path / "second.dcm", enforce_file_format=True)
        loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(tmp_path)), workspace_id=workspace)
        assert [s.modality for s in loaded.series_list] == ["OT"]
        assert len(series_registry.get(loaded.series_list[0].series_id, workspace).presentation_states_by_sop_uid) == 2
    finally:
        series_registry.clear(workspace)


def test_later_conflicting_gsps_document_detaches_old_annotation(tmp_path):
    workspace = "conflicting-pr-upload"
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    source = _create_test_dicom(first / "source.dcm")
    original = first / "state.dcm"
    _create_gsps(original, source)
    conflict = dcmread(original)
    conflict.GraphicAnnotationSequence[0].GraphicObjectSequence[0].GraphicData = [1., 2., 3., 4.]
    conflict.save_as(second / "conflict.dcm", enforce_file_format=True)
    try:
        image, = series_registry.load_folder(LoadFolderRequest(folderPath=str(first)), workspace_id=workspace).series_list
        assert source.SOPInstanceUID in series_registry.get(image.series_id, workspace).presentation_states_by_sop_uid
        loaded = series_registry.load_folder(LoadFolderRequest(folderPath=str(second)), workspace_id=workspace)
        assert len([s for s in loaded.series_list if s.modality == "PR"]) == 2
        assert source.SOPInstanceUID not in series_registry.get(image.series_id, workspace).presentation_states_by_sop_uid
    finally:
        series_registry.clear(workspace)
