from pathlib import Path

import numpy as np
import pytest
from fastapi import HTTPException
from pydicom import dcmread
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid

from app.models.viewer import ViewRecord
from app.schemas.dicom import DicomTagsRequest, LoadFolderRequest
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
