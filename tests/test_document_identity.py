"""Require actual identifiers for document attachments while retaining tag access."""
from pathlib import Path

import numpy as np
import pytest
from pydicom import dcmread

from app.schemas.dicom import DicomTagsRequest, LoadFolderRequest
from app.schemas.slice import SliceRequest
from app.services.dicom_tag_service import dicom_tag_service
from app.services.series_registry import series_registry
from app.services.slice_service import request_slice
from app.services.viewer_service import viewer_service
from tests.support.dicom_phantoms import write_ct_series
from tests.test_dicom_seg_document import phantom, register
from tests.test_gsps_import import _create_gsps
from tests.test_mpr_dicom_physical_e2e import _clear_viewer_state
from tests.test_patient_authority import _view


@pytest.fixture(autouse=True)
def fresh():
    _clear_viewer_state()
    yield
    _clear_viewer_state()


def set_uid(ds, field, value):
    if value:
        setattr(ds, field, value)
        if field == "SOPInstanceUID":
            ds.file_meta.MediaStorageSOPInstanceUID = value
    elif field in ds:
        del ds[field]


def create_pr(root, pid="UNKNOWN"):
    source = write_ct_series(root, np.ones((3, 6, 6))).paths
    for path in source:
        ds = dcmread(path)
        ds.PatientID, ds.PatientName = pid, "Example^One"
        ds.save_as(path, enforce_file_format=True)
    doc = root / "overlay.dcm"
    _create_gsps(doc, dcmread(source[0]))
    return source, doc


def load(path):
    return series_registry.load_folder(LoadFolderRequest(folderPath=str(path)))


def check_pr(root: Path, *, attached):
    rows = load(root).series_list
    image = next(s for s in rows if s.is_image_series)
    source = series_registry.get(image.series_id)
    assert bool(source.presentation_states_by_sop_uid) is attached
    if not attached:
        doc, = [s for s in rows if not s.is_image_series]
        assert doc.standard_object_type == "DICOM_GSPS" and doc.preferred_view_type == "Tag"
        tags = dicom_tag_service.get_series_tags(DicomTagsRequest(seriesId=doc.series_id, index=0))
        assert any(t.keyword == "GraphicAnnotationSequence" for t in tags.items)
    else:
        assert len(rows) == 1
    assert image.view_capabilities["stack"].supported
    view = _view(image)
    visible = viewer_service._build_visible_presentation_measurements(source, source.instances[0])
    assert bool(visible) is attached
    metadata = request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=0), view.workspace_id).header.metadata
    assert bool(metadata.get("presentationPolylines")) is attached


@pytest.mark.parametrize("field", [
    "study", "source-series", "document-series", "document-sop", "referenced-series", "referenced-class",
])
@pytest.mark.parametrize("value", ["", "0.0"])
def test_broken_gsps_link_keeps_the_document_but_not_an_overlay(tmp_path, field, value):
    paths, path = create_pr(tmp_path)
    doc = dcmread(path)
    series = doc.ReferencedSeriesSequence[0]
    if field == "study":
        set_uid(doc, "StudyInstanceUID", value)
    if field in ("study", "source-series"):
        for item in paths:
            ds = dcmread(item)
            set_uid(ds, "StudyInstanceUID" if field == "study" else "SeriesInstanceUID", value)
            ds.save_as(item, enforce_file_format=True)
    if field in ("source-series", "referenced-series"):
        set_uid(series, "SeriesInstanceUID", value)
    if field == "document-series":
        set_uid(doc, "SeriesInstanceUID", value)
    if field == "document-sop":
        set_uid(doc, "SOPInstanceUID", value)
    if field == "referenced-class":
        for group in (series, *doc.GraphicAnnotationSequence):
            set_uid(group.ReferencedImageSequence[0], "ReferencedSOPClassUID", value)
    doc.save_as(path, enforce_file_format=True)
    check_pr(tmp_path, attached=False)


def test_gsps_and_source_sharing_a_zero_sop_do_not_establish_a_link(tmp_path):
    sources, path = create_pr(tmp_path)
    image, doc = dcmread(sources[0]), dcmread(path)
    set_uid(image, "SOPInstanceUID", "0.0")
    image.save_as(sources[0], enforce_file_format=True)
    for group in (doc.ReferencedSeriesSequence[0], *doc.GraphicAnnotationSequence):
        set_uid(group.ReferencedImageSequence[0], "ReferencedSOPInstanceUID", "0.0")
    doc.save_as(path, enforce_file_format=True)
    check_pr(tmp_path, attached=False)


@pytest.mark.parametrize(("pid", "attached"), [
    ("UNKNOWN", False), ("000", False), ("n/A", False), ("00092", True), ("ANON-04", True),
])
def test_document_names_are_compared_if_the_number_is_not_evidence(tmp_path, pid, attached):
    _, path = create_pr(tmp_path, pid)
    doc = dcmread(path)
    doc.PatientName = "Example^Other"
    doc.save_as(path, enforce_file_format=True)
    check_pr(tmp_path, attached=attached)


@pytest.mark.parametrize("side", ["document", "last-source"])
def test_reselection_detaches_and_restores_graphics_on_open_views(tmp_path, side):
    sources, doc = create_pr(tmp_path)
    image, = load(tmp_path).series_list
    view = _view(image)

    def visible():
        return bool(request_slice(viewer_service, SliceRequest(viewId=view.view_id, sliceIndex=0),
                                  view.workspace_id).header.metadata.get("presentationPolylines"))

    assert visible()
    changed = sources[-1] if side == "last-source" else doc
    ds = dcmread(changed)
    for name, expected in (("Example^Conflict", False), ("Example^One", True)):
        ds.PatientName = name
        ds.save_as(changed, enforce_file_format=True)
        result = load(changed)
        assert image.series_id in result.changed_series_ids
        assert visible() is expected


@pytest.mark.parametrize("issue", [
    "zero-study", "zero-source-series", "missing-doc-series", "zero-doc-series", "zero-sop", "zero-frame",
])
def test_seg_requires_valid_identifiers_before_exposing_masks(phantom, issue):
    root, _, _ = phantom
    for path in root.glob("*/*.dcm"):
        ds = dcmread(path)
        if issue == "zero-study":
            ds.StudyInstanceUID = "0.0"
        if issue == "zero-frame":
            ds.FrameOfReferenceUID = "0.0"
        if issue == "zero-source-series":
            if ds.Modality == "SEG":
                ds.ReferencedSeriesSequence[0].SeriesInstanceUID = "0.0"
            else:
                ds.SeriesInstanceUID = "0.0"
        if ds.Modality == "SEG":
            if issue == "missing-doc-series":
                del ds.SeriesInstanceUID
            if issue == "zero-doc-series":
                ds.SeriesInstanceUID = "0.0"
            if issue == "zero-sop":
                set_uid(ds, "SOPInstanceUID", "0.0")
        ds.save_as(path, enforce_file_format=True)
    client, url = register(root, "seg-origin")
    assert client.get(url + "/open").status_code == 409
