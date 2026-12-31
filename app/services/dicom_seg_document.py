"""Resolve an external SEG and its original native source within one workspace."""

import base64
import hashlib
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from threading import BoundedSemaphore, Lock

import numpy as np
import pydicom
from fastapi import HTTPException
from isotome_core.dicom_loader import DicomLoader
from isotome_core.dicom_results import SegmentResult, build_segmentation
from isotome_core.segmentation_import import load_segmentation_source, read_segmentation
from isotome_core.segmentation_masks import apply_mask_runs, segmentation_edit_voxels
from isotome_core.volume_manager import VolumeBuildError
from PIL import Image
from pydicom.multival import MultiValue

from app.core.patient_identity import is_linkable_uid
from app.core.source_file import FileStamp
from app.schemas.dicom_seg import SegExport
from app.services.series_references import matches_document_source
from app.services.series_registry import series_registry

MAX_SOURCE_VOXELS = 128 * 1024**2
MAX_MASK_VOXELS = 128 * 1024**2
MAX_SEGMENT_BYTES = 128 * 1024**2
MAX_SLICE_RUNS = 131072
_jobs = BoundedSemaphore(2)
_cache_lock = Lock()
# Keep one immutable import. Registration and file checks apply on every use.
_cached = None


def clear_document_cache(workspace_id=None):
    global _cached
    with _cache_lock:
        if _cached is not None and (
            workspace_id is None or _cached.workspace == workspace_id
        ):
            _cached = None


def _stamp(instance):
    try:
        stamp = FileStamp.from_path(instance.path)
    except OSError as exc:
        raise HTTPException(
            409, "A registered source file is unavailable; reload the source and SEG."
        ) from exc
    if instance.registered_stamp != stamp:
        raise HTTPException(
            409, "A registered file has changed; reload the source and SEG."
        )
    return stamp


def _refs(ds):
    refs = set()
    for name in ("SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"):
        for group in ds.get(name, ()):
            for derivation in group.get("DerivationImageSequence", ()):
                for ref in derivation.get("SourceImageSequence", ()):
                    value = ref.get("ReferencedFrameNumber")
                    values = (
                        value
                        if isinstance(value, (MultiValue, list, tuple))
                        else (value,)
                    )
                    refs.update(
                        (
                            str(ref.ReferencedSOPInstanceUID),
                            int(n) if n is not None else None,
                        )
                        for n in values
                    )
    return refs


def _resolve(doc, index, workspace):
    if doc.standard_object_type != "DICOM_SEG":
        raise HTTPException(422, "Select a DICOM Segmentation Storage series.")
    if not 0 <= index < len(doc.instances):
        raise HTTPException(422, "SEG instance index is outside this series.")
    instance = doc.instances[index]
    if instance.sop_instance_uid in doc.ambiguous_sop_instance_uids:
        raise HTTPException(409, "Conflicting files use this SEG instance UID. Reload the matching SEG copy.")
    stamp = _stamp(instance)
    if stamp.size > MAX_SEGMENT_BYTES:
        raise HTTPException(413, "SEG file exceeds the size budget.")
    ds = pydicom.dcmread(instance.path, stop_before_pixels=True)
    if str(ds.get("SOPInstanceUID", "")) != instance.sop_instance_uid:
        raise HTTPException(409, "The registered SEG instance has changed.")
    if ds.get("SegmentationType") != "BINARY":
        raise HTTPException(422, "Only binary DICOM SEG can be edited.")
    frames = int(ds.get("NumberOfFrames", 0))
    rows = int(ds.get("Rows", 0))
    cols = int(ds.get("Columns", 0))
    if min(rows, cols, frames) < 1 or not ds.get("SegmentSequence"):
        raise HTTPException(422, "SEG frame dimensions or segments are missing.")
    if frames * rows * cols > MAX_MASK_VOXELS:
        raise HTTPException(413, "SEG frames exceed the decoding budget.")
    references = ds.get("ReferencedSeriesSequence", ())
    if len(references) != 1:
        raise HTTPException(409, "SEG must reference one registered source series.")
    ref_series = references[0]
    frame_refs = _refs(ds)
    uids = {
        str(ref.get("ReferencedSOPInstanceUID", ""))
        for ref in ref_series.get("ReferencedInstanceSequence", ())
    }
    uids.update(uid for uid, _ in frame_refs)
    if not uids or not all(is_linkable_uid(uid) for uid in (
        doc.study_instance_uid, doc.series_instance_uid, instance.sop_instance_uid,
        str(ds.get("FrameOfReferenceUID", "")), str(ref_series.get("SeriesInstanceUID", "")), *uids,
    )):
        raise HTTPException(409, "SEG requires valid study, series, frame of reference and instance identifiers.")
    candidates = [
        s
        for s in series_registry.list_all(workspace)
        if s.is_image_series
        and not s.is_virtual
        and s.series_instance_uid == str(ref_series.SeriesInstanceUID)
        and s.study_instance_uid == str(ds.get("StudyInstanceUID", ""))
        and s.patient_id == (str(ds.get("PatientID", "")).strip() or None)
        and matches_document_source(doc, s)
        and uids.issubset(i.sop_instance_uid for i in s.instances)
    ]
    # A referenced series may be registered under several directory partitions.
    # Only identical complete grids are interchangeable, including unreferenced slices.
    grids = {tuple(i.content_digest for i in s.instances) for s in candidates}
    if len(grids) != 1 or any(s.ambiguous_sop_instance_uids for s in candidates):
        raise HTTPException(
            409, "SEG references a missing or ambiguous source in this workspace."
        )
    source = candidates[0]
    classes = {i.sop_instance_uid: i.sop_class_uid for i in source.instances}
    if any(
        not is_linkable_uid(str(ref.get("ReferencedSOPClassUID", "")))
        or ref.get("ReferencedSOPClassUID") != classes.get(str(ref.ReferencedSOPInstanceUID))
        for ref in ref_series.get("ReferencedInstanceSequence", ())
    ):
        raise HTTPException(409, "SEG references a different source SOP class.")
    if any(
        i.frame_of_reference_uid
        and i.frame_of_reference_uid != str(ds.get("FrameOfReferenceUID", ""))
        for i in source.instances
    ):
        raise HTTPException(409, "SEG and source have different frames of reference.")
    if not source.instances:
        raise HTTPException(409, "SEG source has no registered frames.")
    reference = (
        workspace,
        doc.series_id,
        source.series_id,
        index,
        str(ds.SOPInstanceUID),
        stamp,
        tuple((str(i.path), _stamp(i)) for i in source.instances),
    )
    revision = hashlib.sha256(repr(reference).encode()).hexdigest()
    return source, instance, revision, frame_refs


@dataclass
class Document:
    volume: object
    instances: tuple
    planes: tuple
    segments: dict
    evaluations: dict
    description: dict


@dataclass(frozen=True)
class CachedDocument:
    workspace: str
    series_id: str
    index: int
    registry_version: object
    revision: str
    source_id: str
    data: Document


def _load(doc, src, instance, revision, refs):
    # The SEG's sparse frame references must resolve to exactly one native grid.
    source = load_segmentation_source(
        [i.path for i in src.instances],
        series_uid=src.series_instance_uid,
        frame_references=refs,
        max_voxels=MAX_SOURCE_VOXELS,
    )
    volume = source.volume
    records, evaluations = read_segmentation(
        instance.path, volume, source.instances, max_voxels=MAX_MASK_VOXELS
    )
    g = volume.geometry
    segments = {r["source_segment_number"]: r for r in records}
    rows = [
        {
            "number": n,
            "label": r["name"],
            "color": r["color"],
            "voxelCount": evaluations[r["id"]].metrics["count"],
        }
        for n, r in segments.items()
    ]
    first = records[0]
    layers = np.flatnonzero(first["mask"].any(axis=(1, 2)))
    initial = int(first["mask_offset"][0] + layers[len(layers) // 2])
    desc = {
        "revision": revision,
        "instanceCount": len(doc.instances),
        "sourceSeriesId": src.series_id,
        "sourceDescription": src.series_description or src.modality or "Source image",
        "rows": g.rows,
        "columns": g.columns,
        "slices": g.slice_count,
        "rowSpacing": g.row_spacing,
        "columnSpacing": g.column_spacing,
        "initialSlice": initial,
        "segments": rows,
    }
    planes = tuple(
        sorted(
            source.instances,
            key=lambda i: np.dot(
                i.image_position_patient, g.slice_index_direction_patient
            ),
        )
    )
    return Document(volume, source.instances, planes, segments, evaluations, desc)


@contextmanager
def document(workspace, series_id, index, revision=None):
    global _cached
    if not _jobs.acquire(blocking=False):
        raise HTTPException(429, "The SEG reader is busy; retry shortly.")
    try:
        version = series_registry.registration_version(workspace)
        doc = series_registry.get(series_id, workspace_id=workspace)
        with _cache_lock:
            cached = _cached
        if (
            cached is not None
            and cached.workspace == workspace
            and cached.series_id == series_id
            and cached.index == index
            and cached.registry_version is version
        ):
            src = series_registry.get(cached.source_id, workspace_id=workspace)
            instance = doc.instances[index]
            _stamp(instance)
            for i in src.instances:
                _stamp(i)
            current, data = cached.revision, cached.data
        else:
            src, instance, current, refs = _resolve(doc, index, workspace)
            data = None
        if revision is not None and revision != current:
            raise HTTPException(409, "SEG revision is stale; reopen the document.")
        if data is None:
            data = _load(doc, src, instance, current, refs)
        yield data
        # Recheck before publication; a replaced file or retired workspace
        # invalidates even an export that already finished encoding.
        _stamp(instance)
        for i in src.instances:
            _stamp(i)
        with series_registry.publication_guard():
            if series_registry.registration_version(workspace) is not version:
                raise HTTPException(
                    409,
                    "Workspace sources changed during SEG processing; reopen the document.",
                )
            with _cache_lock:
                _cached = CachedDocument(
                    workspace, series_id, index, version, current, src.series_id, data
                )
    except (
        ValueError,
        VolumeBuildError,
        AttributeError,
        IndexError,
        KeyError,
        TypeError,
        OSError,
    ) as exc:
        key = getattr(exc.args[0], "key", "") if exc.args else ""
        if key in {
            "seg.wrongSource",
            "seg.wrongPhase",
            "results.ambiguousFrame",
            "results.changedSource",
        }:
            raise HTTPException(
                409,
                "SEG does not match the registered source frames or temporal phase.",
            ) from exc
        if key == "seg.tooLarge":
            raise HTTPException(413, "SEG exceeds the native mask budget.") from exc
        if key == "results.emptySegment":
            raise HTTPException(
                422, "A segment is empty; keep at least one voxel in every segment."
            ) from exc
        raise HTTPException(
            422,
            "Unable to read or export this SEG on the registered native source grid.",
        ) from exc
    finally:
        _jobs.release()


def slice_document(data, k):
    if not 0 <= k < len(data.planes):
        raise HTTPException(422, "Slice index is outside the source volume.")
    frame = data.planes[k]
    loader = DicomLoader()
    header, pixels = loader.read_frame(frame.path, frame.frame_index)
    display = loader.load_dataset(header, None, False, modality_pixels=pixels)
    image = BytesIO()
    Image.fromarray(display.image).save(image, format="PNG")
    segments = []
    count = 0
    for number, record in data.segments.items():
        mask = record["mask"]
        z, y, x = record["mask_offset"]
        runs = []
        if 0 <= k - z < mask.shape[0]:
            for j, row in enumerate(mask[k - z]):
                edges = np.flatnonzero(np.diff(row, prepend=False, append=False))
                count += len(edges) // 2
                if count > MAX_SLICE_RUNS:
                    raise HTTPException(
                        413, "This SEG slice exceeds the row-run response budget."
                    )
                runs.extend(
                    (y + j, x + int(start), x + int(end))
                    for start, end in edges.reshape(-1, 2)
                )
        segments.append({"number": number, "runs": runs})
    return {
        "imagePngBase64": base64.b64encode(image.getvalue()).decode("ascii"),
        "segments": segments,
    }


def export_document(data, payload: SegExport, *, software_version: str):
    shape = data.volume.modality_pixels.shape
    groups = defaultdict(list)
    selected = 0
    for edit in payload.edits:
        if (
            edit.segmentNumber not in data.segments
            or edit.sliceIndex >= shape[0]
            or edit.row >= shape[1]
            or not edit.start < edit.end <= shape[2]
        ):
            raise HTTPException(
                422, "Segment or edit coordinates are outside the source grid."
            )
        selected += edit.end - edit.start
        if selected > MAX_MASK_VOXELS:
            raise HTTPException(413, "SEG edits exceed the voxel budget.")
        groups[edit.segmentNumber].append(
            (edit.sliceIndex, edit.row, edit.start, edit.end, edit.value)
        )
    # Account for all crop expansions before allocating the first edited mask.
    required = sum(
        segmentation_edit_voxels(data.evaluations[record["id"]], groups[number])
        for number, record in data.segments.items()
    )
    if required > MAX_MASK_VOXELS:
        raise HTTPException(413, "Edited mask crops exceed the voxel budget.")
    output = []
    for number, record in data.segments.items():
        evaluation = data.evaluations[record["id"]]
        if runs := groups[number]:
            record, evaluation = apply_mask_runs(
                data.volume, record, evaluation, runs, max_voxels=MAX_MASK_VOXELS
            )
        output.append(SegmentResult(record, evaluation, data.instances))
    dataset, _ = build_segmentation(
        output[0],
        {},
        additional=output[1:],
        product_name="DicomVision",
        software_version=software_version,
        max_voxels=MAX_MASK_VOXELS,
    )
    # highdicom 0.28.2 appends ASCII "0" to odd-length native Pixel Data.
    # PS3.5 sections 6.2 and 8.1 require a NULL byte for OB. Count all frames
    # together because adjacent 1-bit frames may share a byte.
    if (
        dataset.BitsAllocated == 1
        and not dataset.file_meta.TransferSyntaxUID.is_encapsulated
    ):
        samples = dataset.Rows * dataset.Columns * int(dataset.NumberOfFrames)
        packed = (samples + 7) // 8
        pixels = dataset.PixelData
        if packed % 2 and len(pixels) == packed + 1 and pixels[-1] != 0:
            dataset.PixelData = b"".join((memoryview(pixels)[:packed], b"\x00"))
    body = BytesIO()
    dataset.save_as(body, enforce_file_format=True)
    return body.getvalue()
