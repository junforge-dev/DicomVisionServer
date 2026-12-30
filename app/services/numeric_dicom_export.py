"""Structured export from a validated numeric sampling snapshot, never legacy overlays."""
import io

import numpy as np
from fastapi import HTTPException
from pydicom import dcmread, dcmwrite
from pydicom.dataset import Dataset
from pydicom.sequence import Sequence

from app.schemas.view import ViewExportMeasurementOverlayPayload, ViewExportAnnotationOverlayPayload, ViewExportOverlaysPayload
from app.services.dicom_sr_export_service import build_measurement_sr_dicom_bytes, with_volume_evidence
from app.services.dicom_gsps_export_service import build_gsps_dicom_bytes


def export_numeric_dicom(view, frame, snapshot, reference, export_format, *, series=None):
    geometry, metadata = frame.header.geometry, frame.header.metadata
    source_sop = metadata.get("sourceSopInstanceUid")
    ambiguous = getattr(series, "ambiguous_sop_instance_uids", ()) if series is not None else ()
    if source_sop and source_sop in ambiguous:
        raise HTTPException(409, "Cannot export DICOM GSPS/SR for an instance with a duplicate SOPInstanceUID.")
    projection = metadata.get("projection") or {}
    if projection.get("algorithm", "slice") != "slice":
        raise HTTPException(422, "Projection measurements require a derived image reference; export Secondary Capture instead")
    if source_sop and str(getattr(reference, "SOPInstanceUID", "")) != source_sop:
        raise HTTPException(409, "Export reference does not match the current source frame")
    if not source_sop and (geometry.pixel_to_patient is None or not geometry.frame_of_reference_uid):
        raise HTTPException(422, "Resampled SR requires patient geometry and a FrameOfReferenceUID")
    measurements = []
    for item in snapshot.measurements:
        if item.layer not in {layer.key for layer in frame.header.layers}:
            raise HTTPException(422, "Measurement references an unavailable numeric layer")
        pixels = np.asarray(item.pixel_points, dtype=np.float64)
        if source_sop and (np.any(pixels < -.5) or np.any(pixels[:, 0] > geometry.width - .5)
                           or np.any(pixels[:, 1] > geometry.height - .5)):
            raise HTTPException(422, "Measurement extends beyond the source image; export Secondary Capture instead")
        patient = None
        if not source_sop:
            points = np.column_stack([pixels, np.zeros(len(pixels)), np.ones(len(pixels))])
            patient = (points @ np.asarray(geometry.pixel_to_patient).T)[:, :3].tolist()
        measurements.append(ViewExportMeasurementOverlayPayload(
            measurementId=item.measurement_id, toolType=item.tool_type, points=[], labelLines=item.label_lines,
            graphicPoints=(pixels + .5).tolist() if source_sop else None,
            patientPoints=patient, frameOfReferenceUid=geometry.frame_of_reference_uid, quantities=item.quantities))
    overlays = ViewExportOverlaysPayload(measurements=measurements)
    if export_format == "dicom-sr":
        content = build_measurement_sr_dicom_bytes(view, overlays, reference)
        return with_volume_evidence(content, series) if not source_sop and series is not None else content
    if not source_sop or len(frame.header.layers) != 1 or frame.header.layers[0].channels != 1:
        raise HTTPException(422, "GSPS requires an original grayscale frame; use Secondary Capture for MPR, fusion or RGB")
    for annotation in snapshot.annotations:
        pixels = np.asarray(annotation.pixel_points)
        if np.any(pixels < -.5) or np.any(pixels[:, 0] > geometry.width - .5) or np.any(pixels[:, 1] > geometry.height - .5):
            raise HTTPException(422, "Annotation extends beyond the source image; export Secondary Capture instead")
        overlays.annotations.append(ViewExportAnnotationOverlayPayload(
            annotationId=annotation.annotation_id, toolType=annotation.tool_type, points=[],
            graphicPoints=(pixels + .5).tolist(), text=annotation.text, color=annotation.color, size=annotation.size))
    if snapshot.display is None:
        raise HTTPException(422, "GSPS requires the current client display state")
    display = snapshot.display
    layer = display.layers.get(frame.header.layers[0].key)
    if layer is None or layer.preset != "bw":
        raise HTTPException(422, "Grayscale GSPS cannot represent pseudocolor; use Secondary Capture")
    transform = display.transform
    quarter_turns = round(transform.rotation / 90)
    if abs(transform.rotation - quarter_turns * 90) > 1e-6:
        raise HTTPException(422, "GSPS supports rotations in multiples of 90 degrees; use Secondary Capture")
    view.view_type = "Stack"
    use_lut = layer.window_function == "LUT"
    if use_lut and (not metadata.get("voiLut") or layer.scale != 1 or layer.offset != 0):
        raise HTTPException(422, "The source VOI LUT is unavailable for this display")
    dataset = dcmread(io.BytesIO(build_gsps_dicom_bytes(view, overlays, reference, use_source_voi=use_lut)))
    # DICOM applies horizontal flip after rotation, unlike the client affine.
    rotation = (quarter_turns * 90 + (180 if transform.flip_y else 0)) % 360
    flip = transform.flip_x != transform.flip_y
    if flip:
        rotation = (-rotation) % 360
    dataset.ImageRotation = rotation
    dataset.ImageHorizontalFlip = "Y" if flip else "N"
    dataset.PresentationLUTShape = "INVERSE" if layer.invert else "IDENTITY"
    if not use_lut:
        voi = Dataset()
        voi.WindowWidth = layer.width / layer.scale
        voi.WindowCenter = (layer.center - layer.offset) / layer.scale
        voi.VOILUTFunction = layer.window_function
        voi.ReferencedImageSequence = dataset.ReferencedSeriesSequence[0].ReferencedImageSequence
        dataset.SoftcopyVOILUTSequence = Sequence([voi])
        for attr in ("RescaleSlope", "RescaleIntercept", "RescaleType", "ModalityLUTSequence"):
            if hasattr(reference, attr):
                setattr(dataset, attr, getattr(reference, attr))
    if snapshot.screen_to_pixel is None:
        raise HTTPException(422, "GSPS requires the display-to-slice transform")
    a, b, c, d, e, f = snapshot.screen_to_pixel
    corners = np.array([[e, f], [a * snapshot.width + e, b * snapshot.width + f],
                        [c * snapshot.height + e, d * snapshot.height + f],
                        [a * snapshot.width + c * snapshot.height + e, b * snapshot.width + d * snapshot.height + f]])
    area = dataset.DisplayedAreaSelectionSequence[0]
    # Address the screen TL/BR in the original image, including reversed axes.
    increasing = corners[-1] > corners[0]
    area.DisplayedAreaTopLeftHandCorner = np.where(increasing,
        np.floor(corners[0] + .5 + 1e-8) + 1, np.ceil(corners[0] + .5 - 1e-8)).astype(int).tolist()
    area.DisplayedAreaBottomRightHandCorner = np.where(increasing,
        np.ceil(corners[-1] + .5 - 1e-8), np.floor(corners[-1] + .5 + 1e-8) + 1).astype(int).tolist()
    if geometry.spacing:
        area.PresentationPixelSpacing = [geometry.spacing[1], geometry.spacing[0]]
    else:
        area.PresentationPixelAspectRatio = [1, 1]
    output = io.BytesIO()
    dcmwrite(output, dataset, enforce_file_format=True)
    return output.getvalue()
