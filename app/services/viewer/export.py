from __future__ import annotations

"""Viewer exports and registration artifacts."""

from copy import deepcopy
from dataclasses import replace
from tempfile import TemporaryDirectory

from app.services.viewer.shared import *  # noqa: F403
from app.services.view_reanchor import copy_display_view
from app.core.source_file import FileStamp
from app.services.drawing_source import checked_export_drawings
from app.schemas.view import ExpectedFusionPetDisplay, ExpectedFusionRegistration, NumericViewExportSnapshot, PngGuides
from app.services.measurement_geometry import freeform_pixel_boundary
from app.services.legacy_export_frames import FrameOverlays
from app.services.mpr_projection import label_png
from app.services.remote_structured import measurement_quantities, original_image_overlays
from app.services.dicom_sr_export_service import with_volume_evidence
from app.services.series_references import fusion_source_fingerprint
from app.services.fusion_registration_grid import RegistrationGrid, invalid_grid, registration_grid, require_export_frame
from app.services.bitmap_export_layout import draw_corners, guide_labels, guide_marks
from app.services.bitmap_overlay_fonts import BitmapOverlayFonts
from app.services.png_export_size import qt_fit_square, resize_composed_png
from threading import BoundedSemaphore
from app.core.patient_identity import is_linkable_uid


# One 8192-square RGB Pillow image alone can occupy 256 MiB.
_LARGE_PNG_RESIZE = BoundedSemaphore(1)
_CANVAS_PIXEL_BUDGET = 16 * 1024 * 1024


def _require_mpr_report_frame(series: SeriesRecord, sampled_uid: str | None) -> None:
    # The reconstructed plane may contain samples from any instance, not just the reference slice.
    frames = {instance.frame_of_reference_uid for instance in series.instances}
    if not frames or not all(map(is_linkable_uid, frames)):
        raise HTTPException(422, "MPR SR requires a valid FrameOfReferenceUID on every source slice.")
    if len(frames) != 1:
        raise HTTPException(422, "MPR SR cannot combine source slices with different FrameOfReferenceUID values.")
    if sampled_uid not in frames:
        raise HTTPException(422, "MPR SR sampling geometry does not match the registered FrameOfReferenceUID.")


def _fusion_report_error() -> HTTPException:
    return HTTPException(422, detail={
        "code": "fusion-sr-requires-derived-reference",
        "message": "PET/CT fusion measurements require a derived image reference. Export DICOM Secondary Capture instead.",
    })


class ViewerExportMixin:
    def export_view_by_id(
        self,
        view_id: str,
        export_format: str,
        *,
        overlays: ViewExportOverlaysPayload | None = None,
        workspace_id: str | None = None,
        client_snapshot: NumericViewExportSnapshot | None = None,
        export_frame_token: str | None = None,
        expected_frame_id: str | None = None,
        png_long_edge: int | None = None,
        png_guides: PngGuides | None = None,
    ) -> ExportedFileResult:
        if expected_frame_id is not None and (client_snapshot is not None or export_frame_token is not None):
            raise HTTPException(422, "expectedFrameId is only valid for a live export")
        if png_guides is not None:
            if export_format != "png" or (client_snapshot is None and export_frame_token is None):
                raise HTTPException(422, "PNG guides require a captured bitmap")
            if export_frame_token is not None:
                if png_guides.frame_token != export_frame_token:
                    raise HTTPException(409, "PNG guides do not match the frozen still")
            elif png_guides.frame_token is not None and png_guides.frame_token != client_snapshot.frame_id:
                raise HTTPException(409, "PNG guides do not match the numeric snapshot")
        if png_long_edge is not None and (
            export_format != "png" or type(png_long_edge) is not int or not 512 <= png_long_edge <= 8192
        ):
            raise HTTPException(422, "pngLongEdge requires a PNG export and an integer from 512 to 8192")
        if export_frame_token is not None:
            if client_snapshot is not None or export_format != "png":
                raise HTTPException(422, "exportFrameToken is only valid for legacy PNG export")
            frame, view_type = compat.view_registry.get_export_frame(view_id, workspace_id, export_frame_token)
            selected = None
            if overlays and (overlays.measurements or overlays.annotations or overlays.corner_info):
                selected = FrameOverlays.model_validate_json(frame.overlay_json).select(overlays, export_frame_token)
            data = self._rendered_png(frame.image_bytes, frame.image_format, png_long_edge, selected,
                                      selected.measurements if selected else (), png_guides=png_guides)
            headers = {"Cache-Control": "no-store"}
            if png_guides is not None:
                headers["X-DicomVision-Png-Guides"] = "1"
            return ExportedFileResult(label_png(data, frame.slab), f"{view_id}-{view_type.lower()}.png", "image/png",
                                      extra_headers=headers)
        if client_snapshot is not None:
            return self._export_numeric_snapshot(view_id, export_format, client_snapshot, overlays, workspace_id,
                                                 png_long_edge, png_guides)
        view = compat.view_registry.get(view_id, workspace_id=workspace_id)
        sources = ()
        if export_format != "png" or expected_frame_id is not None:
            view = copy_display_view(view)
            sources = self._dicom_export_sources(view)
        elif self._is_mpr_view_type(view.view_type):
            # A concurrent projection change must not relabel an unbound PNG.
            view = copy_display_view(view)
        if expected_frame_id is not None:
            self._check_presented_frame(expected_frame_id, self._build_remote_frame_identity(view, sources[0])[0])
        if overlays and (overlays.measurements or overlays.annotations):
            view = checked_export_drawings(self, view, sources[0] if sources else None, overlays)

        # A checked export uses a private snapshot. Keep registry locks out of rendering.
        exported = self._export_live_view(view, sources, export_format, overlays, png_long_edge, expected_frame_id)
        if expected_frame_id is None:
            return exported
        if export_format == "png":
            reference = self._get_export_reference_dataset(view)
            self._check_dicom_export_sources(sources, reference, view.view_type, structured=False)
        current = compat.view_registry.get(view_id, workspace_id=workspace_id)
        active_sources = self._dicom_export_sources(current)
        if len(active_sources) != len(sources) or any(a is not b for a, b in zip(sources, active_sources)):
            raise HTTPException(409, "Export source was replaced; reopen the current frame.")
        frame_id, _ = self._build_remote_frame_identity(current, active_sources[0])
        self._check_presented_frame(expected_frame_id, frame_id)
        headers = {**(exported.extra_headers or {}), "Cache-Control": "no-store",
                   "X-DicomVision-Export-Frame-Id": frame_id}
        return replace(exported, extra_headers=headers)

    @staticmethod
    def _check_presented_frame(expected: str, actual: str | None) -> None:
        if not actual or actual != expected:
            raise HTTPException(409, "Displayed frame changed; wait for the current image and retry.")

    def _export_live_view(
        self, view: ViewRecord, sources: tuple[SeriesRecord, ...], export_format: str,
        overlays: ViewExportOverlaysPayload | None, png_long_edge: int | None, expected_frame_id: str | None,
    ) -> ExportedFileResult:
        safe_view_type = str(view.view_type or "view").lower()
        if export_format == "dicom-sr" and self._is_fusion_view_type(view.view_type):
            # Canvas coordinates are not evidence for an individual source SOP.
            raise _fusion_report_error()
        if export_format == "dicom-sr" and (
            self._is_3d_view_type(view.view_type)
            or (self._is_mpr_view_type(view.view_type) and (
                view.mpr_mip.enabled or not overlays or not overlays.measurements
                or any(item.tool_type != "freeform" for item in overlays.measurements)
            ))
        ):
            raise HTTPException(422, detail={
                "code": "sr-requires-derived-reference",
                "message": "This reconstruction requires a derived image reference. Export DICOM Secondary Capture instead.",
            })
        if export_format in {"dicom-sr", "dicom-gsps"}:
            reference_dataset = self._get_export_reference_dataset(view)
            self._check_dicom_export_sources(sources, reference_dataset, view.view_type)
            overlays = self._resolve_freeform_dicom_overlays(view, overlays, reference_dataset, export_format)
            if view.view_type in {"Stack", "PET"}:
                overlays = original_image_overlays(self, view, overlays, reference_dataset, export_format)
        if export_format == "dicom-sr":
            dicom_sr_bytes = build_measurement_sr_dicom_bytes(view, overlays, reference_dataset)
            if self._is_mpr_view_type(view.view_type):
                # Use the view's phase record, never its unsplit 4D parent series.
                dicom_sr_bytes = with_volume_evidence(dicom_sr_bytes, sources[0])
            self._check_dicom_export_sources(sources, reference_dataset, view.view_type)
            return ExportedFileResult(
                file_bytes=dicom_sr_bytes,
                file_name=f"{view.view_id}-{safe_view_type}-measurements-sr.dcm",
                media_type="application/dicom",
            )

        if export_format == "dicom-gsps":
            gsps_bytes = build_gsps_dicom_bytes(view, overlays, reference_dataset)
            self._check_dicom_export_sources(sources, reference_dataset, view.view_type)
            return ExportedFileResult(
                file_bytes=gsps_bytes,
                file_name=f"{view.view_id}-{safe_view_type}-presentation-state.dcm",
                media_type="application/dicom",
            )

        if export_format not in {"png", "dicom"}:
            raise HTTPException(status_code=400, detail="Unsupported export format")
        rendered = self._render_by_view_type(view, image_format="png", fast_preview=False)
        if expected_frame_id is not None:
            self._check_presented_frame(expected_frame_id, rendered.meta.frame_id)
        if export_format == "png":
            try:
                rendered_bytes = self._rendered_png(rendered.export_image_bytes, "png", png_long_edge,
                                                    overlays, rendered.meta.measurements)
            except HTTPException:
                raise
            except Exception as exc:  # pragma: no cover - defensive
                raise HTTPException(status_code=500, detail="Failed to render export PNG") from exc
            return ExportedFileResult(
                file_bytes=label_png(rendered_bytes, self._capture_slab(view)),
                file_name=f"{view.view_id}-{safe_view_type}.png",
                media_type="image/png",
            )

        try:
            image = Image.open(io.BytesIO(rendered.export_image_bytes)).convert("RGB")
        except Exception as exc:  # pragma: no cover - defensive
            raise HTTPException(status_code=500, detail="Failed to decode rendered image for DICOM export") from exc

        if overlays and (overlays.annotations or overlays.measurements or overlays.corner_info):
            image = self._apply_export_overlays(image, overlays, frame_measurements=rendered.meta.measurements)

        dicom_bytes = self._encode_registered_secondary_capture(view, image, sources)
        return ExportedFileResult(
            file_bytes=dicom_bytes,
            file_name=f"{view.view_id}-{safe_view_type}.dcm",
            media_type="application/dicom",
        )

    def _rendered_png(self, data, image_format, long_edge, overlays, frame_measurements, *, png_guides=None):
        draw = overlays and (overlays.annotations or overlays.measurements or overlays.corner_info)
        draw_guides = png_guides and (png_guides.directions or png_guides.scale)
        original = data if image_format == "png" and not draw and not draw_guides else None
        if original is not None and long_edge is None:
            return original
        with Image.open(io.BytesIO(data)) as source:
            return self._encode_final_png(source, long_edge, original, overlays=overlays if draw else None,
                                          frame_measurements=frame_measurements, png_guides=png_guides)

    def _encode_final_png(self, image: Image.Image, long_edge: int | None, original: bytes | None = None,
                          *, overlays=None, snapshot=None, frame_measurements=(), png_guides=None) -> bytes:
        size = qt_fit_square(image.size, long_edge) if long_edge is not None else image.size
        resizing = size != image.size
        large = resizing and max(image.width * image.height, size[0] * size[1]) > _CANVAS_PIXEL_BUDGET
        if large and not _LARGE_PNG_RESIZE.acquire(blocking=False):
            raise HTTPException(503, "Another large PNG is being resized; retry shortly", headers={"Retry-After": "1"})
        try:
            if overlays and (overlays.measurements or overlays.annotations or overlays.corner_info):
                options = {"frame_measurements": frame_measurements} if snapshot is None else {"snapshot": snapshot}
                if png_guides is not None:
                    options["png_guides"] = png_guides
                image = self._apply_export_overlays(image, overlays, **options)
            if png_guides and (png_guides.directions or png_guides.scale):
                image = self._draw_png_guides(image, png_guides)
            if not resizing:
                return original if original is not None else self._encode_image(image, "png", fast_preview=False)
            with resize_composed_png(image, size) as scaled:
                return self._encode_image(scaled, "png", fast_preview=False)
        finally:
            if large:
                _LARGE_PNG_RESIZE.release()

    @staticmethod
    def _draw_png_guides(image: Image.Image, guides: PngGuides) -> Image.Image:
        canvas = image.convert("RGBA" if "A" in image.getbands() or "transparency" in image.info else "RGB")
        width, height = canvas.size
        draw = ImageDraw.Draw(canvas)

        def outline_for(color: str) -> str:
            red, green, blue = bytes.fromhex(color[1:])
            return "white" if 299 * red + 587 * green + 114 * blue < 96000 else "black"

        marks = list(guide_marks(guides, width, height))
        for _, outline, color in marks:
            draw.rectangle(outline, fill=outline_for(color))
        # Draw all strokes last so a tick's outline never erases the baseline.
        for rect, _, color in marks:
            draw.rectangle(rect, fill=color)
        for label, font, stroke, point in guide_labels(guides, width, height):
            draw.text(point, label.text, font=font, fill=label.color, stroke_width=stroke,
                      stroke_fill=outline_for(label.color))
        return canvas

    def _resolve_freeform_dicom_overlays(self, view, overlays, reference, export_format):
        if not overlays or not any(m.tool_type == "freeform" for m in overlays.measurements):
            return overlays
        plane = None
        if self._is_mpr_view_type(view.view_type):
            from app.services.slice_service import plane_matrix, source_patient_transform
            if export_format != "dicom-sr" or view.mpr_mip.enabled or any(
                m.tool_type != "freeform" for m in overlays.measurements
            ):
                raise HTTPException(422, "Use Secondary Capture for MPR projection, mixed legacy geometry or GSPS.")
            series = compat.series_registry.get(view.series_id)
            frame_uid = getattr(reference,"FrameOfReferenceUID",None)
            _require_mpr_report_frame(series, frame_uid)
            if self._get_series_patient_transform(series) is None:
                raise HTTPException(422, "MPR SR requires valid patient geometry and FrameOfReferenceUID.")
            plane = self._resolve_mpr_measurement_plane_pose(view)
            affine = source_patient_transform(self,view,plane) @ plane_matrix(plane)
        elif view.view_type not in {"Stack","PET"} or int(getattr(reference,"NumberOfFrames",1)) != 1:
            raise HTTPException(422, "Legacy freeform DICOM export requires an original single-frame slice; use Secondary Capture.")
        pixels, spacing, context = self._resolve_measurement_source_context(view)
        if export_format == "dicom-gsps" and pixels.ndim != 2:
            raise HTTPException(422, "GSPS requires an original grayscale frame; use Secondary Capture.")
        if plane is None and (not context.sop_instance_uid or context.sop_instance_uid != getattr(reference,"SOPInstanceUID",None)):
            raise HTTPException(409, "Freeform ROI source frame has changed")
        records = {m.measurement_id:m for m in view.measurements if m.tool_type == "freeform"}
        unit = self._resolve_measurement_intensity_unit(view)
        resolved = []
        for item in overlays.measurements:
            if item.tool_type != "freeform":
                resolved.append(item)
                continue
            record = records.get(item.measurement_id)
            if not record or (record.scope != "series" and record.slice_context != context):
                raise HTTPException(409, "Freeform ROI is not on the exported slice")
            if plane is not None and not record.world_points:
                raise HTTPException(422, "No patient-space controls for this MPR ROI.")
            points = record.points if plane is None else self._project_mpr_measurement_points(view,record.world_points,plane)
            outline = freeform_pixel_boundary(tuple((p.x,p.y) for p in points),record.freeform_mode)
            if not outline:
                raise HTTPException(422, "Invalid freeform boundary")
            closed = np.array((*outline,outline[0]))
            if plane is None:
                if np.any(closed < -.5) or np.any(closed > (np.array(pixels.shape[:2][::-1])-.5)):
                    raise HTTPException(422,"ROI extends beyond the source image; use Secondary Capture.")
                coordinates = {"graphic_points":(closed+.5).tolist(), "patient_points":None}
            else:
                patient = closed @ affine[:3,:2].T + affine[:3,3]
                coordinates = {"patient_points":patient.tolist(), "graphic_points":None, "frame_of_reference_uid":frame_uid}
            metrics, labels = build_measurement_metrics("freeform",points,pixels,spacing,
                                                       intensity_unit=unit,freeform_mode=record.freeform_mode)
            quantities = measurement_quantities(metrics, unit, "freeform")
            resolved.append(item.model_copy(update={
                **coordinates,"quantities":quantities,"label_lines":list(labels)
            }))
        return overlays.model_copy(update={"measurements":resolved})

    def _dicom_export_sources(self, view):
        registry = compat.series_registry
        ids = [view.series_id]
        if self._is_fusion_view_type(view.view_type) and view.secondary_series_id:
            ids.append(view.secondary_series_id)
        with registry.publication_guard():
            return tuple(registry.get(series_id, workspace_id=view.workspace_id)
                         for series_id in ids)

    def _check_dicom_export_sources(self, sources, reference, view_type, *, structured=True):
        registry = compat.series_registry
        sop = str(getattr(reference, "SOPInstanceUID", "") or "")
        for series in sources:
            instances = series.instances
            if view_type in {"Stack", "PET"} and sop:
                instances = [i for i in instances if i.sop_instance_uid == sop]
                if not instances and any(i.registered_stamp for i in series.instances):
                    raise HTTPException(409, "Export reference differs from the registered source.")
            if (reference is not None and any(i.registered_stamp for i in instances)
                    and not series.matches_source_patient(reference)):
                raise HTTPException(409, "Export patient identity differs from the registered source.")
            if structured and any(i.registered_stamp for i in instances):
                if not all(is_linkable_uid(getattr(reference, key, None)) for key in (
                    "StudyInstanceUID", "SeriesInstanceUID", "SOPClassUID", "SOPInstanceUID",
                )):
                    raise HTTPException(422, "DICOM GSPS/SR requires valid study, series and instance identifiers.")
            try:
                current_files = all(i.registered_stamp is None or FileStamp.from_path(i.path) == i.registered_stamp
                                    for i in instances)
            except OSError:
                current_files = False
            if not current_files:
                raise HTTPException(409, "Export source file changed; reload the series.")
        with registry.publication_guard():
            for series in sources:
                try:
                    current = registry.get(series.series_id, workspace_id=series.workspace_id)
                except HTTPException as exc:
                    if exc.status_code != 404:
                        raise
                    current = None
                if current is not series:
                    raise HTTPException(409, "Export source was removed or replaced; reopen the current frame.")
                if not structured:
                    continue
                if len(sources) > 1 and series.ambiguous_sop_instance_uids:
                    raise HTTPException(409, "Cannot export DICOM GSPS/SR with ambiguous fusion sources.")
                self._require_unambiguous_reference_sop(series, reference, view_type=view_type)

    def _encode_registered_secondary_capture(self, view, image, sources):
        reference = self._get_export_reference_dataset(view)
        self._check_dicom_export_sources(sources, reference, view.view_type, structured=False)
        data = self._build_secondary_capture_dicom_bytes(view, image, reference)
        self._check_dicom_export_sources(sources, reference, view.view_type, structured=False)
        return data

    @staticmethod
    def _require_unambiguous_reference_sop(series: SeriesRecord, reference_dataset: Dataset | None, *, view_type: str) -> None:
        ambiguous = getattr(series, "ambiguous_sop_instance_uids", ())
        if not ambiguous:
            return
        if view_type in {"MPR", "AX", "COR", "SAG"}:
            raise HTTPException(
                409,
                "Cannot export DICOM GSPS/SR because source slices contain duplicate SOPInstanceUID values.",
            )
        sop_uid = str(getattr(reference_dataset, "SOPInstanceUID", "") or "").strip()
        if sop_uid and sop_uid in ambiguous:
            raise HTTPException(
                409,
                "Cannot export DICOM GSPS/SR for an instance with a duplicate SOPInstanceUID.",
            )

    def _export_numeric_snapshot(self, view_id, export_format, snapshot, overlays, workspace_id,
                                 png_long_edge=None, png_guides=None):
        import base64
        import binascii
        from app.schemas.slice import SliceRequest
        from app.services.slice_service import sample_view

        if export_format not in {"png", "dicom", "dicom-sr", "dicom-gsps"}:
            raise HTTPException(422, "Unsupported numeric export format")
        view = self.snapshot_view_by_id_for_render(view_id, workspace_id=workspace_id)
        if self._is_mpr_view_type(view.view_type) and snapshot.expected_mpr_revision is None:
            raise HTTPException(422, "Numeric MPR export requires the sampling revision")
        structured = export_format in {"dicom-sr", "dicom-gsps"}
        if export_format != "png":
            sources = self._dicom_export_sources(view)
        frame = sample_view(self, view, SliceRequest(
            viewId=view_id, sliceIndex=snapshot.slice_index,
            expectedMprRevision=snapshot.expected_mpr_revision,
        ))
        if frame.header.frame_id != snapshot.frame_id or frame.header.data_version != snapshot.data_version:
            raise HTTPException(409, "Export source has changed; wait for the current slice and retry")
        if structured:
            from app.services.numeric_dicom_export import export_numeric_dicom
            if not snapshot.measurements and (export_format == "dicom-sr" or not snapshot.annotations):
                raise HTTPException(422, "No current numeric measurements available for structured export")
            series = sources[0]
            if export_format == "dicom-sr" and self._is_mpr_view_type(view.view_type):
                _require_mpr_report_frame(series, frame.header.geometry.frame_of_reference_uid)
            if export_format == "dicom-sr" and self._is_fusion_view_type(view.view_type):
                if not frame.header.metadata.get("supportsSourceGeometryExport"):
                    raise _fusion_report_error()
                # SCOORD3D describes a plane in one patient frame. For a registered
                # PET plane, even an equal CT index is not a PET source reference.
                series = sources[1] if frame.header.layers[0].key == "pet" else sources[0]
                _require_mpr_report_frame(series, frame.header.geometry.frame_of_reference_uid)
                _, cached = self._get_reference_instance_and_cache(series)
                reference = cached.dataset if cached is not None else None
                if (reference is None or getattr(reference, "FrameOfReferenceUID", None)
                        != frame.header.geometry.frame_of_reference_uid):
                    raise _fusion_report_error()
            else:
                reference = self._get_export_reference_dataset(view)
            self._check_dicom_export_sources(sources, reference, view.view_type)
            content = export_numeric_dicom(view, frame, snapshot, reference, export_format, series=series)
            self._check_dicom_export_sources(sources, reference, view.view_type)
            return ExportedFileResult(file_bytes=content, file_name=f"{view_id}-{export_format}.dcm", media_type="application/dicom")
        if snapshot.width * snapshot.height > _CANVAS_PIXEL_BUDGET:
            raise HTTPException(422, "Export canvas exceeds the pixel budget")
        try:
            if snapshot.image_png is None:
                raise ValueError("Bitmap export requires imagePng")
            data = base64.b64decode(snapshot.image_png, validate=True)
            with Image.open(io.BytesIO(data)) as source:
                if source.format != "PNG" or source.size != (snapshot.width, snapshot.height):
                    raise ValueError("Snapshot dimensions or format do not match")
                image = source.convert("RGB")
        except (ValueError, OSError, binascii.Error) as exc:
            raise HTTPException(422, "Invalid numeric export bitmap") from exc
        view.width, view.height = image.size
        if export_format == "png":
            encoded = self._encode_final_png(image, png_long_edge, overlays=overlays,
                                             snapshot=snapshot, png_guides=png_guides)
            return ExportedFileResult(file_bytes=label_png(encoded, self._capture_slab(view)),
                                      file_name=f"{view_id}-slice.png", media_type="image/png",
                                      extra_headers={"X-DicomVision-Png-Guides": "1"} if png_guides is not None else None)
        if overlays:
            image = self._apply_export_overlays(image, overlays, snapshot=snapshot)
        return ExportedFileResult(file_bytes=self._encode_registered_secondary_capture(view, image, sources),
                                  file_name=f"{view_id}-slice.dcm", media_type="application/dicom")

    def export_fusion_registration(
        self,
        payload: FusionRegistrationExportRequest,
        *,
        workspace_id: str | None = None,
    ) -> FusionRegistrationExportResponse:
        context = self._build_fusion_registration_export_context(
            payload.view_id, payload.series_description, workspace_id=workspace_id,
            expected=payload.expected_registration,
            expected_display=payload.expected_pet_display,
            local_display=payload.displayed_pet_settings,
            require_dicom_grid=payload.mode == "newDicom",
        )
        grid = self._require_fusion_export_mode(payload.mode, context, confirmed=payload.expected_registration is not None)
        # Validate full coverage and finish resampling before creating a destination directory.
        datasets = self._build_fusion_registration_dicom_datasets(grid=grid, context=context) if grid else None
        directory = self._resolve_fusion_registration_output_directory(payload.output_directory)
        is_br = datasets is None
        try:
            # Stage beside the destination so publication is one rename, even for a DICOM series.
            with TemporaryDirectory(prefix=".dv-fusion-", dir=directory) as temp:
                if is_br:
                    staged = self._write_fusion_registration_sidecar(
                        Path(temp), group=context.group, ct_series=context.ct_series,
                        pet_series=context.pet_series, pet_display=context.pet_display,
                        series_description=context.series_description,
                    )
                    count = 1
                else:
                    staged, count = self._write_fusion_registration_dicom_series(
                        Path(temp), datasets=datasets, series_description=context.series_description,
                    )
                with self._commit_fusion_registration(
                    context.view, context.registered_group, context.ct_series, context.pet_series,
                ) as live:
                    unique = self._resolve_unique_path if is_br else self._resolve_unique_directory
                    target = unique(directory / staged.name)
                    staged.rename(target)
                    compat.view_group_registry.save_fusion_registration(live, captured=context.group.fusion_registration)
        except OSError as exc:
            raise HTTPException(400, "Unable to publish fusion registration. Check the destination.") from exc
        return FusionRegistrationExportResponse(
            mode=payload.mode,
            directoryPath=str(directory if is_br else target),
            filePath=str(target) if is_br else None,
            fileCount=count,
            seriesDescription=context.series_description,
            petUnit=context.pet_display.unit,
            petUnitLabel=context.pet_display.unit_label,
        )

    @staticmethod
    def _require_fusion_export_mode(
        mode: str, context: FusionRegistrationExportContext, *, confirmed: bool,
    ) -> RegistrationGrid | None:
        if mode == "br":
            return None
        if mode != "newDicom":
            raise HTTPException(status_code=400, detail="Unsupported fusion registration export mode")
        if context.pet_display.unit != PET_UNIT_SOURCE:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Quantitative DICOM export is currently limited to the original PET Source unit. "
                    "Use a screenshot/Secondary Capture export or switch to Source before exporting."
                ),
            )
        return registration_grid(context, confirmed=confirmed)

    def _finish_fusion_artifact(
        self, context: FusionRegistrationExportContext, result: ExportedFileResult,
    ) -> ExportedFileResult:
        with self._commit_fusion_registration(
            context.view, context.registered_group, context.ct_series, context.pet_series,
        ) as live:
            compat.view_group_registry.save_fusion_registration(live, captured=context.group.fusion_registration)
        return result

    def export_fusion_registration_artifact(
        self,
        payload: FusionRegistrationArtifactExportRequest,
        *,
        workspace_id: str | None = None,
    ) -> ExportedFileResult:
        context = self._build_fusion_registration_export_context(
            payload.view_id,
            payload.series_description,
            workspace_id=workspace_id,
            expected=payload.expected_registration,
            expected_display=payload.expected_pet_display,
            local_display=payload.displayed_pet_settings,
            require_dicom_grid=payload.mode == "newDicom",
        )
        grid = self._require_fusion_export_mode(payload.mode, context, confirmed=payload.expected_registration is not None)
        if payload.mode == "br":
            file_name = f"{self._safe_fusion_file_name_part(context.series_description)}.br"
            sidecar_payload = self._build_fusion_registration_sidecar_payload(
                group=context.group,
                ct_series=context.ct_series,
                pet_series=context.pet_series,
                pet_display=context.pet_display,
                series_description=context.series_description,
            )
            return self._finish_fusion_artifact(context, ExportedFileResult(
                file_bytes=json.dumps(sidecar_payload, ensure_ascii=False, indent=2).encode("utf-8"),
                file_name=file_name,
                media_type="application/json",
                extra_headers={
                    "x-dicomvision-artifact-kind": "br",
                    "x-dicomvision-file-count": "1",
                },
            ))

        series_folder = self._safe_fusion_file_name_part(context.series_description)
        assert grid is not None
        datasets = self._build_fusion_registration_dicom_datasets(grid=grid, context=context)
        archive = io.BytesIO()
        try:
            with zipfile.ZipFile(archive, mode="w", compression=zipfile.ZIP_DEFLATED) as zip_file:
                for index, dataset in enumerate(datasets, start=1):
                    buffer = io.BytesIO()
                    dcmwrite(buffer, dataset, write_like_original=False)
                    zip_file.writestr(f"{series_folder}/IM{index:06d}.dcm", buffer.getvalue())
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Failed to package DICOM export artifact.") from exc

        return self._finish_fusion_artifact(context, ExportedFileResult(
            file_bytes=archive.getvalue(),
            file_name=f"{series_folder}.zip",
            media_type="application/zip",
            extra_headers={
                "x-dicomvision-artifact-kind": "zip",
                "x-dicomvision-file-count": str(len(datasets)),
            },
        ))

    def _build_fusion_registration_export_context(
        self,
        view_id: str,
        series_description: str | None,
        *,
        workspace_id: str | None = None,
        expected: ExpectedFusionRegistration | None = None,
        expected_display: ExpectedFusionPetDisplay | None = None,
        local_display: ExpectedFusionPetDisplay | None = None,
        require_dicom_grid: bool = False,
    ) -> FusionRegistrationExportContext:
        view = compat.view_registry.get(view_id, workspace_id=workspace_id)
        if not self._is_fusion_view_type(view.view_type):
            raise HTTPException(status_code=400, detail="viewId does not refer to a PET/CT fusion view")

        live, ct_series, pet_series = self._resolve_fusion_group_series(view)
        group = self._registration_snapshot(live)
        self._require_registration_pose(group, expected)
        fusion_source_fingerprint(ct_series)
        fusion_source_fingerprint(pet_series)
        if require_dicom_grid:
            require_export_frame(ct_series)
            require_export_frame(pet_series)
        resolved_description = self._resolve_fusion_registration_series_description(
            series_description,
            pet_series,
        )
        ct_volume = self._get_series_volume(ct_series)
        pet_volume = self._get_series_volume(pet_series)
        ct_geometry = self._get_series_volume_geometry(ct_series, ct_volume.shape)
        pet_geometry = self._get_series_volume_geometry(pet_series, pet_volume.shape)
        pet_display = self._build_fusion_pet_display_volume(pet_series, pet_volume, group.fusion_pet_unit)
        if expected_display is not None:
            window = group.fusion_pet_window
            if pet_display.unit != expected_display.pet_unit or not all(
                actual is not None and abs(actual - wanted) <= 1e-7 for actual, wanted in (
                    (self._resolve_window_min(window.window_width, window.window_center), expected_display.pet_window_min),
                    (self._resolve_window_max(window.window_width, window.window_center), expected_display.pet_window_max),
                )
            ):
                raise HTTPException(409, "PET display changed. Reopen the fusion view and review registration.")
        # Numeric viewports can adjust the displayed PET transfer function without
        # updating the server. Keep the original snapshot for the final commit.
        registered_group = group
        if local_display is not None:
            if expected_display is None:
                raise HTTPException(422, "Local PET settings require the original PET display.")
            low, high = local_display.pet_window_min, local_display.pet_window_max
            width = high - low
            center = low + width / 2
            if not np.isfinite(width) or not np.isfinite(center) or width < 1e-6:
                raise HTTPException(422, "Invalid local PET window.")
            if local_display.pet_unit != pet_display.unit:
                pet_display = self._build_fusion_pet_display_volume(pet_series, pet_volume, local_display.pet_unit)
                if pet_display.unit != local_display.pet_unit:
                    raise HTTPException(422, "The requested PET unit is not available.")
            window = replace(group.fusion_pet_window, window_width=width, window_center=center)
            group = replace(group, fusion_pet_unit=pet_display.unit, fusion_pet_window=window)
        return FusionRegistrationExportContext(
            view=view,
            registered_group=registered_group,
            group=group,
            ct_series=ct_series,
            pet_series=pet_series,
            ct_volume=ct_volume,
            pet_volume=pet_volume,
            ct_geometry=ct_geometry,
            pet_geometry=pet_geometry,
            pet_display=pet_display,
            series_description=resolved_description,
        )

    @staticmethod
    def _resolve_fusion_registration_output_directory(value: str) -> Path:
        text = str(value or "").strip()
        if not text:
            raise HTTPException(status_code=400, detail="outputDirectory is required")
        directory = Path(text).expanduser().resolve()
        if directory.exists() and not directory.is_dir():
            raise HTTPException(status_code=400, detail="outputDirectory must be a directory")
        try:
            directory.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Failed to create output directory.") from exc
        return directory

    @classmethod
    def _resolve_fusion_registration_series_description(
        cls,
        value: str | None,
        pet_series: SeriesRecord,
    ) -> str:
        fallback = f"{str(pet_series.series_description or pet_series.series_id or 'PET').strip() or 'PET'}_Reg"
        description = str(value or fallback).strip() or fallback
        return description[:64]

    @staticmethod
    def _safe_fusion_file_name_part(value: object) -> str:
        text = str(value or "").strip()
        sanitized = "".join("-" if char in '\\/:*?"<>|\r\n\t' else char for char in text)
        sanitized = "-".join(part for part in sanitized.split() if part).strip(".-_ ")
        return sanitized or "fusion-registration"

    @classmethod
    def _resolve_unique_path(cls, path: Path) -> Path:
        if not path.exists() and not path.is_symlink():
            return path
        stem = path.stem
        suffix = path.suffix
        parent = path.parent
        index = 1
        while True:
            candidate = parent / f"{stem}-{index}{suffix}"
            if not candidate.exists() and not candidate.is_symlink():
                return candidate
            index += 1

    @classmethod
    def _resolve_unique_directory(cls, directory: Path) -> Path:
        if not directory.exists() and not directory.is_symlink():
            return directory
        parent = directory.parent
        stem = directory.name
        index = 1
        while True:
            candidate = parent / f"{stem}-{index}"
            if not candidate.exists() and not candidate.is_symlink():
                return candidate
            index += 1

    @staticmethod
    def _format_dicom_ds(value: float) -> str:
        text = format(float(value), ".8g")
        return text if len(text) <= 16 else format(float(value), ".6e")

    def _build_fusion_registration_sidecar_payload(
        self,
        *,
        group: ViewGroupRecord,
        ct_series: SeriesRecord,
        pet_series: SeriesRecord,
        pet_display: FusionPetDisplayVolume,
        series_description: str,
    ) -> dict[str, object]:
        registration = group.fusion_registration
        return {
            "format": "DicomVisionFusionRegistration",
            "version": 2,
            "createdAt": datetime.now().isoformat(timespec="seconds"),
            "seriesDescription": series_description,
            "ct": {
                "seriesId": ct_series.series_id,
                "seriesInstanceUid": ct_series.series_instance_uid,
                "sourceFingerprint": fusion_source_fingerprint(ct_series),
                "seriesDescription": ct_series.series_description,
            },
            "pet": {
                "seriesId": pet_series.series_id,
                "seriesInstanceUid": pet_series.series_instance_uid,
                "sourceFingerprint": fusion_source_fingerprint(pet_series),
                "seriesDescription": pet_series.series_description,
                "unit": pet_display.unit,
                "unitLabel": pet_display.unit_label,
                "sourceUnits": pet_display.source_units,
                "scale": float(pet_display.scale),
                "window": {
                    "min": self._resolve_window_min(
                        group.fusion_pet_window.window_width,
                        group.fusion_pet_window.window_center,
                    ),
                    "max": self._resolve_window_max(
                        group.fusion_pet_window.window_width,
                        group.fusion_pet_window.window_center,
                    ),
                },
            },
            "registration": {
                "translateRowMm": float(registration.translate_row_mm),
                "translateColMm": float(registration.translate_col_mm),
                "rotationDegrees": float(registration.rotation_degrees),
            },
        }

    def _write_fusion_registration_sidecar(
        self,
        output_directory: Path,
        *,
        group: ViewGroupRecord,
        ct_series: SeriesRecord,
        pet_series: SeriesRecord,
        pet_display: FusionPetDisplayVolume,
        series_description: str,
    ) -> Path:
        file_name = f"{self._safe_fusion_file_name_part(series_description)}.br"
        file_path = self._resolve_unique_path(output_directory / file_name)
        payload = self._build_fusion_registration_sidecar_payload(
            group=group,
            ct_series=ct_series,
            pet_series=pet_series,
            pet_display=pet_display,
            series_description=series_description,
        )
        try:
            file_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Failed to write .br file.") from exc
        return file_path

    @staticmethod
    def _resolve_pet_dicom_units(display: FusionPetDisplayVolume) -> str:
        if display.unit == FUSION_PET_UNIT_SUV_BW:
            return "GML"
        if display.unit == FUSION_PET_UNIT_SOURCE and display.source_units:
            return display.source_units
        return "CNTS"

    def _resample_fusion_pet_volume_to_ct_grid(
        self,
        *,
        group: ViewGroupRecord,
        ct_volume: np.ndarray,
        ct_geometry: VolumeGeometry,
        pet_geometry: VolumeGeometry,
        pet_display: FusionPetDisplayVolume,
    ) -> list[tuple[PlanePose, np.ndarray]]:
        ct_shape = tuple(int(value) for value in ct_volume.shape)
        slices: list[tuple[PlanePose, np.ndarray]] = []
        for axial_index in range(ct_shape[0]):
            plane = build_ct_axial_plane(ct_geometry, ct_shape, axial_index)
            pet_plane = transform_pet_sampling_plane(plane, group.fusion_registration)
            pet_slice = compat.reslice_plane(
                pet_display.volume,
                pet_geometry,
                pet_plane,
                ResliceMipConfig(enabled=False),
                interpolation_order=1,
                boundary_mode="constant",
                boundary_cval=float("nan"),
            )
            slices.append((plane, np.asarray(pet_slice, dtype=np.float32)))
        return slices

    @staticmethod
    def _resolve_dicom_rescale_for_slices(slices: list[np.ndarray]) -> tuple[float, float, bool]:
        low, high, padding = float("inf"), -float("inf"), False
        for item in slices:
            array = np.asarray(item, dtype=np.float32)
            finite = array[np.isfinite(array)]
            padding |= finite.size != array.size
            if finite.size:
                low = min(low, float(finite.min()))
                high = max(high, float(finite.max()))
        if not np.isfinite(low):
            raise invalid_grid()
        return ((high - low) / (65534 if padding else 65535) if high > low else 1., low, padding)

    @staticmethod
    def _encode_dicom_uint16_pixels(pixels: np.ndarray, *, slope: float, intercept: float, padding: bool) -> np.ndarray:
        source = np.asarray(pixels, dtype=np.float64)
        encoded = np.full(source.shape, 65535, dtype="<u2")
        valid = np.isfinite(source)
        encoded[valid] = np.clip(np.rint((source[valid] - intercept) / slope), 0, 65534 if padding else 65535)
        return encoded

    def _apply_fusion_registration_private_tags(
        self,
        dataset: Dataset,
        *,
        group: ViewGroupRecord,
        pet_display: FusionPetDisplayVolume,
    ) -> None:
        registration = group.fusion_registration
        dataset.add_new((0x0011, 0x0010), "LO", "DICOMVISION_FUSION")
        dataset.add_new((0x0011, 0x1001), "LO", pet_display.unit)
        dataset.add_new((0x0011, 0x1002), "LO", pet_display.unit_label)
        dataset.add_new((0x0011, 0x1003), "DS", self._format_dicom_ds(registration.translate_row_mm))
        dataset.add_new((0x0011, 0x1004), "DS", self._format_dicom_ds(registration.translate_col_mm))
        dataset.add_new((0x0011, 0x1005), "DS", self._format_dicom_ds(registration.rotation_degrees))
        window_min = self._resolve_window_min(group.fusion_pet_window.window_width, group.fusion_pet_window.window_center)
        window_max = self._resolve_window_max(group.fusion_pet_window.window_width, group.fusion_pet_window.window_center)
        if window_min is not None:
            dataset.add_new((0x0011, 0x1006), "DS", self._format_dicom_ds(window_min))
        if window_max is not None:
            dataset.add_new((0x0011, 0x1007), "DS", self._format_dicom_ds(window_max))

    @staticmethod
    def _resolve_derived_series_number(dataset: Dataset) -> int:
        try:
            return int(float(getattr(dataset, "SeriesNumber", 0) or 0)) + 1000
        except (TypeError, ValueError):
            return 1000

    def _build_fusion_registration_dicom_dataset(
        self,
        *,
        grid: RegistrationGrid,
        padding: bool,
        reference_dataset: Dataset | None,
        plane: PlanePose,
        pixels: np.ndarray,
        group: ViewGroupRecord,
        pet_display: FusionPetDisplayVolume,
        series_description: str,
        series_instance_uid: str,
        instance_number: int,
        rescale_slope: float,
        rescale_intercept: float,
    ) -> Dataset:
        dataset = deepcopy(reference_dataset) if reference_dataset is not None else Dataset()
        now = datetime.now()
        sop_instance_uid = generate_uid()
        sop_class_uid = str(getattr(dataset, "SOPClassUID", "") or SecondaryCaptureImageStorage)

        file_meta = getattr(dataset, "file_meta", None)
        if file_meta is None:
            file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = sop_class_uid
        file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = PYDICOM_IMPLEMENTATION_UID
        dataset.file_meta = file_meta
        dataset.is_little_endian = True
        dataset.is_implicit_VR = False

        encoded_pixels = self._encode_dicom_uint16_pixels(
            pixels,
            slope=rescale_slope,
            intercept=rescale_intercept,
            padding=padding,
        )
        rows, columns = encoded_pixels.shape
        top_left_world = (
            np.asarray(plane.center_world, dtype=np.float64)
            - np.asarray(plane.col_world, dtype=np.float64) * plane.pixel_spacing_col_mm * ((float(columns) - 1.0) / 2.0)
            - np.asarray(plane.row_world, dtype=np.float64) * plane.pixel_spacing_row_mm * ((float(rows) - 1.0) / 2.0)
        )

        for keyword in (
            "NumberOfFrames",
            "PixelPaddingValue", "PixelPaddingRangeLimit", "SmallestImagePixelValue", "LargestImagePixelValue",
            "ReferencedImageSequence", "ReferencedSeriesSequence", "DerivationCodeSequence", "SourceImageSequence",
            "RealWorldValueMappingSequence", "ModalityLUTSequence", "VOILUTSequence",
            "ExtendedOffsetTable", "ExtendedOffsetTableLengths", "EncapsulatedPixelDataValueTotalLength",
            "SharedFunctionalGroupsSequence",
            "PerFrameFunctionalGroupsSequence",
            "FloatPixelData",
            "DoubleFloatPixelData",
        ):
            if hasattr(dataset, keyword):
                delattr(dataset, keyword)

        dataset.SOPClassUID = sop_class_uid
        dataset.SOPInstanceUID = sop_instance_uid
        dataset.SeriesInstanceUID = series_instance_uid
        dataset.Modality = str(getattr(dataset, "Modality", "") or "PT")
        dataset.SeriesDescription = series_description
        dataset.SeriesNumber = self._resolve_derived_series_number(dataset)
        dataset.InstanceNumber = instance_number
        dataset.FrameOfReferenceUID = grid.ct.frame_uid
        dataset.PositionReferenceIndicator = ""
        dataset.NumberOfSlices = grid.depth
        dataset.SpacingBetweenSlices = self._format_dicom_ds(grid.step)
        target_slices = grid.ct.support(plane)
        original = grid.ct.instances[target_slices]
        if not original:
            raise invalid_grid()
        thickness = original[0].slice_thickness if len(original) == 1 else None
        dataset.SliceThickness = self._format_dicom_ds(thickness) if thickness and thickness > 0 else ""
        contributors = grid.pet.support(transform_pet_sampling_plane(plane, group.fusion_registration))
        dataset.SourceImageSequence = [*grid.ct.references[target_slices], *grid.pet.references[contributors]]
        dataset.ImageType = ["DERIVED", "SECONDARY", "REGISTRATION"]
        dataset.DerivationDescription = (
            "DicomVision PET resampled by linear interpolation onto the CT grid; "
            f"unit={pet_display.unit}; "
            f"translateRowMm={self._format_dicom_ds(group.fusion_registration.translate_row_mm)}; "
            f"translateColMm={self._format_dicom_ds(group.fusion_registration.translate_col_mm)}; "
            f"rotationDegrees={self._format_dicom_ds(group.fusion_registration.rotation_degrees)}"
        )
        dataset.ContentDate = now.strftime("%Y%m%d")
        dataset.ContentTime = now.strftime("%H%M%S")
        dataset.InstanceCreationDate = dataset.ContentDate
        dataset.InstanceCreationTime = dataset.ContentTime
        dataset.Rows = int(rows)
        dataset.Columns = int(columns)
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.BitsAllocated = 16
        dataset.BitsStored = 16
        dataset.HighBit = 15
        dataset.PixelRepresentation = 0
        dataset.RescaleSlope = self._format_dicom_ds(rescale_slope)
        dataset.RescaleIntercept = self._format_dicom_ds(rescale_intercept)
        dataset.RescaleType = pet_display.unit
        dataset.Units = self._resolve_pet_dicom_units(pet_display)
        dataset.WindowWidth = self._format_dicom_ds(group.fusion_pet_window.window_width or 1.0)
        center = group.fusion_pet_window.window_center
        dataset.WindowCenter = self._format_dicom_ds(center if center is not None else 0.5)
        dataset.PixelSpacing = [
            self._format_dicom_ds(plane.pixel_spacing_row_mm),
            self._format_dicom_ds(plane.pixel_spacing_col_mm),
        ]
        dataset.ImageOrientationPatient = [
            self._format_dicom_ds(float(value))
            for value in (*np.asarray(plane.col_world, dtype=np.float64), *np.asarray(plane.row_world, dtype=np.float64))
        ]
        dataset.ImagePositionPatient = [self._format_dicom_ds(float(value)) for value in top_left_world]
        dataset.SliceLocation = self._format_dicom_ds(float(np.dot(plane.normal_world, plane.center_world)))
        dataset.PixelData = encoded_pixels.tobytes()
        dataset["PixelData"].VR = "OW"
        dataset["PixelData"].is_undefined_length = False
        if padding:
            dataset.add_new((0x0028, 0x0120), "US", 65535)
        self._apply_fusion_registration_private_tags(dataset, group=group, pet_display=pet_display)
        return dataset

    def _build_fusion_registration_dicom_datasets(
        self, *, grid: RegistrationGrid, context: FusionRegistrationExportContext,
    ) -> list[Dataset]:
        group, ct_volume = context.group, context.ct_volume
        ct_geometry, pet_geometry = context.ct_geometry, context.pet_geometry
        pet_display, series_description = context.pet_display, context.series_description
        _, reference_cached = self._get_reference_instance_and_cache(context.pet_series)
        if (reference_cached is None or
                getattr(reference_cached.dataset, "SOPClassUID", None) != grid.pet.instances[0].sop_class_uid):
            raise invalid_grid()
        series_instance_uid = generate_uid()
        resampled_slices = self._resample_fusion_pet_volume_to_ct_grid(
            group=group,
            ct_volume=ct_volume,
            ct_geometry=ct_geometry,
            pet_geometry=pet_geometry,
            pet_display=pet_display,
        )
        rescale_slope, rescale_intercept, padding = self._resolve_dicom_rescale_for_slices(
            [pixels for _, pixels in resampled_slices]
        )

        datasets: list[Dataset] = []
        for index, (plane, pixels) in enumerate(resampled_slices, start=1):
            dataset = self._build_fusion_registration_dicom_dataset(
                grid=grid, padding=padding,
                reference_dataset=reference_cached.dataset,
                plane=plane,
                pixels=pixels,
                group=group,
                pet_display=pet_display,
                series_description=series_description,
                series_instance_uid=series_instance_uid,
                instance_number=index,
                rescale_slope=rescale_slope,
                rescale_intercept=rescale_intercept,
            )
            datasets.append(dataset)
        return datasets

    def _write_fusion_registration_dicom_series(
        self, output_directory: Path, *, datasets: list[Dataset], series_description: str,
    ) -> tuple[Path, int]:
        series_folder = self._safe_fusion_file_name_part(series_description)
        directory_path = self._resolve_unique_directory(output_directory / series_folder)
        try:
            directory_path.mkdir(parents=True, exist_ok=False)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Failed to create DICOM output directory.") from exc

        for index, dataset in enumerate(datasets, start=1):
            file_path = directory_path / f"IM{index:06d}.dcm"
            try:
                dcmwrite(str(file_path), dataset, write_like_original=False)
            except Exception as exc:
                raise HTTPException(status_code=400, detail="Failed to write DICOM file.") from exc

        return (directory_path, len(datasets))

    def _apply_export_overlays(self, image: Image.Image, overlays: ViewExportOverlaysPayload | FrameOverlays, *,
                               snapshot: NumericViewExportSnapshot | None = None, frame_measurements=(),
                               png_guides: PngGuides | None = None) -> Image.Image:
        canvas = image.convert("RGBA")
        draw = ImageDraw.Draw(canvas)
        font = BitmapOverlayFonts()
        width, height = canvas.size

        if overlays.corner_info is not None:
            draw_corners(draw, font, overlays.corner_info, width, height, png_guides)

        records = {m.measurement_id: m for m in snapshot.measurements} if snapshot else {}
        frame_paths = {m.measurement_id:m for m in frame_measurements if m.tool_type == "freeform"}
        for measurement in overlays.measurements:
            if not snapshot and measurement.tool_type == "freeform" and measurement.measurement_id in frame_paths:
                match = frame_paths[measurement.measurement_id]
                path = match.outline_points
                if path:
                    points = tuple((p.x*width,p.y*height) for p in (*path,path[0]))
                    self._draw_export_measurement(draw,font,"polyline",points,match.label_lines,width,height)
                continue
            if not snapshot and measurement.tool_type == "freeform" and not measurement.points:
                raise HTTPException(409, "Freeform ROI is not in the rendered frame")
            if snapshot and measurement.tool_type in {"rect", "ellipse", "polyline", "freeform"}:
                record = records.get(measurement.measurement_id)
                if not record or record.tool_type != measurement.tool_type:
                    raise HTTPException(409, "Requested ROI is not in the captured frame")
                closed = measurement.tool_type != "polyline"
                if len(record.pixel_points) >= (4 if closed else 2):
                    if not snapshot.screen_to_pixel:
                        raise HTTPException(422, "Bitmap ROI export requires the captured display projection")
                    from app.services.numeric_bitmap_outline import visible_outline
                    segments = visible_outline(record.pixel_points, snapshot.screen_to_pixel, width, height, closed=closed)
                    for color, weight in (((3, 15, 24, 235), 5), ((85, 231, 255, 255), 2)):
                        for segment in segments:
                            draw.line(segment, fill=color, width=weight)
                    if segments and measurement.label_lines:
                        xs, ys = zip(*(p for segment in segments for p in segment))
                        bounds = (min(xs), min(ys), max(xs), max(ys))
                        self._draw_export_label(draw, font, measurement.label_lines,
                                                bounds[2] + 12, bounds[1] - 24, width, height, avoid=bounds)
                    continue
            points = tuple((point.x * width, point.y * height) for point in measurement.points)
            self._draw_export_measurement(draw, font, measurement.tool_type, points, measurement.label_lines, width, height)

        for annotation in overlays.annotations:
            points = tuple((point.x * width, point.y * height) for point in annotation.points)
            self._draw_export_annotation(draw, font, points, annotation.text, annotation.color, annotation.size, width, height)

        return canvas.convert("RGB")

    def _draw_export_measurement(
        self,
        draw: ImageDraw.ImageDraw,
        font: BitmapOverlayFonts,
        tool_type: str,
        points: tuple[tuple[float, float], ...],
        label_lines: list[str],
        width: int,
        height: int,
    ) -> None:
        if not points:
            return

        outline = points
        if tool_type in {"line", "alignment-horizontal", "alignment-vertical"} and len(points) >= 2:
            self._draw_export_polyline(draw, points[:2])
        elif tool_type == "rect" and len(points) >= 2:
            left, right = sorted((points[0][0], points[1][0]))
            top, bottom = sorted((points[0][1], points[1][1]))
            draw.rectangle((left, top, right, bottom), outline=(3, 15, 24, 235), width=5)
            draw.rectangle((left, top, right, bottom), outline=(85, 231, 255, 255), width=2)
        elif tool_type == "ellipse" and len(points) >= 2:
            left, right = sorted((points[0][0], points[1][0]))
            top, bottom = sorted((points[0][1], points[1][1]))
            draw.ellipse((left, top, right, bottom), outline=(3, 15, 24, 235), width=5)
            draw.ellipse((left, top, right, bottom), outline=(85, 231, 255, 255), width=2)
        elif tool_type == "angle" and len(points) >= 2:
            self._draw_export_polyline(draw, points[:2])
            if len(points) >= 3:
                self._draw_export_polyline(draw, points[1:3])
        elif tool_type == "polyline" and len(points) >= 2:
            self._draw_export_polyline(draw, points)
        elif tool_type == "curve" and len(points) >= 2:
            outline = build_smooth_path_points(points)
            self._draw_export_polyline(draw, outline)
        elif tool_type == "freeform" and len(points) >= 3:
            outline = build_smooth_path_points(points, close_path=True)
            self._draw_export_polyline(draw, outline)
        else:
            return

        if label_lines:
            anchor = points[-1] if tool_type == "curve" else points[1] if len(points) >= 2 else points[0]
            xs, ys = zip(*outline)
            self._draw_export_label(draw, font, label_lines, anchor[0] + 12, anchor[1] - 32, width, height,
                                    avoid=(min(xs), min(ys), max(xs), max(ys)))

    @staticmethod
    def _draw_export_polyline(draw: ImageDraw.ImageDraw, points: tuple[tuple[float, float], ...]) -> None:
        draw.line(points, fill=(3, 15, 24, 235), width=5, joint="curve")
        draw.line(points, fill=(85, 231, 255, 255), width=2, joint="curve")

    def _draw_export_annotation(
        self,
        draw: ImageDraw.ImageDraw,
        font: BitmapOverlayFonts,
        points: tuple[tuple[float, float], ...],
        text: str,
        color: str,
        size: str,
        width: int,
        height: int,
    ) -> None:
        if len(points) < 2:
            return

        stroke = self._parse_export_color(color)
        stroke_width = 3 if size == "lg" else 2
        draw.line(points[:2], fill=stroke, width=stroke_width)
        self._draw_export_arrow_head(draw, points[0], points[1], stroke, stroke_width * 3)

        visible_text = text.strip()
        if visible_text:
            self._draw_export_label(draw, font, [visible_text], points[0][0] + 12, points[0][1] - 30, width, height, text_fill=stroke)

    @staticmethod
    def _draw_export_arrow_head(
        draw: ImageDraw.ImageDraw,
        start: tuple[float, float],
        end: tuple[float, float],
        fill: tuple[int, int, int, int],
        size: int,
    ) -> None:
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = float(np.hypot(dx, dy))
        if length < 1e-6:
            return

        ux = dx / length
        uy = dy / length
        back_x = end[0] - ux * size * 2.8
        back_y = end[1] - uy * size * 2.8
        perp_x = -uy * size
        perp_y = ux * size
        draw.polygon(
            (
                end,
                (back_x + perp_x, back_y + perp_y),
                (back_x - perp_x, back_y - perp_y),
            ),
            fill=fill,
        )

    @staticmethod
    def _draw_export_label(
        draw: ImageDraw.ImageDraw,
        font: BitmapOverlayFonts,
        lines: list[str],
        x: float,
        y: float,
        width: int,
        height: int,
        *,
        text_fill: tuple[int, int, int, int] = (235, 245, 255, 255),
        avoid: tuple[float, float, float, float] | None = None,
    ) -> None:
        visible_lines = [line.strip() for line in lines if line.strip()]
        if not visible_lines:
            return

        padding_x = 8
        padding_y = 6
        default_gap = 3
        line_gap = default_gap
        line_fonts = [font.for_line(line) for line in visible_lines]
        line_sizes = [draw.textbbox((0, 0), line, font=face)
                      for line, face in zip(visible_lines, line_fonts, strict=True)]
        text_width = max((bbox[2] - bbox[0]) for bbox in line_sizes)
        text_height = sum((bbox[3] - bbox[1]) for bbox in line_sizes) + max(0, len(visible_lines) - 1) * line_gap
        left = max(6, min(width - text_width - padding_x * 2 - 6, int(round(x))))
        top = max(6, min(height - text_height - padding_y * 2 - 6, int(round(y))))
        right = left + text_width + padding_x * 2
        bottom = top + text_height + padding_y * 2

        # Preserve user-positioned annotations and automatic labels that already fit.
        if avoid is not None:
            x0, y0, x1, y1 = avoid
            if left < x1 + 5 and right > x0 - 5 and top < y1 + 5 and bottom > y0 - 5:
                box_width = right - left
                for gap in range(line_gap, 0, -1):
                    box_height = bottom - top - (line_gap - gap) * (len(visible_lines) - 1)
                    candidates = (
                        (int(x0) - 6 - box_width, top), (int(x1) + 6, top),
                        (left, int(y0) - 6 - box_height), (left, int(y1) + 6),
                    )
                    clear = [(px, py) for px, py in candidates
                             if 6 <= px <= width - 6 - box_width and 6 <= py <= height - 6 - box_height]
                    if clear:
                        left, top = min(clear, key=lambda p: (p[0] - left) ** 2 + (p[1] - top) ** 2)
                        right, bottom = left + box_width, top + box_height
                        line_gap = gap
                        break

        draw.rounded_rectangle((left, top, right, bottom), radius=7, fill=(7, 16, 28, 232), outline=(108, 201, 255, 188), width=1)
        cursor_y = top + padding_y
        for index, line in enumerate(visible_lines):
            bbox = line_sizes[index]
            text_y = cursor_y - bbox[1] if line_gap < default_gap else cursor_y
            draw.text((left + padding_x, text_y), line, fill=text_fill, font=line_fonts[index])
            cursor_y += (bbox[3] - bbox[1]) + line_gap

    @staticmethod
    def _parse_export_color(value: str) -> tuple[int, int, int, int]:
        hex_value = value.strip().lstrip("#")
        if len(hex_value) == 3:
            hex_value = "".join(char * 2 for char in hex_value)
        if len(hex_value) != 6:
            return (255, 209, 102, 255)
        try:
            red = int(hex_value[0:2], 16)
            green = int(hex_value[2:4], 16)
            blue = int(hex_value[4:6], 16)
        except ValueError:
            return (255, 209, 102, 255)
        return (red, green, blue, 255)
