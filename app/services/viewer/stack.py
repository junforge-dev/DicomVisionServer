from __future__ import annotations

"""Stack and standalone PET rendering."""

from app.services.viewer.shared import *  # noqa: F403
from app.schemas.view import MtfPlane
from app.services.series_references import has_image_reference


def _mtf_plane(instance, index, shape, transform, canvas, spacing_xy):
    if not instance.sop_instance_uid:
        return None
    h, w = shape[:2]
    cw, ch = canvas.width, canvas.height
    m = transform.matrix
    # The renderer maps sample centers. The source ROI and the displayed bitmap
    # are both normalized from the outer edge, so translate on both sides of M.
    tx = m[0, 2] + .5 - .5 * (m[0, 0] + m[0, 1])
    ty = m[1, 2] + .5 - .5 * (m[1, 0] + m[1, 1])
    return MtfPlane(
        sopInstanceUid=instance.sop_instance_uid, sliceIndex=index, width=w, height=h,
        spacingXyMm=spacing_xy, pixelOrigin="edge",
        matrix=(m[0, 0] * w / cw, m[1, 0] * w / ch, m[0, 1] * h / cw, m[1, 1] * h / ch, tx / cw, ty / ch),
    )


class ViewerStackMixin:
    def _render_pet_view(
        self,
        view: ViewRecord,
        image_format: ImageFormat = "webp",
        *,
        fast_preview: bool = False,
        fast_preview_full_resolution: bool = False,
        metadata_mode: str = "full",
        progress_callback: ViewRenderProgressCallback | None = None,
    ) -> RenderedImageResult:
        render_started_at = perf_counter()
        ensure_view_size(view)

        series = compat.series_registry.get(view.series_id)
        if not self._is_pet_series(series):
            raise HTTPException(status_code=400, detail="PET view requires a PT/PET series")
        self._emit_render_progress(progress_callback, "volume", progress_percent=8)
        pet_volume = self._get_series_native_slice_volume(series, progress_callback=progress_callback)
        if not view.is_initialized:
            self._emit_render_progress(progress_callback, "initialize", progress_percent=72)
            self._initialize_pet_viewport(view)
            view.is_initialized = True
        pet_display = self._build_fusion_pet_display_volume(
            series,
            pet_volume,
            view.pet_unit,
            source_kind="native",
        )
        view.pet_unit = pet_display.unit
        view.pet_unit_label = pet_display.unit_label
        view.current_index = max(0, min(int(view.current_index), len(series.instances) - 1))
        instance, cached = self._get_indexed_instance_and_cache(series, view.current_index)
        if instance is None or cached is None:
            raise HTTPException(status_code=400, detail="PET series does not contain renderable DICOM instances")

        # Keep the renderer's transform in the same physical coordinate system
        # as PET auto-fit.  Initial PET fit already uses PixelSpacing; omitting
        # it here doubled the apparent size for common 0.5 mm PET pixels.
        spacing_xy = self._get_stack_spacing_xy(cached.dataset)
        pixel_aspect_x, pixel_aspect_y = self._get_display_aspect_xy_from_spacing(spacing_xy)

        native_pet_slice = np.asarray(cached.source_pixels, dtype=np.float32)
        if hasattr(cached.dataset, "PixelPaddingValue"):
            native_pet_slice = cached.numeric_pixels()
        if abs(pet_display.scale - 1.0) > 1e-12 or abs(pet_display.offset) > 1e-12:
            native_pet_slice = native_pet_slice * np.float32(pet_display.scale) + np.float32(pet_display.offset)
        source_pixels = self._prepare_pet_standalone_source_pixels(
            native_pet_slice,
            view.window_width,
            view.window_center,
        )
        pixel_min = float(np.nanmin(source_pixels)) if source_pixels.size else 0.0
        pixel_max = float(np.nanmax(source_pixels)) if source_pixels.size else 1.0
        if not np.isfinite(pixel_min):
            pixel_min = 0.0
        if not np.isfinite(pixel_max) or pixel_max <= pixel_min:
            pixel_max = pixel_min + 1.0

        metadata_started_at = perf_counter()
        render_plan = self._build_render_plan_for_shape(
            view,
            *source_pixels.shape[:2],
            pixel_aspect_x=pixel_aspect_x,
            pixel_aspect_y=pixel_aspect_y,
            # Settled 2D frames must match the viewport canvas. Returning a
            # source-sized bitmap here makes the browser upscale it after a
            # large resize, which leaves Stack/PET visibly soft.
            allow_downsample=fast_preview and not fast_preview_full_resolution,
        )
        image_transform = compat.viewport_transformer.build_image_to_canvas_transform(
            image_width=source_pixels.shape[1],
            image_height=source_pixels.shape[0],
            canvas_width=render_plan.render_view.width or 0,
            canvas_height=render_plan.render_view.height or 0,
            view=render_plan.render_view,
            pixel_aspect_x=pixel_aspect_x,
            pixel_aspect_y=pixel_aspect_y,
        )
        scale_bar = self._build_scale_bar_info(
            render_plan.render_view,
            image_transform,
            spacing_xy,
        )
        fit_zoom = self._fitted_plane_zoom(
            view, source_pixels.shape[1], source_pixels.shape[0], pixel_aspect_x, pixel_aspect_y, pet_margin=True,
        )
        slice_corner_info = self._build_slice_corner_info_overlay(
            view,
            series,
            cached.dataset,
            current_index=view.current_index,
            total_slices=len(series.instances),
            viewport_label="PET",
            fit_zoom=fit_zoom,
        )
        slice_corner_info = self._with_pet_window_corner_info(
            slice_corner_info,
            pet_display,
            view.window_width,
            view.window_center,
        )
        include_stack_overlay_payloads = not (
            fast_preview
            and metadata_mode in {"stack-preview-lite", "stack-pixel-preview"}
        )
        visible_measurements = self._build_visible_measurements(view, series) if include_stack_overlay_payloads else ()
        visible_annotations = self._build_visible_annotations(view, series) if include_stack_overlay_payloads else ()
        context = RenderContext(
            view=render_plan.render_view,
            is_pet=True,
            source_pixels=source_pixels,
            pixel_min=pixel_min,
            pixel_max=pixel_max,
            instance=instance,
            cached=cached,
            image_transform=image_transform,
            measurements=visible_measurements,
            corner_info=None,
            orientation=None,
            # The unused canvas is conceptually display value zero. It uses
            # the active LUT's low-end colour for CT, PET and other 2D stacks.
            background_cval=pseudocolor_background_color(view.pseudocolor_preset),
        )
        visible_presentation_measurements = (
            self._build_visible_presentation_measurements(series, instance)
            if include_stack_overlay_payloads
            else ()
        )
        visible_presentation_annotations = (
            self._build_visible_presentation_annotations(series, instance)
            if include_stack_overlay_payloads
            else ()
        )
        metadata_ms = (perf_counter() - metadata_started_at) * 1000.0

        image_started_at = perf_counter()
        use_fast_pixel_path = not (
            fast_preview_full_resolution and metadata_mode == "stack-pixel-preview"
        )
        if fast_preview and use_fast_pixel_path:
            image = self._render_fast_preview(context)
        else:
            image = compat.layered_renderer.render(context)
        image_ms = (perf_counter() - image_started_at) * 1000.0

        encode_started_at = perf_counter()
        image_bytes = self._encode_image(
            image,
            image_format,
            fast_preview=fast_preview and not fast_preview_full_resolution,
        )
        encode_ms = (perf_counter() - encode_started_at) * 1000.0

        logger.debug(
            "PET render timing view_id=%s index=%s unit=%s fast_preview=%s image_format=%s viewport=%sx%s render=%sx%s zoom=%.4f ww=%s wl=%s metadata_ms=%.1f image_ms=%.1f encode_ms=%.1f total_ms=%.1f",
            view.view_id,
            view.current_index,
            view.pet_unit,
            fast_preview,
            image_format,
            view.width,
            view.height,
            render_plan.render_view.width,
            render_plan.render_view.height,
            view.zoom,
            view.window_width,
            view.window_center,
            metadata_ms,
            image_ms,
            encode_ms,
            (perf_counter() - render_started_at) * 1000.0,
        )

        frame_id, data_version = self._build_remote_frame_identity(view, series, fast_preview=fast_preview)
        return RenderedImageResult(
            meta=ViewImageResponse(
                mtfPlane=_mtf_plane(instance, view.current_index, source_pixels.shape, image_transform, render_plan.render_view, spacing_xy),
                slice_info=SliceInfo(current=view.current_index, total=len(series.instances)),
                window_info=WindowInfo(ww=view.window_width, wl=view.window_center),
                imageFormat=image_format,
                viewId=view.view_id,
                frameId=frame_id,
                supportsFrameCheck=not fast_preview,
                supportsSourceGeometryExport=not fast_preview and has_image_reference(series, instance),
                dataVersion=data_version,
                color=ViewColorInfo(pseudocolorPreset=view.pseudocolor_preset),
                petInfo=self._build_pet_info(
                    series,
                    pet_display,
                    window_width=view.window_width,
                    window_center=view.window_center,
                    pseudocolor_preset=view.pseudocolor_preset,
                    control_window_max=view.pet_control_window_max,
                    standalone_view_type=view.view_type,
                ),
                scaleBar=scale_bar,
                cornerInfo=self._serialize_corner_info_overlay(slice_corner_info),
                measurements=[] if not include_stack_overlay_payloads else self._serialize_measurements(
                    (*visible_measurements, *visible_presentation_measurements),
                    image_transform=image_transform,
                    canvas_width=render_plan.render_view.width or 0,
                    canvas_height=render_plan.render_view.height or 0,
                ),
                annotations=[] if not include_stack_overlay_payloads else self._serialize_annotations(
                    (*visible_annotations, *visible_presentation_annotations),
                    image_transform=image_transform,
                    canvas_width=render_plan.render_view.width or 0,
                    canvas_height=render_plan.render_view.height or 0,
                ),
                transform=self._build_view_transform_payload(view, fit_zoom=fit_zoom),
                orientation=self._serialize_orientation_overlay(
                    self._build_stack_orientation_overlay(render_plan.render_view, cached.dataset)
                ),
            ),
            image_bytes=image_bytes,
        )

    def _render_view(
        self,
        view: ViewRecord,
        image_format: ImageFormat = "webp",
        *,
        fast_preview: bool = False,
        fast_preview_full_resolution: bool = False,
        metadata_mode: str = "full",
    ) -> RenderedImageResult:
        render_started_at = perf_counter()
        ensure_view_size(view)

        series = compat.series_registry.get(view.series_id)
        instance = series.instances[view.current_index]
        if not instance.sop_instance_uid:
            raise HTTPException(status_code=400, detail="DICOM instance does not contain SOPInstanceUID")

        cache_started_at = perf_counter()
        cached = compat.dicom_cache.get_registered(instance)
        self._ensure_stack_window_domain(view, instance, cached)
        cache_ms = (perf_counter() - cache_started_at) * 1000.0
        metadata_started_at = perf_counter()
        spacing_xy = self._get_stack_spacing_xy(cached.dataset)
        pixel_aspect_x, pixel_aspect_y = self._get_display_aspect_xy_from_spacing(spacing_xy)
        render_plan = self._build_render_plan_for_shape(
            view,
            *cached.source_pixels.shape[:2],
            pixel_aspect_x=pixel_aspect_x,
            pixel_aspect_y=pixel_aspect_y,
            allow_downsample=fast_preview and not fast_preview_full_resolution,
        )
        image_transform = compat.viewport_transformer.build_image_to_canvas_transform(
            image_width=cached.source_pixels.shape[1],
            image_height=cached.source_pixels.shape[0],
            canvas_width=render_plan.render_view.width or 0,
            canvas_height=render_plan.render_view.height or 0,
            view=render_plan.render_view,
            pixel_aspect_x=pixel_aspect_x,
            pixel_aspect_y=pixel_aspect_y,
        )
        scale_bar = self._build_scale_bar_info(
            render_plan.render_view,
            image_transform,
            spacing_xy,
        )
        fit_zoom = self._calculate_stack_fit_zoom_for_size(view, series, cached=cached)
        voi_lut = getattr(cached, "voi_lut", None) if view.prefer_voi_lut else None
        slice_corner_info = self._build_slice_corner_info_overlay(
            view,
            series,
            cached.dataset,
            current_index=view.current_index,
            total_slices=len(series.instances),
            viewport_label="Stack",
            fit_zoom=fit_zoom,
            voi_lut_active=voi_lut is not None,
        )
        include_stack_overlay_payloads = not (
            fast_preview
            and metadata_mode in {"stack-preview-lite", "stack-pixel-preview"}
        )
        visible_measurements = self._build_visible_measurements(view, series) if include_stack_overlay_payloads else ()
        visible_annotations = self._build_visible_annotations(view, series) if include_stack_overlay_payloads else ()
        pixels = cached.source_pixels
        if pixels.ndim == 2 and hasattr(cached.dataset, "PixelPaddingValue"):
            pixels = cached.numeric_pixels()
        context = RenderContext(
            view=render_plan.render_view,
            source_pixels=pixels,
            pixel_min=cached.pixel_min,
            pixel_max=cached.pixel_max,
            voi_lut=voi_lut,
            instance=instance,
            cached=cached,
            image_transform=image_transform,
            measurements=visible_measurements,
            corner_info=None,
            orientation=None,
            # Keep the external canvas consistent with the active LUT. The
            # normal CT BW preset consequently remains black.
            background_cval=pseudocolor_background_color(view.pseudocolor_preset),
        )
        visible_presentation_measurements = (
            self._build_visible_presentation_measurements(series, instance)
            if include_stack_overlay_payloads
            else ()
        )
        visible_presentation_annotations = (
            self._build_visible_presentation_annotations(series, instance)
            if include_stack_overlay_payloads
            else ()
        )
        metadata_ms = (perf_counter() - metadata_started_at) * 1000.0

        image_started_at = perf_counter()
        use_fast_pixel_path = not (
            fast_preview_full_resolution and metadata_mode == "stack-pixel-preview"
        )
        if fast_preview and use_fast_pixel_path:
            image = self._render_fast_preview(context)
        else:
            image = compat.layered_renderer.render(context)
        image_ms = (perf_counter() - image_started_at) * 1000.0

        encode_started_at = perf_counter()
        image_bytes = self._encode_image(
            image,
            image_format,
            fast_preview=fast_preview and not fast_preview_full_resolution,
        )
        encode_ms = (perf_counter() - encode_started_at) * 1000.0

        logger.debug(
            "stack render timing view_id=%s index=%s fast_preview=%s image_format=%s viewport=%sx%s render=%sx%s ratio=%.4f zoom=%.4f ww=%s wl=%s cache_ms=%.1f metadata_ms=%.1f image_ms=%.1f encode_ms=%.1f total_ms=%.1f",
            view.view_id,
            view.current_index,
            fast_preview,
            image_format,
            view.width,
            view.height,
            render_plan.render_view.width,
            render_plan.render_view.height,
            render_plan.render_ratio,
            view.zoom,
            view.window_width,
            view.window_center,
            cache_ms,
            metadata_ms,
            image_ms,
            encode_ms,
            (perf_counter() - render_started_at) * 1000.0,
        )

        frame_id, data_version = self._build_remote_frame_identity(view, series, fast_preview=fast_preview)
        checked_stack = view.view_type == "Stack" and not self._is_pet_series(series)
        return RenderedImageResult(
            meta=ViewImageResponse(
                slice_info=SliceInfo(current=view.current_index, total=len(series.instances)),
                window_info=WindowInfo(ww=view.window_width, wl=view.window_center),
                imageFormat=image_format,
                viewId=view.view_id,
                frameId=frame_id,
                supportsFrameCheck=not fast_preview,
                supportsSourceGeometryExport=not fast_preview and has_image_reference(series, instance),
                dataVersion=data_version,
                supportsWindowCheck=True if checked_stack else None,
                windowUnit=instance.window_unit if checked_stack else None,
                windowDomain=series.window_domain_id(instance) if view.view_type == "Stack" else None,
                color=ViewColorInfo(pseudocolorPreset=view.pseudocolor_preset),
                scaleBar=scale_bar,
                mtfPlane=_mtf_plane(instance, view.current_index, cached.source_pixels.shape, image_transform, render_plan.render_view, spacing_xy),
                cornerInfo=self._serialize_corner_info_overlay(slice_corner_info),
                measurements=[] if not include_stack_overlay_payloads else self._serialize_measurements(
                    (*visible_measurements, *visible_presentation_measurements),
                    image_transform=image_transform,
                    canvas_width=render_plan.render_view.width or 0,
                    canvas_height=render_plan.render_view.height or 0,
                ),
                annotations=[] if not include_stack_overlay_payloads else self._serialize_annotations(
                    (*visible_annotations, *visible_presentation_annotations),
                    image_transform=image_transform,
                    canvas_width=render_plan.render_view.width or 0,
                    canvas_height=render_plan.render_view.height or 0,
                ),
                transform=self._build_view_transform_payload(view, fit_zoom=fit_zoom),
                orientation=self._serialize_orientation_overlay(
                    self._build_stack_orientation_overlay(render_plan.render_view, cached.dataset)
                ),
            ),
            image_bytes=image_bytes,
        )
