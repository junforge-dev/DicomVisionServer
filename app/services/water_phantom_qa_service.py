from __future__ import annotations

from datetime import datetime, timezone

from typing import Any, Protocol

import numpy as np
from fastapi import HTTPException
from pydicom.dataset import Dataset

from app.models.viewer import ViewRecord
from app.services.qa_source import qa_source_fingerprint
from app.schemas.view import (
    QaAirMetricsPayload,
    QaNamedAirMetricsPayload,
    QaStackSliceIdentity,
    QaWaterSamplePayload,
    QaWaterAccuracyMetricsPayload,
    QaWaterMetricsPayload,
    QaWaterNoiseMetricsPayload,
    QaWaterRoiPayload,
    QaWaterRoiStatsPayload,
    QaWaterUniformityMetricsPayload,
    ViewQaWaterAnalyzeRequest,
    ViewQaWaterAnalyzeResponse,
)


class WaterPhantomQaContext(Protocol):
    def _resolve_measurement_source_context(self, view: ViewRecord) -> tuple[np.ndarray, tuple[float, float] | None, object]:
        ...

    def _build_hover_mapping_context(self, view: ViewRecord) -> tuple[int, int, Any, int, int]:
        ...


RoiSource = tuple[str, str, str, float, float, float]


def _get_ndimage():
    from scipy import ndimage

    return ndimage




class WaterPhantomQaService:
    def __init__(self, context: WaterPhantomQaContext) -> None:
        self._context = context

    def analyze(self, payload: ViewQaWaterAnalyzeRequest, view: ViewRecord, *,
                source_dataset: Dataset | None = None) -> ViewQaWaterAnalyzeResponse:
        if view.view_type not in {"Stack", "MPR", "AX", "COR", "SAG"}:
            raise HTTPException(status_code=400, detail="Water phantom QA is only available for 2D views")

        source_pixels, spacing_xy, slice_context = self._context._resolve_measurement_source_context(view)
        image_height = int(source_pixels.shape[0])
        image_width = int(source_pixels.shape[1])
        image_width_for_transform, image_height_for_transform, image_transform, canvas_width, canvas_height = self._context._build_hover_mapping_context(view)
        if (
            image_width <= 0
            or image_height <= 0
            or image_width_for_transform <= 0
            or image_height_for_transform <= 0
            or canvas_width <= 0
            or canvas_height <= 0
        ):
            return ViewQaWaterAnalyzeResponse(
                viewId=view.view_id,
                viewportKey=payload.viewport_key,
                rois=[],
                status="error",
                message="Current view is not ready for water phantom QA.",
            )

        if spacing_xy is None or not all(np.isfinite(s) and s > 0 for s in spacing_xy):
            return ViewQaWaterAnalyzeResponse(
                viewId=view.view_id, viewportKey=payload.viewport_key, rois=[], status="error",
                message="Physical pixel spacing is required for water phantom QA.",
            )
        sx, sy = spacing_xy
        enabled = {str(metric).strip().lower() for metric in payload.metrics}
        air_only = enabled == {"air"}
        detected = self._detect_water_phantom_geometry(source_pixels, spacing_xy)
        sample = None
        if view.view_type == "Stack":
            uid = getattr(slice_context, "sop_instance_uid", None)
            inverse = np.linalg.inv(image_transform.matrix) @ np.diag([canvas_width, canvas_height, 1])
            sample = QaWaterSamplePayload(
                sourceFingerprint=qa_source_fingerprint(source_dataset, source_pixels, spacing_xy, domain="air-qa-hu-v1"),
                sourceSize=(image_width, image_height),
                index=view.current_index, spacingXY=spacing_xy, phantomDiameterMm=detected[2]*2 if detected else None,
                calculatedAt=datetime.now(timezone.utc).isoformat(),
                sourceSlice=QaStackSliceIdentity(index=view.current_index, seriesId=view.series_id, sopInstanceUid=uid) if uid else None,
                normalizedToPixel=tuple(inverse[:2].T.ravel()),
            )
        if payload.air_placement is not None or payload.air_placements is not None:
            circles = ([(p.id, p) for p in payload.air_placements] if payload.air_placements is not None
                       else [("air", payload.air_placement)])
            rois, rows = [], []
            for key, placement in circles:
                x, y = placement.center
                radius = placement.diameter_mm / 2
                reason = None
                if not (radius <= x*sx <= (image_width-1)*sx-radius and radius <= y*sy <= (image_height-1)*sy-radius):
                    reason = "The air ROI extends outside the source image."
                elif detected and np.hypot((x-detected[0])*sx, (y-detected[1])*sy) < detected[2]+radius:
                    reason = "The air ROI overlaps the detected phantom."
                else:
                    values = self._circular_roi_values(source_pixels, x, y, radius, spacing_xy)
                    if not values.size:
                        reason = "The air ROI requires at least 16 pixels and all samples must be valid."
                    elif np.ptp(values) == 0:
                        reason = "Constant samples cannot be distinguished from unmarked padding."
                if reason:
                    return ViewQaWaterAnalyzeResponse(viewId=view.view_id, viewportKey=payload.viewport_key,
                        sample=sample, status="error", rois=[], message=reason)
                label = "Air" if key == "air" else f"Air {key[4:]}"
                rois.append(self._build_roi_payload(key, label, "air", x, y, radius/sx, radius/sy,
                                                    image_transform, canvas_width, canvas_height))
                rows.append(QaNamedAirMetricsPayload(id=key, mean=round(float(values.mean()), 2),
                    stdDev=round(float(values.std()), 2), sampleCount=values.size, diameterMm=placement.diameter_mm))
            return ViewQaWaterAnalyzeResponse(viewId=view.view_id, viewportKey=payload.viewport_key,
                sample=sample, status="ready", rois=rois, metrics=QaWaterMetricsPayload(
                    air=rows[0] if len(rows) == 1 else None,
                    airRois=rows if payload.air_placements is not None else None))
        if detected is None:
            return ViewQaWaterAnalyzeResponse(
                viewId=view.view_id,
                viewportKey=payload.viewport_key,
                rois=[],
                sample=sample if air_only else None,
                status="error",
                message=("Automatic external air placement requires an identifiable phantom boundary."
                         if air_only else "No water phantom contour was detected in the current image."),
            )

        center_x, center_y, phantom_radius = detected
        geometry = payload.water_geometry
        water_roi_radius = geometry.water_diameter_mm / 2 if geometry and geometry.water_diameter_mm else phantom_radius * 0.1
        noise_radius = geometry.noise_diameter_mm / 2 if geometry and geometry.noise_diameter_mm else phantom_radius * 0.4
        peripheral_distance = phantom_radius - water_roi_radius - (geometry.edge_clearance_mm if geometry else 10.)
        reason = None
        if "uniformity" in enabled and peripheral_distance < 2 * water_roi_radius:
            reason = "Five separate water ROIs do not fit with this diameter and edge clearance."
        elif "accuracy" in enabled and water_roi_radius > phantom_radius:
            reason = "The center ROI diameter exceeds the detected phantom diameter."
        elif "noise" in enabled and noise_radius > phantom_radius:
            reason = "The noise ROI diameter exceeds the detected phantom diameter."
        if reason:
            return ViewQaWaterAnalyzeResponse(viewId=view.view_id, viewportKey=payload.viewport_key,
                sample=sample, rois=[], status="error", message=reason)
        water_positions = (
            ("center", "Center", center_x, center_y),
            ("top", "Top", center_x, center_y - peripheral_distance / sy),
            ("right", "Right", center_x + peripheral_distance / sx, center_y),
            ("bottom", "Bottom", center_x, center_y + peripheral_distance / sy),
            ("left", "Left", center_x - peripheral_distance / sx, center_y),
        )

        roi_sources: list[RoiSource] = [] if air_only else [
            (roi_id, label, "water", x, y, water_roi_radius)
            for roi_id, label, x, y in water_positions
            if "uniformity" in enabled or ("accuracy" in enabled and roi_id == "center")
        ]
        air_metrics = None
        if "air" in enabled and view.view_type == "Stack":
            air = self._find_external_air(source_pixels, spacing_xy, detected)
            if air is not None:
                air_x, air_y, air_metrics = air
                roi_sources.append(("air", "Air", "air", air_x, air_y, air_metrics.diameter_mm / 2))
        if "noise" in enabled:
            roi_sources.append(("noise", "Noise", "noise", center_x, center_y, noise_radius))
        if payload.water_placements:
            edits = {p.id: p for p in payload.water_placements}
            roi_sources = [
                (key, label, kind, *edits[key].center, edits[key].diameter_mm / 2)
                if key in edits else (key, label, kind, x, y, radius)
                for key, label, kind, x, y, radius in roi_sources
            ]
            water_disks = []
            for key, _, kind, x, y, radius in roi_sources:
                if kind == "air":
                    continue
                if np.hypot((x-center_x)*sx, (y-center_y)*sy) + radius > phantom_radius + 1e-6:
                    reason = "The edited ROI extends outside the detected water phantom."
                elif kind == "water" and any(np.hypot((x-u)*sx, (y-v)*sy) < radius+r-1e-6 for u,v,r in water_disks):
                    reason = "Uniformity ROIs must not overlap."
                elif key in edits and not self._circular_roi_values(source_pixels, x, y, radius, spacing_xy).size:
                    reason = "The edited ROI requires at least 16 pixels and all samples must be valid."
                if reason:
                    return ViewQaWaterAnalyzeResponse(viewId=view.view_id, viewportKey=payload.viewport_key,
                        sample=sample, rois=[], status="error", message=reason)
                if kind == "water":
                    water_disks.append((x, y, radius))
        rois = [
            self._build_roi_payload(
                roi_id,
                label,
                kind,
                x,
                y,
                radius / sx,
                radius / sy,
                image_transform,
                canvas_width,
                canvas_height,
            )
            for roi_id, label, kind, x, y, radius in roi_sources
        ]
        metrics = QaWaterMetricsPayload() if air_only else self._build_metrics(
            source_pixels,
            roi_sources,
            spacing_xy=spacing_xy,
            enabled_metrics=enabled,
        )
        metrics.air = air_metrics
        missing = {key for key in enabled & {"accuracy", "noise", "uniformity", "air"} if getattr(metrics, key) is None}
        message = None
        if "accuracy" in missing:
            message = "Accuracy requires a complete center ROI with at least 16 finite samples."
        elif "noise" in missing:
            message = "Noise requires a complete ROI with at least 16 finite samples."
        elif "uniformity" in missing:
            message = "Uniformity requires valid samples in the center and all four peripheral ROIs."
        elif "air" in missing:
            message = "No reliable external air ROI was found on this source slice."
        return ViewQaWaterAnalyzeResponse(
            viewId=view.view_id,
            viewportKey=payload.viewport_key,
            rois=rois,
            metrics=metrics,
            sample=sample,
            status="error" if missing and missing == enabled else "ready",
            message=message,
        )

    @classmethod
    def _find_external_air(
        cls, pixels: np.ndarray, spacing_xy: tuple[float, float], phantom: tuple[float, float, float]
    ) -> tuple[float, float, QaAirMetricsPayload] | None:
        cx, cy, phantom_radius = phantom
        sx, sy = spacing_xy
        height, width = pixels.shape
        radius, margin = 10.0, 3.0
        rows, cols = np.ogrid[:height, :width]
        air = (pixels >= -1200) & (pixels <= -700)
        air &= np.hypot((cols - cx) * sx, (rows - cy) * sy) >= phantom_radius + margin
        if not air.any() or np.ptp(pixels[air]) < 1:
            return None

        # An integral image tests the entire clearance rectangle in constant time.
        # Rank by geometry, never by which candidate measures closest to -1000 HU.
        integral = np.pad(~air, ((1, 0), (1, 0))).cumsum(0, dtype=np.int64).cumsum(1)
        rx, ry = (radius + margin) / sx, (radius + margin) / sy
        xs = np.arange(int(np.ceil(rx)), width - int(np.ceil(rx)), max(1, round(3 / sx)))
        ys = np.arange(int(np.ceil(ry)), height - int(np.ceil(ry)), max(1, round(3 / sy)))
        x, y = (v.ravel() for v in np.meshgrid(xs, ys))
        x0, x1 = np.floor(x - rx).astype(int), np.ceil(x + rx).astype(int) + 1
        y0, y1 = np.floor(y - ry).astype(int), np.ceil(y + ry).astype(int) + 1
        good = integral[y1, x1] + integral[y0, x0] == integral[y1, x0] + integral[y0, x1]
        x, y = x[good], y[good]
        clearance = np.minimum.reduce((x*sx, (width-1-x)*sx, y*sy, (height-1-y)*sy,
                                       np.hypot((x-cx)*sx, (y-cy)*sy) - phantom_radius))
        for i in np.argsort(-clearance, kind="stable"):
            values = cls._circular_roi_values(pixels, x[i], y[i], radius, spacing_xy)
            if values.size < 16 or np.ptp(values) < 1:
                continue
            std_dev = float(values.std())
            if std_dev >= .25:
                return float(x[i]), float(y[i]), QaAirMetricsPayload(
                    mean=round(float(values.mean()), 2), stdDev=round(std_dev, 2),
                    diameterMm=2 * radius, sampleCount=values.size,
                )
        return None

    @staticmethod
    def _circular_roi_values(
        source_pixels: np.ndarray,
        center_x: float,
        center_y: float,
        radius: float,
        spacing_xy: tuple[float, float],
    ) -> np.ndarray:
        height, width = source_pixels.shape[:2]
        sx, sy = spacing_xy
        min_x, max_x = int(np.ceil(center_x - radius / sx)), int(np.floor(center_x + radius / sx))
        min_y, max_y = int(np.ceil(center_y - radius / sy)), int(np.floor(center_y + radius / sy))
        if min_x < 0 or min_y < 0 or max_x >= width or max_y >= height:
            return np.empty(0, dtype=np.float64)

        y_grid, x_grid = np.ogrid[min_y : max_y + 1, min_x : max_x + 1]
        mask = ((x_grid - center_x) * sx) ** 2 + ((y_grid - center_y) * sy) ** 2 <= radius ** 2
        values = np.asarray(source_pixels[min_y : max_y + 1, min_x : max_x + 1], dtype=np.float64)[mask]
        return values if values.size >= 16 and np.isfinite(values).all() else np.empty(0, dtype=np.float64)

    def _build_metrics(
        self,
        source_pixels: np.ndarray,
        roi_sources: list[RoiSource],
        *,
        spacing_xy: tuple[float, float],
        enabled_metrics: set[str],
    ) -> QaWaterMetricsPayload:
        stats_by_id: dict[str, tuple[float, float, int]] = {}
        for roi_id, _, _, x, y, radius in roi_sources:
            if roi_id != "air":
                values = self._circular_roi_values(source_pixels, x, y, radius, spacing_xy)
                stats_by_id[roi_id] = (float(values.mean()), float(values.std()), values.size) if values.size else (0., 0., 0)
        center_mean, _, center_count = stats_by_id.get("center", (0., 0., 0))
        peripheral_means = [
            stats_by_id[roi_id][0]
            for roi_id in ("top", "right", "bottom", "left")
            if roi_id in stats_by_id and stats_by_id[roi_id][2] > 0
        ]
        metrics = QaWaterMetricsPayload()
        water_roi_stats = [
            self._build_roi_stats_payload(
                roi_id,
                label,
                kind,
                radius,
                stats_by_id[roi_id],
                center_mean=center_mean,
            )
            for roi_id, label, kind, _, _, radius in roi_sources
            if kind == "water" and roi_id in stats_by_id and stats_by_id[roi_id][2] > 0
        ]

        if "accuracy" in enabled_metrics and center_count:
            metrics.accuracy = QaWaterAccuracyMetricsPayload(
                centerMean=round(center_mean, 2),
                deviationHu=round(center_mean, 2),
                targetHu=0.0,
                unit="HU",
            )
        if "uniformity" in enabled_metrics and center_count and len(peripheral_means) == 4:
            max_deviation = max(abs(mean - center_mean) for mean in peripheral_means)
            means = [center_mean, *peripheral_means]
            metrics.uniformity = QaWaterUniformityMetricsPayload(
                centerMean=round(center_mean, 2),
                maxDeviation=round(max_deviation, 2),
                consistencyRange=round(max(means) - min(means), 2),
                horizontalDifference=round(abs(stats_by_id["left"][0] - stats_by_id["right"][0]), 2),
                verticalDifference=round(abs(stats_by_id["top"][0] - stats_by_id["bottom"][0]), 2),
                peripheralMeans=[round(mean, 2) for mean in peripheral_means],
                roiStats=water_roi_stats,
                unit="HU",
            )
        if "noise" in stats_by_id and stats_by_id["noise"][2]:
            _, std_dev, count = stats_by_id["noise"]
            metrics.noise = QaWaterNoiseMetricsPayload(
                stdDev=round(std_dev, 2),
                sampleCount=count,
                diameterMm=round(2 * next(r for key, _, _, _, _, r in roi_sources if key == "noise"), 3),
                noisePercent=round(std_dev / 10, 4),
                unit="HU",
            )

        return metrics

    @staticmethod
    def _build_roi_stats_payload(
        roi_id: str,
        label: str,
        kind: str,
        radius: float,
        stats: tuple[float, float, int],
        *,
        center_mean: float,
    ) -> QaWaterRoiStatsPayload:
        mean, std_dev, sample_count = stats
        width = height = 2 * radius
        area = np.pi * radius**2

        return QaWaterRoiStatsPayload(
            id=roi_id,
            label=label,
            kind=kind,
            area=round(area, 2),
            width=round(width, 2),
            height=round(height, 2),
            mean=round(mean, 2),
            stdDev=round(std_dev, 2),
            sampleCount=sample_count,
            deviationFromCenter=round(mean - center_mean, 2) if roi_id != "center" else 0.0,
            sizeUnit="mm",
            areaUnit="mm2",
            unit="HU",
        )

    @staticmethod
    def _detect_water_phantom_geometry(
        source_pixels: np.ndarray, spacing_xy: tuple[float, float]
    ) -> tuple[float, float, float] | None:
        """Fit an unclipped outer rim in mm; return center pixels and radius mm."""
        ndimage = _get_ndimage()
        sx, sy = spacing_xy
        labels, count = ndimage.label((source_pixels > -300) & (source_pixels < 300))
        if not count:
            return None
        sizes = np.bincount(labels.ravel())[1:]
        candidates = []
        for index in np.argsort(sizes)[-5:][::-1]:
            if sizes[index] * sx * sy < np.pi * 20**2:
                continue
            component = ndimage.binary_fill_holes(labels == index + 1)
            yy, xx = np.nonzero(component & ~ndimage.binary_erosion(component))
            if xx.min() == 0 or yy.min() == 0 or xx.max() == labels.shape[1]-1 or yy.max() == labels.shape[0]-1:
                continue
            points = np.column_stack((xx * sx, yy * sy))
            origin = points.mean(axis=0)
            local = points - origin
            fit, _, rank, _ = np.linalg.lstsq(
                np.column_stack((2 * local, np.ones(len(xx)))), (local**2).sum(axis=1), rcond=None
            )
            if rank < 3:
                continue
            center = fit[:2] + origin
            distances = np.linalg.norm(points - center, axis=1)
            radius = float(np.sqrt(np.mean(distances**2)))
            if radius < 20 or np.quantile(abs(distances - radius), .95) > max(1.5, 1.5 * max(sx, sy)):
                continue
            x, y = center / spacing_xy
            rows, cols = np.ogrid[:labels.shape[0], :labels.shape[1]]
            core = source_pixels[((cols-x)*sx)**2 + ((rows-y)*sy)**2 <= (.7*radius)**2]
            core = core[np.isfinite(core)]
            if core.size >= 64 and abs(np.median(core)) <= 80 and np.mean(abs(core) < 150) >= .9:
                candidates.append((float(x), float(y), radius))
        candidates.sort(key=lambda item: item[2], reverse=True)
        if not candidates or (len(candidates) > 1 and candidates[1][2] > .85 * candidates[0][2]):
            return None
        return candidates[0]

    @staticmethod
    def _build_roi_payload(
        roi_id: str,
        label: str,
        kind: str,
        center_x: float,
        center_y: float,
        radius_x: float,
        radius_y: float,
        image_transform: Any,
        canvas_width: int,
        canvas_height: int,
    ) -> QaWaterRoiPayload:
        matrix = image_transform.matrix
        canvas_center = matrix @ np.asarray([center_x, center_y, 1.0], dtype=np.float64)
        canvas_edge_x = matrix @ np.asarray([center_x + radius_x, center_y, 1.0], dtype=np.float64)
        canvas_edge_y = matrix @ np.asarray([center_x, center_y + radius_y, 1.0], dtype=np.float64)
        width = max(float(canvas_width), 1.0)
        height = max(float(canvas_height), 1.0)
        screen_radius = (
            float(np.hypot(canvas_edge_x[0] - canvas_center[0], canvas_edge_x[1] - canvas_center[1]))
            + float(np.hypot(canvas_edge_y[0] - canvas_center[0], canvas_edge_y[1] - canvas_center[1]))
        ) / 2.0

        return QaWaterRoiPayload(
            sourceCenter=(center_x, center_y),
            sourceRadii=(radius_x, radius_y),
            id=roi_id,
            label=label,
            kind=kind,
            center={
                "x": float(canvas_center[0]) / width,
                "y": float(canvas_center[1]) / height,
            },
            radius=max(0.0, min(1.0, screen_radius / max(min(width, height), 1.0))),
            axisX=((canvas_edge_x[0]-canvas_center[0])/width, (canvas_edge_x[1]-canvas_center[1])/height),
            axisY=((canvas_edge_y[0]-canvas_center[0])/width, (canvas_edge_y[1]-canvas_center[1])/height),
        )
