"""Short history of lossless socket stills; the view registry serializes cache access."""

from dataclasses import dataclass
from secrets import token_urlsafe

from fastapi import HTTPException
from pydantic import BaseModel, Field
from pydantic_core import to_json

from app.schemas.dicom import CornerInfoPayload
from app.schemas.view import AnnotationOverlayPayload, MeasurementOverlayPayload, ViewExportOverlaysPayload
from app.schemas.view import MprMipConfig
from app.services.mpr_projection import SlabCapture, describe_slab


class FrameOverlays(BaseModel):
    measurements: list[MeasurementOverlayPayload]
    annotations: list[AnnotationOverlayPayload]
    corner_info: CornerInfoPayload | None = Field(alias="cornerInfo")

    def select(self, requested: ViewExportOverlaysPayload, frame_token: str) -> "FrameOverlays":
        # Request geometry/labels can be from a later render. Only use selectors.
        measurements = {(m.measurement_id, m.tool_type): m for m in self.measurements}
        annotations = {(a.annotation_id, a.tool_type): a for a in self.annotations}
        try:
            chosen_m = [measurements[m.measurement_id, m.tool_type] for m in requested.measurements]
            chosen_a = [annotations[a.annotation_id, a.tool_type] for a in requested.annotations]
        except KeyError:
            raise HTTPException(409, "Requested overlay is not in the captured frame") from None
        corners = requested.corner_info
        if requested.corner_info_frame_token is not None:
            # As with a numeric snapshot, the stage owns the displayed text. Its
            # independently captured source must still match the authorized base.
            if requested.corner_info_frame_token != frame_token:
                raise HTTPException(409, "Presented corner text belongs to a different frame")
        elif corners is not None:
            # Older token callers can select or regroup server-authored lines,
            # but cannot supply unbound display text or silently lose a line.
            positions = ("top_left", "top_right", "bottom_left", "bottom_right")
            source = self.corner_info or CornerInfoPayload()
            groups = [getattr(source, pos) for pos in positions] + list(source.tags.values())
            available = {line.strip() for group in groups for value in group for line in value.splitlines()}
            if any(line.strip() not in available for pos in positions for line in getattr(corners, pos) if line.strip()):
                raise HTTPException(409, "Display corner text requires matching presented-frame provenance")
        return FrameOverlays(measurements=chosen_m, annotations=chosen_a, cornerInfo=corners)


@dataclass(frozen=True)
class ExportFrame:
    view_id: str
    image_format: str
    image_bytes: bytes
    overlay_json: bytes
    slab: SlabCapture | None = None

    @property
    def cost(self) -> int:
        return len(self.image_bytes) + len(self.overlay_json)

    @classmethod
    def from_still(cls, view_id, payload, data):
        if payload.get("viewId") != view_id or payload.get("renderIntent") != "full":
            return None
        fmt = payload.get("imageFormat")
        # These are the two lossless containers emitted by our still encoders.
        if not ((fmt == "png" and data.startswith(b"\x89PNG\r\n\x1a\n"))
                or (fmt == "webp" and data[:4] == b"RIFF" and data[8:16] == b"WEBPVP8L")):
            return None
        overlays = to_json({"measurements": payload.get("measurements", []),
                            "annotations": payload.get("annotations", []),
                            "cornerInfo": payload.get("cornerInfo")})
        # The user can export this still after selecting another projection.
        # Store the server's own pane and slab description with its pixels.
        plane, config = payload.get("mprPlane"), payload.get("mprMipConfig")
        slab = None
        if plane and config and config.get("enabled"):
            slab = describe_slab(plane.get("viewport", ""), MprMipConfig.model_validate(config))
        return cls(view_id, fmt, data, overlays, slab)


class ExportFrameCache:
    def __init__(self, *, per_view=3, max_entries=64, max_bytes=64 * 1024 * 1024):
        self.per_view = per_view
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.frames: dict[str, ExportFrame] = {}
        self.used_bytes = 0

    def _remove(self, token: str) -> None:
        self.used_bytes -= self.frames.pop(token).cost

    def discard_view(self, view_id: str) -> None:
        for token in self._tokens_for(view_id):
            self._remove(token)

    def _tokens_for(self, view_id: str) -> list[str]:
        return [token for token, frame in self.frames.items() if frame.view_id == view_id]

    def put(self, frame: ExportFrame) -> str | None:
        if frame.cost > self.max_bytes:
            return None
        owned = self._tokens_for(frame.view_id)
        if len(owned) >= self.per_view:
            self._remove(owned[0])
        while len(self.frames) >= self.max_entries or self.used_bytes + frame.cost > self.max_bytes:
            self._remove(next(iter(self.frames)))
        token = token_urlsafe(24)
        self.frames[token] = frame
        self.used_bytes += frame.cost
        return token
