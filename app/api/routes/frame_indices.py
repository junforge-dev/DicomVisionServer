import re

from fastapi import APIRouter, Depends, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute

from app.api.workspace import get_request_workspace_id
from app.schemas.workspace import DICOM_UID_PATTERN, FrameIndicesRequest, FrameIndicesResponse
from app.services.series_registry import series_registry


class _FrameIndicesRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def redacted(request):
            try:
                return await handle(request)
            except RequestValidationError:
                # The default 422 contains input values and caller-supplied field names.
                raise HTTPException(422, "Invalid frame indices request") from None

        return redacted


router = APIRouter(route_class=_FrameIndicesRoute)
_UID = re.compile(DICOM_UID_PATTERN)


@router.post("/frame-indices", summary="Resolve registered SOP instances to zero-based frame indices")
def frame_indices(payload: FrameIndicesRequest,
                  workspace_id: str = Depends(get_request_workspace_id)) -> FrameIndicesResponse:
    with series_registry.publication_guard():
        series = series_registry.get(payload.series_id, workspace_id)
        if series.is_virtual or not series.is_image_series or not series.instances:
            raise HTTPException(422, "A nonvirtual registered image stack is required")

        by_uid: dict[str, int] = {}
        for index, instance in enumerate(series.instances):
            uid = instance.sop_instance_uid
            frames = instance.number_of_frames
            if (not isinstance(uid, str) or len(uid) > 64 or not _UID.fullmatch(uid) or uid in by_uid
                    or (frames is not None and (type(frames) is not int or frames != 1))):
                raise HTTPException(422, "Series has no unambiguous single-frame mapping")
            by_uid[uid] = index
        try:
            indices = [by_uid[uid] for uid in payload.sop_instance_uids]
        except KeyError:
            raise HTTPException(422, "Requested SOP instance not found in series") from None
        return FrameIndicesResponse(seriesId=series.series_id, indices=indices)
