import asyncio
import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from io import BytesIO
from threading import BoundedSemaphore

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.routing import APIRoute
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.api.local_ai_access import LocalAiAccess, require_local_ai_access
from app.models.segmentation import SegmentationValidationError
from app.schemas.segmentation import MaskSliceRequest, MaskSliceResponse, MaskListResponse, MaskDescriptorResponse
from app.services.segmentation.sampling import mask_sampling
from app.schemas.segmentation import StrokeRequest, MaskEditRequest, MaskStyleRequest, EditTargetRequest, MaskCommandResponse
from app.services.segmentation.editing import execute
from app.schemas.segmentation import MaskArchiveExportRequest, MaskArchiveImportResponse
from app.services.segmentation.archive import export_archive, import_archive
from app.services.segmentation.mask_archive import MAX_ARCHIVE_BYTES
from app.services.workspace_activity import workspace_activity_service
from app.schemas.segmentation import MaskStatsStatusResponse
from app.services.segmentation.editing import request_statistics, request_radiomics, request_nodules
from app.schemas.segmentation import NoduleDetectionReport, NoduleDetectionRequest, RadiomicsReport
from app.schemas.segmentation import NoduleMaskRequest, NoduleMaskResponse
from app.services.segmentation.nodule_masks import open_candidate_mask
from app.services.local_ai.process import WorkerBusy, WorkerCancelled, WorkerCleanupError, WorkerTimeout

router = APIRouter(prefix='/segmentation', tags=['segmentation'], dependencies=[Depends(require_local_ai_access)])

# A single decoded archive can occupy the full workspace mask budget.
_archive_slot = BoundedSemaphore(1)
_archive_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix='mask-archive')


class _ArchiveRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()
        exporting = self.path.endswith('/export')

        async def admitted(request):
            # FastAPI reads model bodies before running dependencies. Authorize and reserve first.
            request.state.archive_access = await run_in_threadpool(require_local_ai_access, request)
            if not _archive_slot.acquire(blocking=False):
                raise HTTPException(409, 'mask-archive-busy')
            try:
                bounded = _bounded_archive_request(request, exporting)
                return await handle(bounded)
            finally:
                future = getattr(request.state, 'archive_work', None)
                if future is None:
                    _archive_slot.release()
                else:
                    del request.state.archive_work
                    # A cancelled HTTP waiter cannot free a still-running native worker's capacity.
                    future.add_done_callback(lambda _: _archive_slot.release())
        return admitted


archive_router = APIRouter(route_class=_ArchiveRoute)


def _call(function, *args):
    try:
        return function(*args)
    except SegmentationValidationError as exc:
        raise HTTPException(409, exc.code) from None
    except HTTPException as exc:
        if exc.status_code == 404:
            raise HTTPException(409, 'source-not-current') from None
        raise
    except OSError:
        raise HTTPException(409, 'source-not-current') from None


@router.post('/slice', response_model=MaskSliceResponse)
def sample(payload: MaskSliceRequest, request: Request, response: Response,
           access: LocalAiAccess = Depends(require_local_ai_access)):
    response.headers['Cache-Control'] = 'no-store'
    result = _call(mask_sampling.sample, request.app, access, payload)
    body = asdict(result)
    body['layers'] = [dict(mask_id=layer.mask_id, mask_revision=layer.mask_revision,
                          data_base64=base64.b64encode(layer.data).decode('ascii')) for layer in result.layers]
    return body


@router.get('/masks/{view_id}', response_model=MaskListResponse)
def list_masks(view_id: str, request: Request, response: Response,
               expected_source_revision: str = Query(min_length=1, max_length=128),
               access: LocalAiAccess = Depends(require_local_ai_access)):
    response.headers['Cache-Control'] = 'no-store'
    source_key, collection = _call(mask_sampling.list, request.app, access, view_id, expected_source_revision)
    masks = []
    for mask in collection.masks:
        provenance = mask.provenance
        masks.append(dict(id=mask.id, organ_code=mask.organ_code, label=mask.label, color=mask.color,
                          visible=mask.visible, revision=mask.revision, provenance=dict(
                              engine=provenance.engine, model=provenance.model, versions=dict(provenance.versions),
                              device=provenance.device, created_at=provenance.created_at,
                              manually_edited=provenance.manually_edited)))
    return dict(source_key=source_key, collection_revision=collection.revision, masks=masks)


def _metadata(mask):
    p = mask.provenance
    return dict(id=mask.id, organ_code=mask.organ_code, label=mask.label, color=mask.color,
                visible=mask.visible, revision=mask.revision, provenance=dict(
                    engine=p.engine, model=p.model, versions=dict(p.versions), device=p.device,
                    created_at=p.created_at, manually_edited=p.manually_edited))


@router.get('/descriptor/{view_id}', response_model=MaskDescriptorResponse)
def descriptor(view_id: str, request: Request, response: Response,
               confirmation_id: str = Query(min_length=1, max_length=128),
               frame_id: str = Query(min_length=1, max_length=128),
               expected_geometry_revision: int = Query(ge=0),
               access: LocalAiAccess = Depends(require_local_ai_access)):
    response.headers['Cache-Control'] = 'no-store'
    key, collection, epoch, ref, (undo, redo) = _call(mask_sampling.descriptor, request.app, access,
                                                      view_id, confirmation_id, frame_id, expected_geometry_revision)
    return dict(source_key=key, collection_revision=collection.revision, mask_epoch=epoch, can_undo=undo, can_redo=redo,
                masks=[_metadata(mask) for mask in collection.masks],
                confirmation_id=ref.confirmation_id, frame_id=ref.frame_id,
                sample_id=ref.sample_id, geometry_revision=ref.geometry_revision)


def _edit(action, payload, request, response, access):
    response.headers['Cache-Control'] = 'no-store'
    result = _call(execute, request.app, access, payload, action)
    return _command_response(result)


def _command_response(result):
    return dict(id=result.id, source_key=result.source_key, collection_revision=result.collection_revision,
                mask_ids=[c.mask_id for c in result.changes], masks=[_metadata(m) for m in result.masks],
                mask_epoch=result.mask_epoch)


@archive_router.post('/archive/export', response_class=Response,
             responses={200: {'content': {'application/octet-stream': {'schema': {'type':'string','format':'binary'}}}}})
async def archive_export(payload: MaskArchiveExportRequest, request: Request):
    data = await _archive_operation(request, export_archive, payload)
    return Response(data, media_type='application/octet-stream', headers={'Cache-Control':'no-store'})


def _bounded_archive_request(request, exporting):
    limit = 32 * 1024 if exporting else MAX_ARCHIVE_BYTES
    media = 'application/json' if exporting else 'application/octet-stream'
    types = request.headers.getlist('content-type')
    if (len(types) != 1 or types[0].partition(';')[0].strip().lower() != media or
            any(value.lower() != 'identity' for value in request.headers.getlist('content-encoding'))):
        raise HTTPException(415, 'unsupported-archive-encoding')
    lengths = request.headers.getlist('content-length')
    if lengths:
        if len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            raise HTTPException(400, 'invalid-content-length')
        digits = lengths[0].lstrip('0') or '0'
        if len(digits) > len(str(limit)) or int(digits) > limit:
            raise HTTPException(413, 'archive-byte-limit')
    received = 0
    async def receive():
        nonlocal received
        message = await request.receive()
        if message['type'] == 'http.request':
            received += len(message.get('body', b''))
            if received > limit:
                raise HTTPException(413, 'archive-byte-limit')
            if lengths and not message.get('more_body') and received != int(digits):
                raise HTTPException(400, 'invalid-content-length')
        return message
    return Request(request.scope, receive)


async def _archive_operation(request, function, *args):
    future = _archive_worker.submit(_call, function, request.app, request.state.archive_access, *args)
    workspace_activity_service.protect(request.state.archive_access.workspace_id, future)
    request.state.archive_work = future
    return await asyncio.wrap_future(future)


@archive_router.post('/archive/import', response_model=MaskArchiveImportResponse, openapi_extra={
    'requestBody': {'required': True, 'content': {'application/octet-stream': {'schema': {'type':'string','format':'binary'}}}}})
async def archive_import(request: Request, response: Response, target: str = Query(min_length=1, max_length=8192)):
    try:
        payload = EditTargetRequest.model_validate_json(target)
    except ValidationError:
        raise HTTPException(422, 'invalid-archive-target') from None
    with BytesIO() as body:
        async for chunk in request.stream():
            body.write(chunk)
        result, selected = await _archive_operation(request, import_archive, payload, body.getvalue())
    response.headers['Cache-Control'] = 'no-store'
    return {**_command_response(result), 'selected_mask_id': selected}


router.include_router(archive_router)


@router.post('/stroke', response_model=MaskCommandResponse)
def stroke(payload: StrokeRequest, request: Request, response: Response,
           access: LocalAiAccess = Depends(require_local_ai_access)):
    return _edit('stroke', payload, request, response, access)


@router.post('/style', response_model=MaskCommandResponse)
def style(payload: MaskStyleRequest, request: Request, response: Response,
          access: LocalAiAccess = Depends(require_local_ai_access)):
    return _edit('style', payload, request, response, access)


@router.post('/delete', response_model=MaskCommandResponse)
def delete(payload: MaskEditRequest, request: Request, response: Response,
           access: LocalAiAccess = Depends(require_local_ai_access)):
    return _edit('delete', payload, request, response, access)


@router.post('/undo', response_model=MaskCommandResponse)
def undo(payload: EditTargetRequest, request: Request, response: Response,
         access: LocalAiAccess = Depends(require_local_ai_access)):
    return _edit('undo', payload, request, response, access)


@router.post('/redo', response_model=MaskCommandResponse)
def redo(payload: EditTargetRequest, request: Request, response: Response,
         access: LocalAiAccess = Depends(require_local_ai_access)):
    return _edit('redo', payload, request, response, access)


@router.post('/statistics', response_model=MaskStatsStatusResponse)
def statistics(payload: MaskEditRequest, request: Request, response: Response,
               access: LocalAiAccess = Depends(require_local_ai_access)):
    response.headers['Cache-Control'] = 'no-store'
    return _call(request_statistics, request.app, access, payload)


@router.post('/radiomics', response_model=RadiomicsReport)
def radiomics(payload: MaskEditRequest, request: Request, response: Response,
              access: LocalAiAccess = Depends(require_local_ai_access)):
    response.headers['Cache-Control'] = 'no-store'
    return _inference_call(request_radiomics, request.app, access, payload)


@router.post('/nodules', response_model=NoduleDetectionReport)
async def nodules(payload: NoduleDetectionRequest, request: Request, response: Response,
            access: LocalAiAccess = Depends(require_local_ai_access)):
    response.headers['Cache-Control'] = 'no-store'
    from app.api.local_ai_disconnect import run_until_disconnect
    return await run_until_disconnect(request, lambda cancel: _inference_call(
        request_nodules, request.app, access, payload, cancel))


@router.post('/nodules/mask', response_model=NoduleMaskResponse)
def candidate_mask(payload: NoduleMaskRequest, request: Request, response: Response,
                   access: LocalAiAccess = Depends(require_local_ai_access)):
    response.headers['Cache-Control'] = 'no-store'
    return _call(open_candidate_mask, request.app, access, payload)


def _inference_call(function, *args):
    try:
        return _call(function, *args)
    except WorkerBusy:
        raise HTTPException(409, 'local_ai_busy') from None
    except WorkerCancelled:
        raise HTTPException(409, 'local_ai_unavailable') from None
    except WorkerTimeout:
        raise HTTPException(503, 'worker_timeout') from None
    except WorkerCleanupError:
        raise HTTPException(503, 'local_ai_cleanup_failed') from None
