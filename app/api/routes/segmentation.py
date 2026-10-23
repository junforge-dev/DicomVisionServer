import base64
from dataclasses import asdict

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from app.api.local_ai_access import LocalAiAccess, require_local_ai_access
from app.models.segmentation import SegmentationValidationError
from app.schemas.segmentation import MaskSliceRequest, MaskSliceResponse, MaskListResponse, MaskDescriptorResponse
from app.services.segmentation.sampling import mask_sampling
from app.schemas.segmentation import StrokeRequest, MaskEditRequest, MaskStyleRequest, EditTargetRequest, MaskCommandResponse
from app.services.segmentation.editing import execute
from app.schemas.segmentation import MaskStatsStatusResponse
from app.services.segmentation.editing import request_statistics

router = APIRouter(prefix='/segmentation', tags=['segmentation'], dependencies=[Depends(require_local_ai_access)])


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
    key, collection, epoch, ref = _call(mask_sampling.descriptor, request.app, access,
                                      view_id, confirmation_id, frame_id, expected_geometry_revision)
    return dict(source_key=key, collection_revision=collection.revision, mask_epoch=epoch,
                masks=[_metadata(mask) for mask in collection.masks],
                confirmation_id=ref.confirmation_id, frame_id=ref.frame_id,
                sample_id=ref.sample_id, geometry_revision=ref.geometry_revision)


def _edit(action, payload, request, response, access):
    response.headers['Cache-Control'] = 'no-store'
    result = _call(execute, request.app, access, payload, action)
    return dict(id=result.id, source_key=result.source_key, collection_revision=result.collection_revision,
                mask_ids=[c.mask_id for c in result.changes], masks=[_metadata(m) for m in result.masks],
                mask_epoch=result.mask_epoch)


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
