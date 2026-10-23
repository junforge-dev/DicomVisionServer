from fastapi import APIRouter, Depends, HTTPException, Request, Response
from starlette.concurrency import run_in_threadpool

from app.api.local_ai_access import (
    LocalAiAccess, local_ai_access_guard, local_ai_operation, require_local_ai_access,
)
from app.schemas.local_ai import (LocalAiCapabilitiesResponse, LocalAiStartRequest,
    LocalAiApplyRequest, LocalAiJobResponse, LocalAiTargetResponse, LocalAiApplyResponse)
from app.models.segmentation import SegmentationValidationError
from app.services.local_ai.environment import LocalAiCapabilities, probe_environment
from app.services.local_ai.process import WorkerBusy, WorkerCancelled, WorkerCleanupError

router = APIRouter(prefix='/ai', tags=['local-ai'], dependencies=[Depends(require_local_ai_access)])


@router.get('/capabilities', response_model=LocalAiCapabilitiesResponse)
async def capabilities(request: Request, response: Response, access: LocalAiAccess = Depends(require_local_ai_access)):
    response.headers['Cache-Control'] = 'no-store'
    with local_ai_access_guard(request.app, access) as state:
        cached = state.capabilities
        if cached is not None and cached.config_generation == state.config.generation:
            return cached
        return LocalAiCapabilities(state.config.generation, None, (), (), False, 'not_probed')


def _probe_authorized(request: Request, access: LocalAiAccess):
    # This executes inside the worker thread, not before the threadpool queue.
    with local_ai_operation(request.app, access) as cancel:
        return probe_environment(access._config, cancel=cancel,
                                 admission=lambda: local_ai_access_guard(request.app, access))


@router.post('/probe', response_model=LocalAiCapabilitiesResponse)
async def probe(request: Request, response: Response, access: LocalAiAccess = Depends(require_local_ai_access)):
    response.headers['Cache-Control'] = 'no-store'
    # This endpoint has no public settings or runtime arguments.
    if request.headers.get('content-length', '0') != '0' or request.headers.get('transfer-encoding'):
        raise HTTPException(400, 'local_ai_invalid_request')
    with local_ai_access_guard(request.app, access) as state:
        state.capabilities = None
    try:
        result = await run_in_threadpool(_probe_authorized, request, access)
    except HTTPException:
        raise
    except WorkerCancelled:
        with local_ai_access_guard(request.app, access):
            raise HTTPException(503, 'local_ai_probe_cancelled') from None
    except WorkerCleanupError:
        raise HTTPException(503, 'local_ai_cleanup_failed') from None
    except Exception:
        raise HTTPException(503, 'local_ai_probe_failed') from None
    with local_ai_access_guard(request.app, access) as state:
        if result.config_generation != access._config.generation:
            raise HTTPException(409, 'local_ai_stale_configuration')
        state.capabilities = result
        return result


def _jobs(request, response):
    response.headers['Cache-Control'] = 'no-store'
    service = getattr(request.app.state, 'local_ai_jobs', None)
    if service is None:
        raise HTTPException(503, 'local_ai_unavailable')
    return service


def _job_call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except HTTPException:
        raise
    except WorkerBusy:
        raise HTTPException(409, 'local_ai_busy') from None
    except WorkerCleanupError:
        raise HTTPException(503, 'local_ai_cleanup_failed') from None
    except SegmentationValidationError as exc:
        raise HTTPException(409, exc.code) from None
    except Exception:
        raise HTTPException(503, 'local_ai_job_failed') from None


@router.get('/targets/{view_id}', response_model=LocalAiTargetResponse)
def target(view_id: str, request: Request, response: Response,
           access: LocalAiAccess = Depends(require_local_ai_access)):
    return _job_call(_jobs(request, response).target, access, view_id)


@router.post('/jobs', response_model=LocalAiJobResponse, status_code=202)
def start_job(payload: LocalAiStartRequest, request: Request, response: Response,
              access: LocalAiAccess = Depends(require_local_ai_access)):
    return _job_call(_jobs(request, response).start, access, payload)


@router.get('/jobs/{job_id}', response_model=LocalAiJobResponse)
def get_job(job_id: str, request: Request, response: Response,
            access: LocalAiAccess = Depends(require_local_ai_access)):
    return _job_call(_jobs(request, response).get, access, job_id)


@router.post('/jobs/{job_id}/cancel', response_model=LocalAiJobResponse)
def cancel_job(job_id: str, request: Request, response: Response,
               access: LocalAiAccess = Depends(require_local_ai_access)):
    return _job_call(_jobs(request, response).cancel, access, job_id)


@router.post('/jobs/{job_id}/discard', response_model=LocalAiJobResponse)
def discard_job(job_id: str, request: Request, response: Response,
                access: LocalAiAccess = Depends(require_local_ai_access)):
    return _job_call(_jobs(request, response).discard, access, job_id)


@router.post('/jobs/{job_id}/apply', response_model=LocalAiApplyResponse)
def apply_job(job_id: str, payload: LocalAiApplyRequest, request: Request, response: Response,
              access: LocalAiAccess = Depends(require_local_ai_access)):
    transaction = _job_call(_jobs(request, response).apply, access, job_id, **payload.model_dump())
    return dict(id=transaction.id, source_key=transaction.source_key,
                mask_ids=tuple(change.mask_id for change in transaction.changes))
