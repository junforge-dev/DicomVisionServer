from fastapi import APIRouter, Depends, HTTPException, Request, Response
from app.api.local_ai_disconnect import run_until_disconnect

from app.api.local_ai_access import (
    LocalAiAccess, local_ai_access_guard, local_ai_operation, require_local_ai_access,
)
from app.schemas.local_ai import (LocalAiCapabilitiesResponse, LocalAiStartRequest,
    LocalAiApplyRequest, LocalAiJobResponse, LocalAiTargetResponse, LocalAiApplyResponse, LocalAiWithdrawalReceipt)
from app.models.segmentation import SegmentationValidationError
from app.services.local_ai.environment import LocalAiCapabilities, probe_environment
from app.services.local_ai.process import WorkerBusy, WorkerCancelled, WorkerCleanupError, WorkerTimeout
from app.schemas.local_ai import NoduleRuntimeResponse, RadiomicsRuntimeResponse
from app.services.local_ai.nodules import probe_runtime as probe_nodule_runtime
from app.services.segmentation.radiomics import probe_runtime

router = APIRouter(prefix='/ai', tags=['local-ai'], dependencies=[Depends(require_local_ai_access)])


@router.get('/capabilities', response_model=LocalAiCapabilitiesResponse)
async def capabilities(request: Request, response: Response, access: LocalAiAccess = Depends(require_local_ai_access)):
    response.headers['Cache-Control'] = 'no-store'
    with local_ai_access_guard(request.app, access) as state:
        cached = state.capabilities
        if cached is not None and cached.config_generation == state.config.generation:
            return cached
        return LocalAiCapabilities(state.config.generation, None, (), (), False, 'not_probed')


def _probe_authorized(request: Request, access: LocalAiAccess, cancel):
    # This executes inside the worker thread, not before the threadpool queue.
    with local_ai_operation(request.app, access, cancel=cancel):
        result = probe_environment(access._config, cancel=cancel,
                                   admission=lambda: local_ai_access_guard(request.app, access))
        if cancel.is_set():
            raise WorkerCancelled('cancelled')
        return result


@router.post('/probe', response_model=LocalAiCapabilitiesResponse)
async def probe(request: Request, response: Response, access: LocalAiAccess = Depends(require_local_ai_access)):
    response.headers['Cache-Control'] = 'no-store'
    # This endpoint has no public settings or runtime arguments.
    if request.headers.get('content-length', '0') != '0' or request.headers.get('transfer-encoding'):
        raise HTTPException(400, 'local_ai_invalid_request')
    with local_ai_access_guard(request.app, access) as state:
        state.capabilities = None
    try:
        result = await run_until_disconnect(request, lambda cancel: _probe_authorized(request, access, cancel))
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


@router.post('/radiomics/probe', response_model=RadiomicsRuntimeResponse)
def probe_radiomics(request: Request, response: Response, access: LocalAiAccess = Depends(require_local_ai_access)):
    _check_phantom_request(request, response)
    return _authorized_phantom(probe_runtime, request, access)


@router.post('/nodules/probe', response_model=NoduleRuntimeResponse)
async def probe_nodules(request: Request, response: Response, access: LocalAiAccess = Depends(require_local_ai_access)):
    _check_phantom_request(request, response)
    return await run_until_disconnect(request, lambda cancel:
        _authorized_phantom(probe_nodule_runtime, request, access, cancel))


def _check_phantom_request(request, response):
    response.headers['Cache-Control'] = 'no-store'
    if (request.headers.get('content-length', '0') != '0' or request.headers.get('transfer-encoding')
            or request.query_params):
        raise HTTPException(400, 'local_ai_invalid_request')


def _authorized_phantom(probe, request, access, cancel=None):
    def guard():
        return local_ai_access_guard(request.app, access)
    with local_ai_operation(request.app, access, cancel=cancel) as cancel:
        result = _job_call(probe, cancel=cancel, admission=guard)
        with guard():
            if cancel.is_set():
                raise HTTPException(409, 'local_ai_unavailable')
            return result


def _job_call(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except HTTPException:
        raise
    except WorkerBusy:
        raise HTTPException(409, 'local_ai_busy') from None
    except WorkerTimeout:
        raise HTTPException(503, 'worker_timeout') from None
    except WorkerCancelled:
        raise HTTPException(409, 'local_ai_unavailable') from None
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


@router.post('/submissions/withdraw', response_model=bool | LocalAiWithdrawalReceipt)
def withdraw_submission(payload: LocalAiStartRequest, request: Request, response: Response,
                        access: LocalAiAccess = Depends(require_local_ai_access), receipt: bool = False):
    return _job_call(_jobs(request, response).withdraw, access, payload, receipt=receipt)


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
