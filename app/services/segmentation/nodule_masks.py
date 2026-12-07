"""Associate manual voxel masks with verified detector boxes, independent of run order."""
from dataclasses import asdict, replace
from datetime import UTC, datetime
import hashlib
import hmac
import json
import secrets
import struct

import numpy as np

from app.models.segmentation import MaskChange, MaskProvenance, MaskRecord
from app.services.local_ai.nodule_worker import WEIGHT_SHA
from app.services.segmentation.editing import _target, _guarded, _digest
from app.services.segmentation.sampling import _conflict, mask_sampling, MAX_SLICE_BYTES
from app.services.segmentation.store import MAX_RESULT_STRUCTURES


# The signed handle permits stateless verification for the lifetime of this viewer process.
# It is not an access credential: every read/write still needs the protected session and frame.
_key = secrets.token_bytes(32)


def _signature(source, identity):
    data = json.dumps([asdict(source.key), source.fingerprint, identity], sort_keys=True).encode()
    return hmac.digest(_key, data, 'sha256').hex()


def candidate_ref(source, box_lps):
    # Keep the mask identity stable across reruns of the same model, not across patients.
    box = struct.pack('>6d', *(v or 0. for v in box_lps))
    identity = hashlib.sha256(source.fingerprint.encode() + b':' + WEIGHT_SHA.encode() + box).hexdigest()
    return identity + '.' + _signature(source, identity)


def open_candidate_mask(app, access, request):
    frame, source = _target(app, access, request)
    identity, tag = request.edit_ref.split('.')
    if not hmac.compare_digest(tag, _signature(source, identity)):
        _conflict('source-not-current')
    store = mask_sampling.store
    mask_id = 'nodule-' + identity
    digest = _digest(request, 'nodule-mask')

    def publish():
        current = store.list(source.key)
        prior = store.replay(source, request.idempotency_key, digest)
        if prior is None:
            if request.expected_collection_revision != current.revision:
                _conflict('collection-revision-conflict')
            changes = ()
            existing = next((m for m in current.masks if m.id == mask_id), None)
            if existing is None:
                count = len(current.masks) + 1
                if count > MAX_RESULT_STRUCTURES or count * frame.width * frame.height > MAX_SLICE_BYTES:
                    _conflict('mask-slice-limit')
                mask = MaskRecord(mask_id, 'lung_nodule', request.label, '#ffd363', True, 1,
                    source.key, source.fingerprint, (0,0,0), np.zeros((1,1,1), dtype=bool),
                    MaskProvenance('manual', 'lung_nodule_ct_detection', {'checkpoint_sha256': WEIGHT_SHA},
                                   'manual', datetime.now(UTC).isoformat(), True), manual_empty=True)
                changes = (MaskChange(mask_id, None, mask),)
            elif not existing.visible:
                changes = (MaskChange(mask_id, existing, replace(existing, visible=True)),)
            prior = store.transact(source, changes, expected_collection_revision=current.revision,
                                   idempotency_key=request.idempotency_key, command_digest=digest)
        return dict(source_key=source.key, mask_id=mask_id, collection_revision=prior.collection_revision)

    return _guarded(app, access, frame, source, publish)
