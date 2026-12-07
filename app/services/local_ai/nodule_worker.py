"""Pinned MONAI bundle running under an isolated interpreter, never in FastAPI."""
from .bridge import OFFLINE_WORKER_SOURCE

MODEL = 'lung_nodule_ct_detection'
REVISION = '9d6622fda0e52be0a4155fed2e0afb9c17bcd80b'
CONFIG_SHA = 'd8e69c1ac4fa419181d0af3a03d5a6aef7f8f4cb1e46cfecbc4dc6879090cda3'
WEIGHT_SHA = 'b5e79231466adae93a6fe8e8594029e9add142914e223b879aa0343bb2402d01'

SCRIPT = OFFLINE_WORKER_SOURCE + r'''
def run(bundle, requested, run_id):
    from hashlib import file_digest, sha256
    from itertools import product
    import numpy as np
    import SimpleITK as sitk
    import torch
    import monai
    from monai.bundle import ConfigParser
    from monai.data import MetaTensor

    device = ('cuda' if torch.cuda.is_available() else 'cpu') if requested == 'auto' else requested
    if device not in ('cpu','cuda') or (device == 'cuda' and not torch.cuda.is_available()):
        raise ValueError('device_unavailable')
    # The bundle contains executable expressions. Parse only the pinned bytes.
    with (bundle / 'configs/inference.json').open('rb') as stream:
        config = stream.read(1 << 20)
        if stream.read(1) or sha256(config).hexdigest() != CONFIG_SHA:
            raise ValueError('model_unavailable')
    parser = ConfigParser(json.loads(config))
    parser['device'] = "$torch.device('" + device + "')"
    parser['whether_raw_luna16'] = True
    parser['preprocessing#transforms'] = parser['preprocessing#transforms'][3:]
    ct = sitk.ReadImage('source.nrrd', sitk.sitkFloat32)
    source = np.eye(4)
    source[:3,:3] = np.reshape(ct.GetDirection(),(3,3)) * ct.GetSpacing()
    source[:3,3] = ct.GetOrigin()
    ras = np.diag([-1.,-1.,1.,1.])
    volume = MetaTensor(sitk.GetArrayFromImage(ct).T[None], affine=ras @ source)
    image = parser.get_parsed_content('preprocessing')({'image':volume})['image']
    del volume, ct
    patch = [min(limit, (n+step-1)//step*step) for n,step,limit in
             zip(image.shape[1:],parser['size_divisible'],(192,192,96),strict=True)]
    parser['infer_patch_size'] = patch
    detector = parser.get_parsed_content('detector')
    parser.get_parsed_content('detector_ops')
    with (bundle/'models/model.pt').open('rb') as stream:
        if file_digest(stream,'sha256').hexdigest() != WEIGHT_SHA:
            raise ValueError('model_unavailable')
        stream.seek(0)
        detector.network.load_state_dict(torch.load(stream,map_location='cpu',weights_only=True),strict=True)
    detector.eval()
    event('stage', stage='running')
    sliding = any(n>p for n,p in zip(image.shape[1:],patch))
    with torch.inference_mode():
        pred = detector([image.as_tensor().to(device)], use_inferer=sliding)[0]
    event('stage', stage='validating')
    model_to_ijk = np.linalg.solve(source, ras @ image.affine.cpu().numpy())
    axes = model_to_ijk[:3,:3]
    # This pinned transform may permute/flip/scale axes, not shear/rotate a
    # prediction relative to the original CT axes. Do not inflate such a box.
    unit = np.abs(axes / np.linalg.norm(axes,axis=0))
    if not np.allclose(unit, np.eye(3)[:,unit.argmax(axis=0)],rtol=0,atol=1e-5) or len(set(unit.argmax(axis=0))) != 3:
        raise ValueError('invalid_result')
    boxes = []
    for box,score in zip(pred['box'].detach().cpu().numpy(),pred['label_scores'].detach().cpu().numpy(),strict=True):
        if len(boxes) >= 300 or box.shape != (6,) or np.any(box[3:] < box[:3]):
            raise ValueError('invalid_result')
        points = np.array(list(product(*zip(box[:3],box[3:])))) @ axes.T + model_to_ijk[:3,3]
        boxes.append([*points.min(axis=0).tolist(),*points.max(axis=0).tolist(),float(score)])
    return dict(run_id=run_id,boxes=boxes,device=device,monai_version=monai.__version__,
                torch_version=str(torch.__version__),infer_patch_size_voxels=patch,sliding_window=sliding)

if __name__ in ('__main__','__mp_main__'):
    install_offline_guard()
    install_tensor_ipc_guard()
    if __name__ == '__main__':
        try:
            result = run(Path(sys.argv[1]),sys.argv[2],sys.argv[3])
            Path('result.json').write_text(json.dumps(result,allow_nan=False),encoding='utf-8')
        except Exception as exc:
            reason = str(exc)
            event('error',reason=reason if reason in ERROR_CODES else 'inference_failed')
            sys.exit(1)
'''


def script():
    return f'CONFIG_SHA={CONFIG_SHA!r}\nWEIGHT_SHA={WEIGHT_SHA!r}\n' + SCRIPT
