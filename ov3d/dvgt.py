"""DVGT-2: metric pointmaps from the 6 cameras alone (no intrinsics, no extrinsics, no ego poses).

Needs a clone of https://github.com/wzzheng/DVGT (env var DVGT_ROOT) with its environment, and the DVGT-2
checkpoint from https://huggingface.co/RainyNight/DVGT-2. Conventions, checked against LiDAR:
- DVGT-2 predicts geometry multiplied by gt_scale_factor = 0.1 (configs/_base_/default_dataset.yaml), so divide.
- Its ego frame has RDF axes (x right, y down, z forward); nuScenes uses FLU (x forward, y left, z up).
- Points are in each keyframe's own ego frame (the CAM_FRONT timestamp).
"""
import os
import sys
from contextlib import contextmanager

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as TF

DVGT_ROOT = os.environ.get('DVGT_ROOT', os.path.expanduser('~/DVGT'))
if DVGT_ROOT not in sys.path:
    sys.path.insert(0, DVGT_ROOT)

GT_SCALE_FACTOR = 0.1
T_FLU_RDF = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float32)  # p_flu = T_FLU_RDF @ p_rdf
TARGET_WIDTH = 512  # load_and_preprocess_images(mode="crop") in dvgt/utils/load_fn.py


def preprocess_image(path):
    """[3, H, W] in [0, 1]: resize to width 512, height rounded to a multiple of 16 (1600x900 -> 512x288).

    The single-image branch of DVGT's load_and_preprocess_images(mode="crop"); nuScenes images are wide enough
    that its centre crop never triggers, so pixel (u, v) of the pointmap is pixel (u, v) * 1600 / 512 of the image.
    """
    img = Image.open(path).convert('RGB')
    width, height = img.size
    new_height = round(height * (TARGET_WIDTH / width) / 16) * 16
    assert new_height <= TARGET_WIDTH, 'portrait images would be centre-cropped; not handled'
    return TF.ToTensor()(img.resize((TARGET_WIDTH, new_height), Image.Resampling.BICUBIC))


@contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_dvgt2(ckpt_path, device='cuda'):
    from dvgt.models.architectures.dvgt2 import DVGT2

    dinov3 = os.path.join(DVGT_ROOT, 'ckpt/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth')
    with _cwd(DVGT_ROOT):  # the aggregator loads DINOv3 via torch.hub from a path relative to the repo
        model = DVGT2(dino_v3_weight_path=dinov3 if os.path.exists(dinov3) else None)
    state = torch.load(ckpt_path, map_location='cpu', weights_only=True, mmap=True)
    state = state.get('model', state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert not missing, f'missing keys: {missing[:5]}'
    print(f'DVGT-2 loaded ({sum(p.numel() for p in model.parameters()) / 1e9:.2f}B parameters, '
          f'{len(unexpected)} unused checkpoint keys)')
    return model.to(device).eval()


@torch.no_grad()
def run_clip(model, images, infer_window=4):
    """images: [T, V, 3, H, W] in [0, 1], a 2 Hz clip. Streams it through DVGT-2.

    Returns points [T, V, H, W, 3] in metres, each keyframe's ego frame, FLU axes; and conf [T, V, H, W].
    """
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    with torch.amp.autocast('cuda', dtype=dtype):
        preds = model.inference(images[None], infer_window=infer_window)
    points = preds['points'][0].float() / GT_SCALE_FACTOR
    points = points @ torch.as_tensor(T_FLU_RDF, device=points.device).T
    return points, preds['points_conf'][0].float()
