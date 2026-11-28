"""Stage 1: run DVGT-2 once over each scene and cache the pointmaps, so the GPU is free for the VLM afterwards.

Writes <out>/<sample_token>.npz with points [6, 288, 512, 3] float16 (metres, keyframe ego frame, FLU) and
conf [6, 288, 512] float16, cameras in ov3d.nusc.CAMERAS order. Runs in DVGT's environment.

Check the result against LiDAR with scripts/check_geometry.py.

    python scripts/cache_dvgt.py --dataroot data/nuscenes-mini --ckpt ~/DVGT/dvgt2.pt
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ov3d.dvgt import load_dvgt2, preprocess_image, run_clip  # noqa: E402
from ov3d.nusc import camera_paths, scene_samples, split_scenes  # noqa: E402


def main(args):
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    scenes = split_scenes(nusc, args.split)[:args.max_scenes or None]
    os.makedirs(args.out, exist_ok=True)
    model = load_dvgt2(args.ckpt)
    print(f'weights on GPU: {torch.cuda.memory_allocated() / 2**30:.1f} GiB')

    for i, scene in enumerate(scenes):
        samples = scene_samples(nusc, scene)
        outs = [os.path.join(args.out, f'{s["token"]}.npz') for s in samples]
        if all(os.path.exists(p) for p in outs):
            print(f'[{i + 1}/{len(scenes)}] {scene["name"]}: cached')
            continue
        images = torch.stack([torch.stack([preprocess_image(p) for p in camera_paths(nusc, s)]) for s in samples])
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.time()
        points, conf = run_clip(model, images.cuda(), infer_window=args.infer_window)
        torch.cuda.synchronize()
        dt = (time.time() - t0) / len(samples)
        points, conf = points.cpu().numpy(), conf.cpu().numpy()
        for t, path in enumerate(outs):
            np.savez(path, points=points[t].astype(np.float16), conf=conf[t].astype(np.float16))
        msg = (f'[{i + 1}/{len(scenes)}] {scene["name"]}: {len(samples)} keyframes, {dt * 1000:.0f} ms/keyframe, '
               f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB')
        print(msg, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataroot', default='data/nuscenes-mini')
    p.add_argument('--version', default='v1.0-mini')
    p.add_argument('--split', default='mini', help="'mini' (all 10 scenes), mini_train or mini_val")
    p.add_argument('--ckpt', default=os.path.expanduser('~/DVGT/dvgt2.pt'))
    p.add_argument('--out', default='cache/dvgt')
    p.add_argument('--infer-window', type=int, default=4)
    p.add_argument('--max-scenes', type=int, default=0, help='only the first N scenes (0 = all)')
    main(p.parse_args())
