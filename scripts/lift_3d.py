"""Stage 3: 2D boxes (stage 2) + pointmaps (stage 1) -> 3D boxes in each keyframe's ego frame, cameras merged.
CPU only. Writes <out>/boxes_ego.json: {sample_token: [{label, raw_label, score, center, lwh, yaw, camera, ...}]}.

    python scripts/lift_3d.py --dets cache/qwen3vl-4b --out outputs/zeroshot
    python scripts/lift_3d.py --dets cache/qwen3vl-4b --out outputs/amodal --amodal --scale 0.93
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ov3d.lift import lift_sample  # noqa: E402
from ov3d.nusc import CAMERAS  # noqa: E402


def lift_one(args):
    token, points_dir, dets_dir, scale, amodal = args
    cache = np.load(os.path.join(points_dir, f'{token}.npz'))
    with open(os.path.join(dets_dir, f'{token}.json')) as f:
        dets = json.load(f)
    points, conf = cache['points'].astype(np.float32), cache['conf'].astype(np.float32)  # cached as float16
    points *= scale  # DVGT-2's metric scale is ~4-9% too large on nuScenes; the few-shot step fits it
    boxes, (n, d) = lift_sample(points, conf, dets, CAMERAS, amodal=amodal)
    n_2d = sum(len(v['dets']) for v in dets.values())
    return token, boxes, {'ground_normal': n.tolist(), 'ground_offset': float(d), 'n_2d': n_2d}


def main(args):
    tokens = sorted(f[:-5] for f in os.listdir(args.dets) if f.endswith('.json')
                    and os.path.exists(os.path.join(args.points, f[:-5] + '.npz')))
    print(f'{len(tokens)} keyframes with both pointmaps and 2D boxes')
    with Pool(args.workers) as pool:
        jobs = [(t, args.points, args.dets, args.scale, args.amodal) for t in tokens]
        results = pool.map(lift_one, jobs, chunksize=4)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, 'boxes_ego.json'), 'w') as f:
        json.dump({t: b for t, b, _ in results}, f)
    with open(os.path.join(args.out, 'lift_stats.json'), 'w') as f:
        json.dump({t: s for t, _, s in results}, f)
    n2d, n3d = sum(s['n_2d'] for _, _, s in results), sum(len(b) for _, b, _ in results)
    print(f'{n2d} 2D boxes -> {n3d} 3D boxes after lifting and cross-camera NMS -> {args.out}/boxes_ego.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--points', default='cache/dvgt')
    p.add_argument('--dets', default='cache/qwen3vl-4b')
    p.add_argument('--out', default='outputs/zeroshot')
    p.add_argument('--scale', type=float, default=1.0, help='multiply the pointmaps by this (1 = zero-shot)')
    p.add_argument('--amodal', action='store_true', help='complete the boxes to class prior sizes (lift.complete_box)')
    p.add_argument('--workers', type=int, default=8)
    main(p.parse_args())
