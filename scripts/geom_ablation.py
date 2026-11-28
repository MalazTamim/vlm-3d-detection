"""Diagnostic: is it DVGT-2's depth or the lifting that limits the oracle? Lifts the oracle 2D boxes (cache/oracle2d)
twice, using only the pixels hit by a LiDAR point: (a) with DVGT-2's points at those pixels, (b) with the LiDAR
points themselves. Same lifting settings for both (no depth-edge filter: it needs dense neighbours), so (a) vs (b)
isolates DVGT-2's depth error and (b) shows what the lifting method itself loses. Uses the calibration (to project
the LiDAR), so it is an analysis, not part of the method.

    python scripts/geom_ablation.py
    python scripts/evaluate.py --boxes outputs/geom_lidar_sparse/boxes_ego.json --eval-set mini
"""
import argparse
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ov3d.lift import lift_sample  # noqa: E402
from ov3d.nusc import CAMERAS, lidar_in_ref_ego, ref_ego_pose, scene_samples, split_scenes  # noqa: E402


def lidar_pointmap(sample, H, W):
    """[V, H, W, 3] LiDAR points (reference ego frame) at the pixels they project to, NaN elsewhere."""
    from nuscenes.utils.geometry_utils import transform_matrix, view_points
    from pyquaternion import Quaternion

    lidar = lidar_in_ref_ego(NUSC, sample)
    ref = ref_ego_pose(NUSC, sample)
    ref_to_global = transform_matrix(ref['translation'], Quaternion(ref['rotation']))
    pm = np.full((len(CAMERAS), H, W, 3), np.nan, np.float32)
    for v, cam in enumerate(CAMERAS):
        sd = NUSC.get('sample_data', sample['data'][cam])
        cs = NUSC.get('calibrated_sensor', sd['calibrated_sensor_token'])
        ep = NUSC.get('ego_pose', sd['ego_pose_token'])
        ref_to_cam = (transform_matrix(cs['translation'], Quaternion(cs['rotation']), inverse=True)
                      @ transform_matrix(ep['translation'], Quaternion(ep['rotation']), inverse=True) @ ref_to_global)
        pc = ref_to_cam[:3, :3] @ lidar.T + ref_to_cam[:3, 3:4]
        front = pc[2] > 1.0
        uv = view_points(pc[:, front], np.asarray(cs['camera_intrinsic']), normalize=True)[:2]
        ok = (uv[0] >= 0) & (uv[0] < sd['width']) & (uv[1] >= 0) & (uv[1] < sd['height'])
        u, w = (uv[0, ok] * W / sd['width']).astype(int), (uv[1, ok] * H / sd['height']).astype(int)
        pts, depth = lidar[front][ok], pc[2, front][ok]
        order = np.argsort(-depth)  # nearest written last, so it wins
        pm[v, w[order], u[order]] = pts[order]
    return pm


def run(job):
    sample, points_dir, dets_dir = job
    tok = sample['token']
    cache = np.load(os.path.join(points_dir, f'{tok}.npz'))
    dvgt = cache['points'].astype(np.float32)
    conf = np.ones(cache['conf'].shape, np.float32)  # LiDAR has no confidence: use none for either
    lidar = lidar_pointmap(sample, *dvgt.shape[1:3])
    hit = np.isfinite(lidar).all(-1)
    dvgt_sparse = np.where(hit[..., None], dvgt, np.nan).astype(np.float32)
    with open(os.path.join(dets_dir, f'{tok}.json')) as f:
        dets = json.load(f)
    kw = dict(edge_thresh=0, min_points=3)
    return tok, {name: lift_sample(pm, conf, dets, CAMERAS, **kw)[0]
                 for name, pm in [('dvgt_sparse', dvgt_sparse), ('lidar_sparse', lidar)]}


def main(args):
    from nuscenes.nuscenes import NuScenes

    global NUSC
    NUSC = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    samples = [s for sc in split_scenes(NUSC, args.split) for s in scene_samples(NUSC, sc)]
    with Pool(args.workers) as pool:  # forked workers inherit NUSC
        results = pool.map(run, [(s, args.points, args.dets) for s in samples], chunksize=4)
    for name in ['dvgt_sparse', 'lidar_sparse']:
        out = os.path.join('outputs', f'geom_{name}')
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, 'boxes_ego.json'), 'w') as f:
            json.dump({t: r[name] for t, r in results}, f)
        print(f'{name}: {sum(len(r[name]) for _, r in results)} 3D boxes -> {out}/boxes_ego.json')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataroot', default='data/nuscenes-mini')
    p.add_argument('--version', default='v1.0-mini')
    p.add_argument('--split', default='mini')
    p.add_argument('--points', default='cache/dvgt')
    p.add_argument('--dets', default='cache/oracle2d')
    p.add_argument('--workers', type=int, default=8)
    main(p.parse_args())
