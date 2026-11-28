"""Diagnostic: how good are DVGT-2's cached pointmaps? Projects LIDAR_TOP into each camera with the calibration and
compares, pixel by pixel, the LiDAR point with the DVGT-2 point of the same pixel (CPU, from stage 1's cache).

Reports per scene the LiDAR/DVGT range ratio (DVGT-2's metric scale error; < 1 = DVGT-2 too far), and over all
scenes the same-pixel error by range band. A nearest-neighbour distance between the two clouds is much more
flattering (it ignores which pixel a point belongs to), so it is not used.

    python scripts/check_geometry.py --every 4
"""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ov3d.nusc import CAMERAS, lidar_in_ref_ego, ref_ego_pose, scene_samples, split_scenes  # noqa: E402


def same_pixel_pairs(nusc, sample, points):
    """(lidar [N, 3], dvgt [N, 3], camera centre per point [N, 3]) in the reference ego frame."""
    from nuscenes.utils.geometry_utils import transform_matrix, view_points
    from pyquaternion import Quaternion

    lidar = lidar_in_ref_ego(nusc, sample)
    ref = ref_ego_pose(nusc, sample)
    ref_to_global = transform_matrix(ref['translation'], Quaternion(ref['rotation']))
    H, W = points.shape[1:3]
    out = []
    for v, cam in enumerate(CAMERAS):
        sd = nusc.get('sample_data', sample['data'][cam])
        cs = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
        ep = nusc.get('ego_pose', sd['ego_pose_token'])
        ref_to_cam = (transform_matrix(cs['translation'], Quaternion(cs['rotation']), inverse=True)
                      @ transform_matrix(ep['translation'], Quaternion(ep['rotation']), inverse=True) @ ref_to_global)
        pc = ref_to_cam[:3, :3] @ lidar.T + ref_to_cam[:3, 3:4]
        front = pc[2] > 1.0
        uv = view_points(pc[:, front], np.asarray(cs['camera_intrinsic']), normalize=True)[:2]
        ok = (uv[0] >= 0) & (uv[0] < sd['width']) & (uv[1] >= 0) & (uv[1] < sd['height'])
        u, w = (uv[0, ok] * W / sd['width']).astype(int), (uv[1, ok] * H / sd['height']).astype(int)
        cam_centre = np.linalg.inv(ref_to_cam)[:3, 3]
        out.append((lidar[front][ok], points[v][w, u], np.broadcast_to(cam_centre, (ok.sum(), 3))))
    return [np.concatenate(x) for x in zip(*out)]


def main(args):
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.splits import create_splits_scenes

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    unseen = set(create_splits_scenes()['mini_val'])  # DVGT-2 was trained on nuScenes train, mini_train included
    ranges, errors = [], []
    for scene in split_scenes(nusc, args.split):
        ratios = []
        for sample in scene_samples(nusc, scene)[::args.every]:
            points = np.load(os.path.join(args.points, f'{sample["token"]}.npz'))['points'].astype(np.float32)
            lidar, dvgt, centre = same_pixel_pairs(nusc, sample, points)
            r_lidar, r_dvgt = np.linalg.norm(lidar - centre, axis=1), np.linalg.norm(dvgt - centre, axis=1)
            near = (r_lidar > 3) & (r_lidar < 30)
            ratios.append(np.median(r_lidar[near] / r_dvgt[near]))
            ranges.append(r_lidar)
            errors.append(np.linalg.norm(dvgt - lidar, axis=1))
        tag = 'unseen by DVGT-2' if scene['name'] in unseen else 'in DVGT-2 training'
        print(f'{scene["name"]} ({tag}): LiDAR/DVGT range ratio {np.median(ratios):.3f}', flush=True)
    ranges, errors = np.concatenate(ranges), np.concatenate(errors)
    for lo, hi in [(0, 10), (10, 20), (20, 30), (30, 40), (40, 60)]:
        m = (ranges >= lo) & (ranges < hi)
        print(f'{lo:2d}-{hi:2d} m: same-pixel error median {np.median(errors[m]):.2f} m '
              f'({np.median(errors[m] / ranges[m]) * 100:.1f}% of range), {m.sum()} LiDAR points')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataroot', default='data/nuscenes-mini')
    p.add_argument('--version', default='v1.0-mini')
    p.add_argument('--split', default='mini')
    p.add_argument('--points', default='cache/dvgt')
    p.add_argument('--every', type=int, default=4, help='use every n-th keyframe')
    main(p.parse_args())
