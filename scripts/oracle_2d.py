"""Diagnostic, not part of the method: oracle 2D boxes, i.e. the GT 3D boxes projected into each camera with the
calibration, written in stage 2's format (score 1). Lifting them gives the pipeline's upper bound with a perfect
2D detector, separating VLM misses from lifting errors.

    python scripts/oracle_2d.py --out cache/oracle2d && python scripts/lift_3d.py --dets cache/oracle2d --out outputs/oracle2d
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ov3d.nusc import CAMERAS, DETECTION_CLASSES, scene_samples, split_scenes  # noqa: E402


def main(args):
    from nuscenes.eval.detection.utils import category_to_detection_name
    from nuscenes.nuscenes import NuScenes
    from nuscenes.utils.geometry_utils import BoxVisibility, view_points

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    os.makedirs(args.out, exist_ok=True)
    samples = [s for sc in split_scenes(nusc, args.split) for s in scene_samples(nusc, sc)]
    n_boxes = 0
    for sample in samples:
        out = {}
        for cam in CAMERAS:
            sd = nusc.get('sample_data', sample['data'][cam])
            _, boxes, K = nusc.get_sample_data(sd['token'], box_vis_level=BoxVisibility.ANY)
            dets = []
            for box in boxes:
                ann = nusc.get('sample_annotation', box.token)
                label = category_to_detection_name(ann['category_name'])
                if label is None or ann['num_lidar_pts'] + ann['num_radar_pts'] == 0:
                    continue
                corners = box.corners()
                corners = corners[:, corners[2] > 0.1]  # the part in front of the camera
                if corners.shape[1] == 0:
                    continue
                uv = view_points(corners, np.asarray(K), normalize=True)[:2]
                x1, y1 = np.clip(uv.min(1), 0, [sd['width'], sd['height']])
                x2, y2 = np.clip(uv.max(1), 0, [sd['width'], sd['height']])
                if x2 - x1 >= 2 and y2 - y1 >= 2:
                    dets.append({'label': DETECTION_CLASSES[label], 'bbox': [float(x1), float(y1), float(x2), float(y2)],
                                 'score': 1.0, 'label_prob': 1.0})
            out[cam] = {'raw': '', 'dets': dets}
            n_boxes += len(dets)
        with open(os.path.join(args.out, f'{sample["token"]}.json'), 'w') as f:
            json.dump(out, f)
    print(f'{len(samples)} keyframes, {n_boxes} oracle 2D boxes -> {args.out}')


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataroot', default='data/nuscenes-mini')
    p.add_argument('--version', default='v1.0-mini')
    p.add_argument('--split', default='mini')
    p.add_argument('--out', default='cache/oracle2d')
    main(p.parse_args())
