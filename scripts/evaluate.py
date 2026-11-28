"""nuScenes detection metrics for ego-frame boxes. The GT ego pose is used here, and only here, to move the boxes to
the global frame the devkit evaluates in. Only the 10 nuScenes classes are scored; other open-vocab labels are
ignored. No velocity or attributes are predicted, so NDS is not meaningful: read mAP and per-class AP.

    python scripts/evaluate.py --boxes outputs/zeroshot/boxes_ego.json --eval-set mini_val
    python scripts/evaluate.py --gt-as-pred --eval-set mini_val   # check of the eval path: mAP should be ~1
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ov3d.nusc import (DEFAULT_ATTRIBUTE, DETECTION_CLASSES, ego_box_to_global, gt_boxes_in_ref_ego,  # noqa: E402
                       scene_samples)


def scene_names(eval_set):
    """'mini_train' / 'mini_val' / 'mini' (all 10) or a comma-separated list of scene names."""
    from nuscenes.utils.splits import create_splits_scenes
    splits = create_splits_scenes()
    if eval_set == 'mini':
        return splits['mini_train'] + splits['mini_val']
    return splits[eval_set] if eval_set in splits else eval_set.split(',')


def point_devkit_at(names):
    """The devkit evaluates only its fixed splits. Make its 'mini_val' mean `names`, so any scene set works."""
    import nuscenes.eval.common.loaders as loaders
    from nuscenes.utils.splits import create_splits_scenes
    splits = create_splits_scenes()
    splits['mini_val'] = list(names)
    loaders.create_splits_scenes = lambda verbose=False: splits


def to_devkit(nusc, samples, boxes_ego):
    results = {}
    for sample in samples:
        results[sample['token']] = []
        for b in boxes_ego.get(sample['token'], []):
            if b['label'] not in DETECTION_CLASSES:
                continue
            translation, size, rotation = ego_box_to_global(nusc, sample, b['center'], b['lwh'], b['yaw'])
            results[sample['token']].append({
                'sample_token': sample['token'], 'translation': translation, 'size': size, 'rotation': rotation,
                'velocity': [0.0, 0.0], 'detection_name': b['label'], 'detection_score': b.get('score', 1.0),
                'attribute_name': DEFAULT_ATTRIBUTE[b['label']]})
    return {'meta': {'use_camera': True, 'use_lidar': False, 'use_radar': False, 'use_map': False,
                     'use_external': False}, 'results': results}


def main(args):
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    names = scene_names(args.eval_set)
    samples = [s for sc in nusc.scene if sc['name'] in names for s in scene_samples(nusc, sc)]
    tag = args.tag or (args.eval_set if ',' not in args.eval_set else f'{len(names)}scenes')
    if args.gt_as_pred:  # GT -> ego frame -> back through the same conversion as the predictions
        boxes_ego = {s['token']: gt_boxes_in_ref_ego(nusc, s) for s in samples}
        out_dir = os.path.join('outputs', 'gt_as_pred', tag)
    else:
        with open(args.boxes) as f:
            boxes_ego = json.load(f)
        missing = [s['token'] for s in samples if s['token'] not in boxes_ego]
        assert not missing, f'{len(missing)} keyframes of {args.eval_set} have no predictions (run stages 1-3)'
        out_dir = os.path.join(os.path.dirname(args.boxes), 'eval', tag)
    os.makedirs(out_dir, exist_ok=True)
    result_path = os.path.join(out_dir, 'results_nusc.json')
    with open(result_path, 'w') as f:
        json.dump(to_devkit(nusc, samples, boxes_ego), f)

    point_devkit_at(names)
    evaluator = DetectionEval(nusc, config=config_factory('detection_cvpr_2019'), result_path=result_path,
                              eval_set='mini_val', output_dir=out_dir, verbose=False)
    metrics, _ = evaluator.evaluate()
    m = metrics.serialize()
    print(f'{tag} ({len(names)} scenes): {len(samples)} keyframes, mAP {m["mean_ap"]:.4f}, NDS {m["nd_score"]:.4f} '
          f'(mATE {m["tp_errors"]["trans_err"]:.3f}, mASE {m["tp_errors"]["scale_err"]:.3f}, '
          f'mAOE {m["tp_errors"]["orient_err"]:.3f})')
    # The devkit averages over all 10 classes; a small split can lack some (mini_val has no trailer, construction
    # vehicle or barrier), which caps its mAP. Also report the mean over the classes that have GT boxes.
    present = sorted({b.detection_name for b in evaluator.gt_boxes.all})
    m['mean_ap_present_classes'] = sum(m['mean_dist_aps'][c] for c in present) / len(present)
    print(f'  mAP over the {len(present)} classes with GT boxes: {m["mean_ap_present_classes"]:.4f}')
    for cls in DETECTION_CLASSES:
        print(f'  {cls:22s} AP {m["mean_dist_aps"][cls]:.3f}' + ('' if cls in present else '  (no GT boxes)'))
    with open(os.path.join(out_dir, 'metrics_summary.json'), 'w') as f:
        json.dump(m, f, indent=2)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataroot', default='data/nuscenes-mini')
    p.add_argument('--version', default='v1.0-mini')
    p.add_argument('--boxes', default='outputs/zeroshot/boxes_ego.json')
    p.add_argument('--eval-set', default='mini_val',
                   help="mini_train, mini_val, mini (all 10), or comma-separated scene names")
    p.add_argument('--tag', default='', help='name of the output folder (default: from --eval-set)')
    p.add_argument('--gt-as-pred', action='store_true')
    main(p.parse_args())
