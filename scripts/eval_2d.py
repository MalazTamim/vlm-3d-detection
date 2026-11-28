"""Diagnostic: score stage 2's 2D boxes on their own, against the GT 3D boxes projected into each camera
(cache/oracle2d, from scripts/oracle_2d.py). Per class: AP at IoU 0.5 (all-point interpolation, scores from the VLM's
token probabilities), recall, and precision at the full list. Also counts the camera images that have GT objects but
no detection at all.

The projected boxes are the 2D hulls of 3D boxes, so they are a bit looser than tight 2D boxes and include occluded
objects (any GT box with a LiDAR or radar point); recall is therefore a lower bound.

    python scripts/eval_2d.py --dets cache/qwen3vl-4b-v2
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ov3d.lift import normalize_label  # noqa: E402
from ov3d.nusc import CAMERAS, DETECTION_CLASSES  # noqa: E402


def iou_matrix(a, b):
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    w = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    inter = w * h
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def average_precision(hits, scores, n_gt):
    if n_gt == 0:
        return float('nan')
    hits = np.asarray(hits, float)[np.argsort(-np.asarray(scores))]
    tp = np.cumsum(hits)
    recall, precision = tp / n_gt, tp / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(np.r_[precision, 0][::-1])[::-1]  # all-point interpolation
    return float(np.sum(np.diff(np.r_[0, recall]) * precision[:len(recall)]))


def main(args):
    tokens = sorted(f[:-5] for f in os.listdir(args.dets) if f.endswith('.json'))
    per_class = {c: {'hits': [], 'scores': [], 'n_gt': 0} for c in DETECTION_CLASSES}
    n_images = n_with_gt = n_missed_images = 0
    for tok in tokens:
        dets, gts = json.load(open(f'{args.dets}/{tok}.json')), json.load(open(f'{args.gt}/{tok}.json'))
        for cam in CAMERAS:
            n_images += 1
            pred = [(normalize_label(d['label']), d['bbox'], d['score']) for d in dets[cam]['dets']]
            gt = [(normalize_label(d['label']), d['bbox']) for d in gts[cam]['dets']]
            if gt:
                n_with_gt += 1
                n_missed_images += not pred
            for c in DETECTION_CLASSES:
                p = sorted([x for x in pred if x[0] == c], key=lambda x: -x[2])
                g = [x[1] for x in gt if x[0] == c]
                per_class[c]['n_gt'] += len(g)
                used = np.zeros(len(g), bool)
                ious = iou_matrix([x[1] for x in p], g) if p and g else np.zeros((len(p), 0))
                for k, (_, _, score) in enumerate(p):  # greedy by score, each GT box matched once
                    j = int(np.argmax(np.where(used, -1, ious[k]))) if len(g) else -1
                    hit = j >= 0 and ious[k, j] >= args.iou and not used[j]
                    if hit:
                        used[j] = True
                    per_class[c]['hits'].append(hit)
                    per_class[c]['scores'].append(score)
    print(f'{len(tokens)} keyframes, {n_images} camera images; {n_with_gt} have GT objects, '
          f'{n_missed_images} of them ({n_missed_images / n_with_gt:.1%}) got no detection at all')
    print(f'{"class":22s} {"GT":>6s} {"dets":>6s} {"AP@" + str(args.iou):>7s} {"recall":>7s} {"precision":>9s}')
    rows = {}
    for c, v in per_class.items():
        hits = np.array(v['hits'], bool)
        ap = average_precision(hits, v['scores'], v['n_gt'])
        rec = hits.sum() / v['n_gt'] if v['n_gt'] else float('nan')
        prec = hits.mean() if len(hits) else float('nan')
        rows[c] = {'n_gt': v['n_gt'], 'n_dets': len(hits), 'ap': ap, 'recall': rec, 'precision': prec}
        print(f'{c:22s} {v["n_gt"]:6d} {len(hits):6d} {ap:7.3f} {rec:7.3f} {prec:9.3f}')
    present = [r['ap'] for r in rows.values() if r['n_gt']]
    print(f'mean AP over the {len(present)} classes with GT: {np.mean(present):.3f}')
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'per_class': rows, 'mean_ap': float(np.mean(present)),
                       'images_with_gt': n_with_gt, 'images_with_gt_but_no_dets': n_missed_images}, f, indent=2)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dets', default='cache/qwen3vl-4b-v2')
    p.add_argument('--gt', default='cache/oracle2d')
    p.add_argument('--iou', type=float, default=0.5)
    p.add_argument('--out', default='', help='also write the numbers to this JSON file')
    main(p.parse_args())
