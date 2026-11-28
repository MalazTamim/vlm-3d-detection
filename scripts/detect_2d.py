"""Stage 2: Qwen3-VL 2D boxes for every camera of every keyframe, cached as <out>/<sample_token>.json:
{camera: {"raw": answer text, "dets": [{label, bbox (pixels), score, label_prob}, ...]}}.

--vis N also draws the boxes of the first N keyframes to <out>/vis/ (to check the coordinate convention).
--retry re-asks the cameras whose answer went off format (see ov3d.vlm.off_format), also in an existing cache: first
on the mirrored image, then, if that gives no box either, with sampling. Such cameras get "retry": "flip" / "sample".

    python scripts/detect_2d.py --dataroot data/nuscenes-mini --max-samples 2 --vis 2
    python scripts/detect_2d.py --scenes scene-0553 --classes "person with a suitcase,white van" --out cache/ov-0553
"""
import argparse
import json
import os
import sys
import time

import torch
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ov3d.nusc import CAMERAS, DETECTION_CLASSES, camera_paths, scene_samples, split_scenes  # noqa: E402
from ov3d.vlm import QwenDetector, off_format  # noqa: E402


def draw(image, dets, path):
    image = image.copy()
    d = ImageDraw.Draw(image)
    for det in dets:
        d.rectangle(det['bbox'], outline=(255, 60, 60), width=3)
        d.text((det['bbox'][0] + 3, det['bbox'][1] + 2), f'{det["label"]} {det["score"]:.2f}', fill=(255, 255, 0))
    image.save(path)


def retry(detector, image, classes):
    """(raw, dets, how) for a camera whose answer went off format: the mirrored image first (deterministic), then
    sampling (seeded). On 36 such images these recovered boxes in 18 and 6 more."""
    raw, dets = detector.detect([ImageOps.mirror(image)], classes)[0]
    w = image.width
    dets = [{**d, 'bbox': [round(w - d['bbox'][2], 1), d['bbox'][1], round(w - d['bbox'][0], 1), d['bbox'][3]]}
            for d in dets]
    if dets:
        return raw, dets, 'flip'
    torch.manual_seed(0)
    raw, dets = detector.detect([image], classes, sample=True)[0]
    return raw, dets, 'sample'


def main(args):
    from nuscenes.nuscenes import NuScenes

    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=False)
    scenes = [sc for sc in split_scenes(nusc, args.split) if not args.scenes or sc['name'] in args.scenes.split(',')]
    samples = [s for sc in scenes for s in scene_samples(nusc, sc)][:args.max_samples or None]
    classes = args.classes.split(',') if args.classes else list(DETECTION_CLASSES.values())
    os.makedirs(os.path.join(args.out, 'vis'), exist_ok=True)
    detector = QwenDetector(args.model, coords=args.coords)
    print(f'{len(samples)} keyframes, classes: {classes}')

    for i, sample in enumerate(samples):
        path = os.path.join(args.out, f'{sample["token"]}.json')
        cached = os.path.exists(path) and i >= args.vis
        if cached and not args.retry:
            continue
        images = [Image.open(p).convert('RGB') for p in camera_paths(nusc, sample)]
        t0 = time.time()
        if cached:
            with open(path) as f:
                out = json.load(f)
        else:
            results = detector.detect(images, classes)
            out = {cam: {'raw': raw, 'dets': dets} for cam, (raw, dets) in zip(CAMERAS, results)}
        if args.retry:
            for cam, image in zip(CAMERAS, images):
                if 'retry' not in out[cam] and off_format(out[cam]['raw'], out[cam]['dets']):
                    raw, dets, how = retry(detector, image, classes)
                    out[cam] = {'raw': raw, 'dets': dets, 'retry': how}
        with open(path, 'w') as f:
            json.dump(out, f)
        results = [(out[cam]['raw'], out[cam]['dets']) for cam in CAMERAS]
        if i < args.vis:
            for cam, image, (_, dets) in zip(CAMERAS, images, results):
                draw(image, dets, os.path.join(args.out, 'vis', f'{i:03d}_{cam}.jpg'))
        print(f'[{i + 1}/{len(samples)}] {time.time() - t0:.1f} s, boxes per camera: '
              f'{[len(d) for _, d in results]}', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--dataroot', default='data/nuscenes-mini')
    p.add_argument('--version', default='v1.0-mini')
    p.add_argument('--split', default='mini')
    p.add_argument('--scenes', default='', help='comma-separated scene names (default: all scenes of --split)')
    p.add_argument('--model', default='Qwen/Qwen3-VL-4B-Instruct')
    p.add_argument('--coords', default='rel1000', choices=['rel1000', 'abs'])
    p.add_argument('--classes', default='', help='comma-separated phrases; default: the 10 nuScenes classes')
    p.add_argument('--out', default='cache/qwen3vl-4b')
    p.add_argument('--max-samples', type=int, default=0)
    p.add_argument('--vis', type=int, default=0)
    p.add_argument('--retry', action='store_true', help='re-ask cameras whose answer went off format (see above)')
    main(p.parse_args())
