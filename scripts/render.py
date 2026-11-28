"""Render a scene as a video: six cameras with the VLM's 2D boxes (left) and a bird's-eye view of the DVGT-2 points with
the lifted 3D boxes and the ground truth (right). DVGT-2 points inside a lifted box take the box's class colour. Writes
one PNG per keyframe plus <scene>.mp4 and <scene>.gif. With --classes (the free-text queries of an open-vocabulary
run) the colour key lists those queries instead of the nuScenes classes.

    python scripts/render.py --scene scene-0103 --boxes outputs/zeroshot/boxes_ego.json --out outputs/vis
"""
import argparse, json, os, subprocess, sys
from multiprocessing import Pool
import numpy as np
np.Inf = np.inf  # matplotlib 3.5 (pinned by nuscenes-devkit) predates numpy 2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from PIL import Image
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from nuscenes.nuscenes import NuScenes
from ov3d.lift import normalize_label
from ov3d.nusc import CAMERAS, camera_paths, gt_boxes_in_ref_ego, scene_samples

LAYOUT = ['CAM_FRONT_LEFT', 'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_BACK_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT']
RANGE = 50  # metres shown around the ego car
BG, POINTS, GT = '#16181d', '#6b6e75', '#c8c8c8'
COLOURS = {'car': '#ff9f1c', 'truck': '#ff4d4d', 'bus': '#ffd60a', 'trailer': '#bcbd22',
           'construction_vehicle': '#e377c2', 'pedestrian': '#4cc9f0', 'motorcycle': '#b388ff',
           'bicycle': '#5ad45a', 'traffic_cone': '#ffffff', 'barrier': '#c69c6d'}
OTHER = '#dddddd'  # open-vocabulary labels outside the nuScenes classes
NAMES = {k: k.replace('_', ' ') for k in COLOURS}  # colour key: label -> text shown
KEY = 'class'


def colour(label):
    return COLOURS.get(normalize_label(label), OTHER)


def corners(b):
    """Box footprint in plot coordinates (x = -y_ego so left is left, y = x_ego so forward is up)."""
    l, w = b['lwh'][0], b['lwh'][1]
    c, s = np.cos(b['yaw']), np.sin(b['yaw'])
    xy = np.array([[l, w], [l, -w], [-l, -w], [-l, w]]) / 2 @ np.array([[c, s], [-s, c]]) + b['center'][:2]
    return np.c_[-xy[:, 1], xy[:, 0]]


def inside(P, b):
    """Mask of the points P (N, 3) inside box b."""
    d = P - b['center']
    c, s = np.cos(b['yaw']), np.sin(b['yaw'])
    l, w, h = b['lwh']
    return (np.abs(c * d[:, 0] + s * d[:, 1]) < l / 2) & (np.abs(-s * d[:, 0] + c * d[:, 1]) < w / 2) & \
        (np.abs(d[:, 2]) < h / 2)


def render(job):
    args, scene, i, n, sample = job
    tok = sample['token']
    dets = json.load(open(f'{args.dets}/{tok}.json'))
    pred = [b for b in BOXES.get(tok, []) if b.get('score', 1) >= args.min_score]
    gt = [b for b in gt_boxes_in_ref_ego(NUSC, sample) if max(abs(b['center'][0]), abs(b['center'][1])) < RANGE]
    cache = np.load(f'{args.dvgt}/{tok}.npz')
    points, conf = cache['points'].astype(np.float32) * args.scale, cache['conf'].astype(np.float32)
    paths = dict(zip(CAMERAS, camera_paths(NUSC, sample)))

    fig = plt.figure(figsize=(16, 9), facecolor=BG)  # 1600x900 at dpi 100
    cam_w = 0.46 / 3
    for k, cam in enumerate(LAYOUT):
        ax = fig.add_axes([0.008 + k % 3 * cam_w, 0.74 - k // 3 * 0.162, cam_w - 0.002, 0.155])
        ax.imshow(Image.open(paths[cam]))
        for d in dets[cam]['dets']:
            x1, y1, x2, y2 = d['bbox']
            ax.add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=colour(d['label']), lw=1.3))
            ax.text(x1, y1 - 10, d['label'], color=colour(d['label']), fontsize=6,
                    bbox=dict(fc='black', alpha=0.55, pad=0.4, lw=0))
        ax.set_axis_off()
        ax.text(0.015, 0.96, cam.replace('CAM_', '').replace('_', ' ').lower(), transform=ax.transAxes,
                color='white', fontsize=7, va='top', bbox=dict(fc='black', alpha=0.55, pad=0.6, lw=0))

    # text panel under the cameras: what this is, and the class colours
    fig.text(0.012, 0.515, 'Open-vocabulary 3D detection without calibration', color='white', fontsize=17,
             weight='bold')
    fig.text(0.012, 0.47, 'Qwen3-VL-4B finds 2D boxes in each camera, DVGT-2 turns the six images into 3D points,\n'
             'and each box is lifted to 3D from the points it covers. No camera calibration, no LiDAR.',
             color='#c8c8c8', fontsize=10.5, va='top')
    fig.text(0.012, 0.37, f'nuScenes {scene}   keyframe {i + 1}/{n}   lifted 3D boxes per {KEY}:', color='#c8c8c8',
             fontsize=10.5)
    counts = {}
    for b in pred:
        counts[b['label']] = counts.get(b['label'], 0) + 1
    for k, (label, col) in enumerate(COLOURS.items()):
        x, y = 0.012 + k // 5 * 0.15, 0.31 - k % 5 * 0.04
        fig.patches.append(plt.Rectangle((x, y), 0.012, 0.022, fc=col, transform=fig.transFigure, figure=fig))
        fig.text(x + 0.018, y + 0.003, f'{NAMES[label]}  {counts.get(label, 0)}', color='white',
                 fontsize=10)
    x, y = 0.312, 0.31
    fig.patches.append(plt.Rectangle((x, y), 0.012, 0.022, fill=False, ec=GT, ls='--', transform=fig.transFigure,
                                     figure=fig))
    fig.text(x + 0.018, y + 0.003, f'ground truth  {len(gt)}', color=GT, fontsize=10)
    fig.text(x + 0.018, y - 0.025, '(drawn only, not used)', color='#9a9da4', fontsize=8.5)

    ax = fig.add_axes([0.476, 0.03, 0.52, 0.925])
    ax.set_facecolor(BG)
    P, Q = points.reshape(-1, 3), conf.reshape(-1)
    keep = (np.abs(P[:, 0]) < RANGE) & (np.abs(P[:, 1]) < RANGE) & (P[:, 2] < 3) & (Q > np.quantile(Q, 0.2))
    P = P[keep]
    sel = np.random.default_rng(0).choice(len(P), min(len(P), 150000), replace=False)
    ax.scatter(-P[sel, 1], P[sel, 0], c=POINTS, s=0.25, linewidths=0, alpha=0.7)
    for b in gt:
        ax.add_patch(Polygon(corners(b), closed=True, fill=False, ec=GT, lw=0.9, ls='--'))
    for b in pred:
        col, m = colour(b['label']), inside(P, b)
        ax.scatter(-P[m, 1], P[m, 0], c=col, s=0.8, linewidths=0)
        ax.add_patch(Polygon(corners(b), closed=True, fc=col, alpha=0.18, lw=0))
        ax.add_patch(Polygon(corners(b), closed=True, fill=False, ec=col, lw=1.6))
        front = np.array(b['center'][:2]) + b['lwh'][0] / 2 * np.array([np.cos(b['yaw']), np.sin(b['yaw'])])
        ax.plot([-b['center'][1], -front[1]], [b['center'][0], front[0]], c=col, lw=1.2)  # heading
    ax.add_patch(plt.Rectangle((-0.95, -2.3), 1.9, 4.6, fc='white', ec='none'))  # ego car
    ax.set_xlim(-RANGE, RANGE); ax.set_ylim(-RANGE, RANGE); ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color('#3a3d44')
    ax.text(0.01, 0.99, f"bird's-eye view, {2 * RANGE} m x {2 * RANGE} m, forward = up", transform=ax.transAxes,
            color='#9a9da4', fontsize=9, va='top')
    out = f'{args.out}/{scene}/{i:03d}.png'
    fig.savefig(out, dpi=100, facecolor=BG)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scene', required=True)
    ap.add_argument('--boxes', default='outputs/zeroshot/boxes_ego.json')
    ap.add_argument('--dets', default='cache/qwen3vl-4b')
    ap.add_argument('--dvgt', default='cache/dvgt')
    ap.add_argument('--dataroot', default='data/nuscenes-mini')
    ap.add_argument('--out', default='outputs/vis')
    ap.add_argument('--scale', type=float, default=1.0, help="the --scale the boxes were lifted with")
    ap.add_argument('--min-score', type=float, default=0.0)
    ap.add_argument('--classes', default='', help='comma-separated free-text queries of an open-vocabulary run')
    ap.add_argument('--fps', type=float, default=2)  # nuScenes keyframes are 2 Hz, so this is real time
    ap.add_argument('--workers', type=int, default=4)
    args = ap.parse_args()

    global NUSC, BOXES, COLOURS, NAMES, KEY
    if args.classes:  # one colour per query, keyed like the lifted labels
        queries = args.classes.split(',')
        COLOURS = {normalize_label(q): c for q, c in zip(queries, list(COLOURS.values()))}
        NAMES, KEY = {normalize_label(q): q for q in queries}, 'query'
    NUSC = NuScenes('v1.0-mini', args.dataroot, verbose=False)
    BOXES = json.load(open(args.boxes))
    scene = next(s for s in NUSC.scene if s['name'] == args.scene)
    samples = scene_samples(NUSC, scene)
    os.makedirs(f'{args.out}/{args.scene}', exist_ok=True)
    with Pool(args.workers) as pool:  # forked workers inherit NUSC and BOXES
        pool.map(render, [(args, args.scene, i, len(samples), s) for i, s in enumerate(samples)])

    frames, base = f'{args.out}/{args.scene}/%03d.png', f'{args.out}/{args.scene}'
    ff = ['ffmpeg', '-y', '-loglevel', 'error', '-framerate', str(args.fps), '-i', frames]
    subprocess.run(ff + ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2',
                         f'{base}.mp4'], check=True)
    subprocess.run(ff + ['-vf', 'scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];'
                         '[b][p]paletteuse=dither=bayer', f'{base}.gif'], check=True)
    print(f'{len(samples)} frames -> {base}.mp4, {base}.gif')


if __name__ == '__main__':
    main()
