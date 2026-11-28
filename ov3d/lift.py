"""Stage 3: lift 2D boxes to 3D boxes with DVGT-2's pointmaps, and merge the cameras.

For each 2D box: take the pointmap pixels inside the box shrunk by 10% per side, keep the confident ones, drop the
ground (a RANSAC plane fitted once per keyframe) and anything far above it, cluster with DBSCAN and keep the main
near cluster. The 3D box: a BEV minimum-area rectangle (centre, l, w, yaw) and a height from the ground to the top
of the cluster. These are visible-surface boxes: occluded sides make them too small and pull the centre towards
the camera. `complete_box` (optional) grows each box to its class's typical size, away from the camera.
"""
import numpy as np
from sklearn.cluster import DBSCAN

from .nusc import DETECTION_CLASSES

SYNONYMS = {'person': 'pedestrian', 'people': 'pedestrian', 'man': 'pedestrian', 'woman': 'pedestrian',
            'child': 'pedestrian', 'cyclist': 'bicycle', 'bike': 'bicycle', 'motorbike': 'motorcycle',
            'scooter': 'motorcycle', 'cone': 'traffic_cone', 'van': 'car', 'suv': 'car', 'taxi': 'car',
            'jersey barrier': 'barrier', 'construction barrier': 'barrier', 'excavator': 'construction_vehicle'}
_PHRASE_TO_CLASS = {v: k for k, v in DETECTION_CLASSES.items()}

# BEV centre distance under which two same-class boxes are duplicates (cameras overlap at their borders).
NMS_RADIUS = {'car': 1.5, 'truck': 2.5, 'bus': 3.0, 'trailer': 3.0, 'construction_vehicle': 2.5,
              'pedestrian': 0.5, 'motorcycle': 0.8, 'bicycle': 0.8, 'traffic_cone': 0.4, 'barrier': 0.8}

# Mean box size (l, w, h) per class on the nuScenes training set (mmdetection3d's nuScenes anchor sizes). A dataset
# prior, not calibration. nuScenes annotates barriers with l < w; complete_box tries both orientations anyway.
PRIOR_LWH = {'car': [4.61, 1.95, 1.72], 'truck': [6.74, 2.46, 2.73], 'bus': [11.19, 2.94, 3.47],
             'trailer': [12.01, 2.87, 3.82], 'construction_vehicle': [6.38, 2.73, 3.13],
             'pedestrian': [0.73, 0.66, 1.76], 'motorcycle': [2.10, 0.76, 1.44], 'bicycle': [1.68, 0.60, 1.27],
             'traffic_cone': [0.40, 0.40, 1.06], 'barrier': [0.49, 2.49, 0.98]}


def normalize_label(label):
    """VLM label -> nuScenes class name if it is one (plurals and common synonyms too), else the label itself."""
    label = label.strip().lower().replace('_', ' ')
    for cand in (label, label.rstrip('s'), label[:-2] if label.endswith('es') else label):
        if cand in _PHRASE_TO_CLASS:
            return _PHRASE_TO_CLASS[cand]
        if cand in SYNONYMS:
            return SYNONYMS[cand]
    return label


def fit_ground(points, conf, iters=300, thresh=0.15, max_range=30.0, seed=0):
    """RANSAC plane over the low, near, confident points of all cameras. Returns (n, d) with n.p + d = height."""
    pts = points.reshape(-1, 3).astype(np.float32)
    c = conf.reshape(-1).astype(np.float32)
    keep = (np.linalg.norm(pts[:, :2], axis=1) < max_range) & (pts[:, 2] > -3) & (pts[:, 2] < 1) \
        & (c >= np.quantile(c, 0.5))
    pts = pts[keep]
    rng = np.random.default_rng(seed)
    if len(pts) > 50000:
        pts = pts[rng.choice(len(pts), 50000, replace=False)]
    best, best_count = (np.array([0, 0, 1.0]), 0.0), -1
    for _ in range(iters):
        p0, p1, p2 = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(p1 - p0, p2 - p0)
        if np.linalg.norm(n) < 1e-6 or abs(n[2]) / np.linalg.norm(n) < 0.9:  # only near-horizontal planes
            continue
        n = n / np.linalg.norm(n) * np.sign(n[2])
        count = (np.abs(pts @ n - n @ p0) < thresh).sum()
        if count > best_count:
            best, best_count = (n, -n @ p0), count
    n, d = best
    inliers = pts[np.abs(pts @ n + d) < thresh]  # least-squares refit z = a x + b y + c
    a, b, c0 = np.linalg.lstsq(np.c_[inliers[:, :2], np.ones(len(inliers))], inliers[:, 2], rcond=None)[0]
    n = np.array([-a, -b, 1.0]) / np.linalg.norm([-a, -b, 1.0])
    return n, -c0 / np.linalg.norm([-a, -b, 1.0])


def lift_box(points, conf, bbox, ground, pixel_scale, shrink_x=0.1, shrink_top=0.0, shrink_bottom=0.1,
             edge_thresh=0.03, eps0=0.2, eps_k=0.01, min_samples=5, select='central', min_height=0.2,
             max_height=4.5, conf_min=None, min_points=10, max_points=3000, seed=0):
    """points [H, W, 3] / conf [H, W] of one camera; bbox [x1, y1, x2, y2] in image pixels.

    shrink_*: fraction of the box cut per side (the top is kept by default: it is the object's top).
    edge_thresh: drop "flying pixels" at depth edges, whose range differs from a 4-neighbour by more than this
        fraction; they bridge the object and the background.
    select: 'near' = the nearest of the clusters with >= 30% of the largest one's points; 'central' = the cluster
        holding most of the points of the box's central region (40% of its width and height).
    Returns a dict (center [3], lwh [3], yaw, n_points, range) or None if there is no usable cluster.
    """
    H, W = conf.shape
    x1, y1, x2, y2 = np.asarray(bbox, dtype=np.float32) * pixel_scale
    bw, bh = x2 - x1, y2 - y1
    u1, u2 = int(np.floor(x1 + bw * shrink_x)), int(np.ceil(x2 - bw * shrink_x))
    v1, v2 = int(np.floor(y1 + bh * shrink_top)), int(np.ceil(y2 - bh * shrink_bottom))
    u1, v1, u2, v2 = max(u1, 0), max(v1, 0), min(max(u2, u1 + 1), W), min(max(v2, v1 + 1), H)
    crop = points[v1:v2, u1:u2].astype(np.float32)
    keep = np.isfinite(crop).all(-1)
    if edge_thresh:
        r = np.linalg.norm(crop, axis=-1)
        jump = np.zeros_like(r)
        jump[1:] = np.maximum(jump[1:], np.abs(r[1:] - r[:-1]))
        jump[:-1] = np.maximum(jump[:-1], np.abs(r[1:] - r[:-1]))
        jump[:, 1:] = np.maximum(jump[:, 1:], np.abs(r[:, 1:] - r[:, :-1]))
        jump[:, :-1] = np.maximum(jump[:, :-1], np.abs(r[:, 1:] - r[:, :-1]))
        keep &= jump <= edge_thresh * r
    vv, uu = np.mgrid[v1:v2, u1:u2]
    cx0, cy0 = (x1 + x2) / 2, (y1 + y2) / 2
    central = (np.abs(uu - cx0) <= 0.2 * bw) & (np.abs(vv - cy0) <= 0.2 * bh)
    pts, c, central = crop.reshape(-1, 3), conf[v1:v2, u1:u2].reshape(-1).astype(np.float32), central.reshape(-1)
    n, d = ground
    h = pts @ n + d
    keep = keep.reshape(-1) & (h > min_height) & (h < max_height)
    if conf_min is not None:
        keep &= c >= conf_min
    pts, h, central = pts[keep], h[keep], central[keep]
    if len(pts) < min_points:
        return None
    if len(pts) > max_points:
        idx = np.random.default_rng(seed).choice(len(pts), max_points, replace=False)
        pts, h, central = pts[idx], h[idx], central[idx]

    rng_ = np.linalg.norm(pts[:, :2], axis=1)
    eps = eps0 + eps_k * np.median(rng_)  # depth noise grows with range
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(pts)
    ids, counts = np.unique(labels[labels >= 0], return_counts=True)
    if len(ids) == 0:
        return None
    if select == 'central' and (central & (labels >= 0)).any():
        cid = np.bincount(labels[central & (labels >= 0)]).argmax()
    else:
        big = ids[counts >= 0.3 * counts.max()]
        cid = min(big, key=lambda i: np.median(rng_[labels == i]))
    pts, h = pts[labels == cid], h[labels == cid]
    if len(pts) < min_points:
        return None

    import cv2
    corners = cv2.boxPoints(cv2.minAreaRect(pts[:, :2].astype(np.float32)))
    e0, e1 = corners[1] - corners[0], corners[2] - corners[1]
    l_edge, w_edge = (e0, e1) if np.linalg.norm(e0) >= np.linalg.norm(e1) else (e1, e0)
    cx, cy = corners.mean(0)
    top = np.quantile(h, 0.98)
    ground_z = -(n[0] * cx + n[1] * cy + d) / n[2]
    return {'center': [float(cx), float(cy), float(ground_z + top / 2)],
            'lwh': [float(np.linalg.norm(l_edge)), float(np.linalg.norm(w_edge)), float(top)],
            'yaw': float(np.arctan2(l_edge[1], l_edge[0])),
            'n_points': int(len(pts)), 'range': float(np.hypot(cx, cy))}


def complete_box(box, label):
    """Amodal box from a visible-surface box: the class's prior size, placed so the faces towards the camera (taken
    at the ego origin) stay where they were seen. Of the two orientations (the visible rectangle's long side as the
    object's length or as its width) the one whose observed extents are closer to the prior wins (log-ratio).
    Boxes of other (open-vocabulary) labels are returned unchanged."""
    if label not in PRIOR_LWH:
        return box
    L, W, H = PRIOR_LWH[label]
    l, w, h = [max(v, 1e-2) for v in box['lwh']]
    cx, cy, cz = box['center']
    best = None
    for yaw, lo, wo in [(box['yaw'], l, w), (box['yaw'] + np.pi / 2, w, l)]:
        cost = abs(np.log(lo / L)) + abs(np.log(wo / W))
        c, s = np.cos(yaw), np.sin(yaw)
        ou, ov = -(c * cx + s * cy), s * cx - c * cy  # the ego origin in the box's axes
        du = -np.sign(ou) * (L - lo) / 2 if abs(ou) > lo / 2 else 0.0  # keep the near face, move the far one
        dv = -np.sign(ov) * (W - wo) / 2 if abs(ov) > wo / 2 else 0.0
        if best is None or cost < best[0]:
            best = (cost, cx + c * du - s * dv, cy + s * du + c * dv, yaw)
    _, x, y, yaw = best
    return {**box, 'center': [float(x), float(y), float(cz - h / 2 + H / 2)], 'lwh': [L, W, H],
            'yaw': float((yaw + np.pi) % (2 * np.pi) - np.pi)}


def bev_nms(boxes):
    """Greedy, per class: drop a box whose BEV centre is within NMS_RADIUS of a higher-scoring kept box."""
    kept = []
    for b in sorted(boxes, key=lambda b: -b['score']):
        r = NMS_RADIUS.get(b['label'], 1.0)
        if all(k['label'] != b['label'] or np.hypot(k['center'][0] - b['center'][0], k['center'][1] - b['center'][1]) > r
               for k in kept):
            kept.append(b)
    return kept


def lift_sample(points, conf, dets_per_cam, cameras, image_width=1600, conf_quantile=0.2, amodal=False, **lift_kw):
    """points [V, H, W, 3], conf [V, H, W]; dets_per_cam {camera: [det]}. Returns the merged 3D boxes (ego frame).
    amodal: complete each box to its class's prior size before the cross-camera NMS."""
    ground = fit_ground(points, conf)
    conf_min = float(np.quantile(conf, conf_quantile))
    pixel_scale = points.shape[2] / image_width
    boxes = []
    for v, cam in enumerate(cameras):
        for det in dets_per_cam.get(cam, {}).get('dets', []):
            box = lift_box(points[v], conf[v], det['bbox'], ground, pixel_scale, conf_min=conf_min, **lift_kw)
            if box is not None:
                label = normalize_label(det['label'])
                if amodal:
                    box = complete_box(box, label)
                boxes.append({**box, 'label': label, 'raw_label': det['label'],
                              'score': det['score'], 'camera': cam, 'bbox_2d': det['bbox']})
    return bev_nms(boxes), ground
