"""nuScenes helpers. Only the evaluator uses calibration or ego poses; the model sees images alone.

Frame convention: DVGT-2 predicts points in each keyframe's own ego frame, at the CAM_FRONT timestamp. All 3D boxes
of this project live in that frame, with nuScenes' FLU axes (x forward, y left, z up).
"""
import os

import numpy as np
from nuscenes.utils.splits import create_splits_scenes

# DVGT-2's training camera order (tools/data_process/dataloaders/nuscene_loader.py in the DVGT repo).
CAMERAS = ['CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT', 'CAM_BACK', 'CAM_BACK_RIGHT', 'CAM_BACK_LEFT']

# The 10 nuScenes detection classes, and the phrase the VLM is prompted with for each.
DETECTION_CLASSES = {
    'car': 'car',
    'truck': 'truck',
    'bus': 'bus',
    'trailer': 'trailer',
    'construction_vehicle': 'construction vehicle',
    'pedestrian': 'pedestrian',
    'motorcycle': 'motorcycle',
    'bicycle': 'bicycle',
    'traffic_cone': 'traffic cone',
    'barrier': 'barrier',
}

# The devkit needs an attribute for every box; these are the most common per class.
DEFAULT_ATTRIBUTE = {
    'car': 'vehicle.parked', 'truck': 'vehicle.parked', 'bus': 'vehicle.moving', 'trailer': 'vehicle.parked',
    'construction_vehicle': 'vehicle.parked', 'pedestrian': 'pedestrian.moving',
    'motorcycle': 'cycle.without_rider', 'bicycle': 'cycle.without_rider', 'traffic_cone': '', 'barrier': '',
}


def split_scenes(nusc, split):
    """split: a devkit split name (mini_train, mini_val, ...) or 'mini' for all 10 mini scenes."""
    names = set(create_splits_scenes()['mini_train'] + create_splits_scenes()['mini_val']) if split == 'mini' \
        else set(create_splits_scenes()[split])
    return [s for s in nusc.scene if s['name'] in names]


def scene_samples(nusc, scene):
    samples, token = [], scene['first_sample_token']
    while token:
        samples.append(nusc.get('sample', token))
        token = samples[-1]['next']
    return samples


def camera_paths(nusc, sample):
    return [os.path.join(nusc.dataroot, nusc.get('sample_data', sample['data'][cam])['filename']) for cam in CAMERAS]


def ref_ego_pose(nusc, sample):
    """The ego pose DVGT-2's points refer to: the one at the CAM_FRONT timestamp. Evaluation only."""
    return nusc.get('ego_pose', nusc.get('sample_data', sample['data']['CAM_FRONT'])['ego_pose_token'])


def lidar_in_ref_ego(nusc, sample):
    """LIDAR_TOP points [N, 3] in the sample's reference ego frame. Used only to check DVGT-2's geometry."""
    from nuscenes.utils.data_classes import LidarPointCloud
    from nuscenes.utils.geometry_utils import transform_matrix
    from pyquaternion import Quaternion

    sd = nusc.get('sample_data', sample['data']['LIDAR_TOP'])
    pc = LidarPointCloud.from_file(os.path.join(nusc.dataroot, sd['filename']))
    calib = nusc.get('calibrated_sensor', sd['calibrated_sensor_token'])
    pose, ref = nusc.get('ego_pose', sd['ego_pose_token']), ref_ego_pose(nusc, sample)
    lidar_to_ref = (transform_matrix(ref['translation'], Quaternion(ref['rotation']), inverse=True)
                    @ transform_matrix(pose['translation'], Quaternion(pose['rotation']))
                    @ transform_matrix(calib['translation'], Quaternion(calib['rotation'])))
    pc.transform(lidar_to_ref)
    return pc.points[:3].T.astype(np.float32)


def ego_box_to_global(nusc, sample, center, lwh, yaw):
    """A box in the keyframe's ego frame -> devkit format (global translation, size as w l h, rotation wxyz).
    Evaluation only: uses the GT ego pose."""
    from pyquaternion import Quaternion

    pose = ref_ego_pose(nusc, sample)
    q_pose = Quaternion(pose['rotation'])
    translation = q_pose.rotate(np.asarray(center, dtype=np.float64)) + np.asarray(pose['translation'])
    rotation = q_pose * Quaternion(axis=[0, 0, 1], angle=yaw)
    return translation.tolist(), [lwh[1], lwh[0], lwh[2]], rotation.elements.tolist()


def gt_boxes_in_ref_ego(nusc, sample):
    """GT detection boxes of a keyframe in its reference ego frame: list of {label, center, lwh, yaw}.
    Boxes without LiDAR or radar points are dropped, as the devkit's evaluation does."""
    from nuscenes.eval.detection.utils import category_to_detection_name
    from pyquaternion import Quaternion

    pose = ref_ego_pose(nusc, sample)
    q_inv, t = Quaternion(pose['rotation']).inverse, np.asarray(pose['translation'])
    boxes = []
    for token in sample['anns']:
        ann = nusc.get('sample_annotation', token)
        label = category_to_detection_name(ann['category_name'])
        if label is None or ann['num_lidar_pts'] + ann['num_radar_pts'] == 0:
            continue
        q = q_inv * Quaternion(ann['rotation'])
        w, l, h = ann['size']
        boxes.append({'label': label, 'center': q_inv.rotate(np.asarray(ann['translation']) - t).tolist(),
                      'lwh': [l, w, h], 'yaw': float(q.yaw_pitch_roll[0])})
    return boxes
