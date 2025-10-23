import os
import os.path as osp
import pickle
from typing import Dict, List, Tuple

import mmcv
import numpy as np


def read_split_list(root: str, split: str) -> List[str]:
    split_file = osp.join(root, 'ImageSets', f'{split}.txt')
    assert osp.exists(split_file), f'Missing split file: {split_file}'
    with open(split_file, 'r') as f:
        ids = [line.strip() for line in f.readlines() if line.strip()]
    return ids


def parse_calib(calib_path: str) -> Dict[str, np.ndarray]:
    data = {}
    with open(calib_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            key, values = line.split(':', 1)
            vals = [float(x) for x in values.strip().split()]
            if key.startswith('P'):
                arr = np.array(vals, dtype=np.float32).reshape(3, 4)
                # promote to 4x4
                P = np.eye(4, dtype=np.float32)
                P[:3, :4] = arr
                data[key] = P
            elif key in ('R0_rect', 'R_rect', 'R0'):
                arr = np.array(vals, dtype=np.float32).reshape(3, 3)
                R = np.eye(4, dtype=np.float32)
                R[:3, :3] = arr
                data['R0_rect'] = R
            elif key.lower().startswith('tr_velo_to_cam') or key.startswith('Tr_velo_to_cam'):
                arr = np.array(vals, dtype=np.float32).reshape(3, 4)
                T = np.eye(4, dtype=np.float32)
                T[:3, :4] = arr
                data['Tr_velo_to_cam'] = T
            elif key.lower().startswith('tr_imu_to_velo') or key.startswith('Tr_imu_to_velo'):
                arr = np.array(vals, dtype=np.float32).reshape(3, 4)
                T = np.eye(4, dtype=np.float32)
                T[:3, :4] = arr
                data['Tr_imu_to_velo'] = T
    # Fallbacks
    if 'R0_rect' not in data:
        data['R0_rect'] = np.eye(4, dtype=np.float32)
    if 'P0' not in data:
        # default 640x480 focal place-holder
        P = np.eye(4, dtype=np.float32)
        P[0, 0] = 600.0
        P[1, 1] = 600.0
        P[0, 2] = 320.0
        P[1, 2] = 240.0
        data['P0'] = P
    return data


def parse_label_file(label_path: str) -> Tuple[np.ndarray, List[str]]:
    """Parse KITTI style label_2 file into camera boxes and class names.

    Returns boxes_cam (N, 7) in camera coords with layout [x, y, z, h, w, l, ry]
    and names (list[str]). Missing or empty file returns empty arrays.
    """
    if not osp.exists(label_path):
        return np.zeros((0, 7), dtype=np.float32), []
    names = []
    boxes = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 15:
                # allow zero 2D bbox rows for ignored objects
                continue
            cls = parts[0]
            # keep only classes of interest
            if cls not in ['Car', 'Truck', 'Cyclist']:
                continue
            truncated = float(parts[1]); occluded = int(float(parts[2]))
            alpha = float(parts[3])
            # bbox2d = list(map(float, parts[4:8]))
            h = float(parts[8]); w = float(parts[9]); l = float(parts[10])
            x = float(parts[11]); y = float(parts[12]); z = float(parts[13])
            ry = float(parts[14])
            boxes.append([x, y, z, h, w, l, ry])
            names.append(cls)
    if len(boxes) == 0:
        return np.zeros((0, 7), dtype=np.float32), []
    return np.array(boxes, dtype=np.float32), names


def build_info_item(root: str, split_dir: str, idx: str) -> Dict:
    img_path = osp.join(split_dir, 'image_2', f'{idx}.png')
    if not osp.exists(img_path):
        # try jpg
        img_path = osp.join(split_dir, 'image_2', f'{idx}.jpg')
    lidar_path = osp.join(split_dir, 'velodyne', f'{idx}.bin')
    calib_path = osp.join(split_dir, 'calib', f'{idx}.txt')
    calib = parse_calib(calib_path)
    # Prefer P2 for image_2; fall back to P0 if only single P0 is provided
    P_cam = calib.get('P2', calib.get('P0'))
    info = dict(
        sample_idx=idx,
        lidar_path=lidar_path,
        image_paths=[img_path],
        timestamp=0,
        cams=dict(
            CAM2=dict(
                data_path=img_path,
                cam_intrinsic=P_cam[:3, :3].copy(),
                sensor2ego_rotation=np.eye(3, dtype=np.float32),
                sensor2ego_translation=np.zeros(3, dtype=np.float32),
                sensor2lidar_rotation=np.linalg.inv(calib['Tr_velo_to_cam'][:3, :3]).astype(np.float32),
                sensor2lidar_translation=(-calib['Tr_velo_to_cam'][:3, 3] @ np.linalg.inv(calib['Tr_velo_to_cam'][:3, :3]).T).astype(np.float32),
            )
        ),
        R0_rect=calib['R0_rect'],
        Tr_velo_to_cam=calib['Tr_velo_to_cam'],
        P0=P_cam,
    )
    return info


def create_kitti_radar_infos(dataset_root: str, info_prefix: str = 'kitti_radar'):
    """Create info files for KITTI-Radar dataset.

    This produces three pkl files: {prefix}_infos_train.pkl, _val.pkl, _test.pkl
    and also metadata with version and class names.
    """
    train_dir = osp.join(dataset_root, 'training')
    test_dir = osp.join(dataset_root, 'testing')

    splits = {
        'train': (train_dir, read_split_list(dataset_root, 'train')),
        'val': (train_dir, read_split_list(dataset_root, 'val')),
        'test': (test_dir, read_split_list(dataset_root, 'test')),
    }

    classes = ('Car', 'Truck', 'Cyclist')
    for split, (base_dir, ids) in splits.items():
        infos = []
        for idx in ids:
            info = build_info_item(dataset_root, base_dir, idx)
            # labels for train/val
            label_path = osp.join(base_dir, 'label_2', f'{idx}.txt')
            gt_boxes_cam, gt_names = parse_label_file(label_path)
            if gt_boxes_cam.shape[0] > 0:
                info.update(dict(gt_boxes_cam=gt_boxes_cam, gt_names=np.array(gt_names)))
            else:
                info.update(dict(gt_boxes_cam=np.zeros((0, 7), dtype=np.float32), gt_names=np.array([], dtype=np.object_)))
            infos.append(info)

        out = dict(
            metadata=dict(version='kitti_radar', classes=classes),
            infos=infos,
        )
        out_path = osp.join(dataset_root, f'{info_prefix}_infos_{split}.pkl')
        mmcv.dump(out, out_path)
        print(f'Wrote {len(infos)} infos to {out_path}')
