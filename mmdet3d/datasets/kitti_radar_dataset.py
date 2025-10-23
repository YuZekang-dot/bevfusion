from os import path as osp
import os
from typing import Any, Dict, List

import mmcv
import numpy as np

from mmdet.datasets import DATASETS

from .custom_3d import Custom3DDataset
from ..core.bbox import LiDARInstance3DBoxes, box_np_ops
import torch
from mmdet3d.core.bbox.iou_calculators.iou3d_calculator import (
    BboxOverlaps3D,
    BboxOverlapsNearest3D,
)


@DATASETS.register_module()
class KittiRadarDataset(Custom3DDataset):
    CLASSES = ('Car', 'Truck', 'Cyclist')

    def __init__(
        self,
        ann_file,
        pipeline=None,
        dataset_root=None,
        classes=None,
        test_mode=False,
        filter_empty_gt=False,
        box_type_3d='LiDAR',
        modality=None,
        pc_range=None,
    ) -> None:
        super().__init__(
            dataset_root=dataset_root,
            ann_file=ann_file,
            pipeline=pipeline,
            classes=classes or self.CLASSES,
            modality=modality,
            box_type_3d=box_type_3d,
            filter_empty_gt=filter_empty_gt,
            test_mode=test_mode,
        )
        self.pc_range = pc_range
        if self.modality is None:
            self.modality = dict(use_camera=True, use_lidar=True, use_radar=False, use_map=False, use_external=False)

    def load_annotations(self, ann_file):
        data = mmcv.load(ann_file)
        self.metadata = data.get('metadata', {})
        data_infos = data['infos']
        return data_infos

    def get_data_info(self, index: int) -> Dict[str, Any]:
        info = self.data_infos[index]
        data = dict(
            sample_idx=info['sample_idx'],
            lidar_path=info['lidar_path'],
            image_paths=info.get('image_paths', []),
            timestamp=info.get('timestamp', 0),
        )

        # calibration for transforms
        P0 = info.get('P0', np.eye(4, dtype=np.float32))
        R0_rect = info.get('R0_rect', np.eye(4, dtype=np.float32))
        Tr_velo_to_cam = info.get('Tr_velo_to_cam', np.eye(4, dtype=np.float32))
        data['P0'] = P0
        data['R0_rect'] = R0_rect
        data['Tr_velo_to_cam'] = Tr_velo_to_cam

        # Build camera meta similar to NuScenesDataset for BEVFusion
        if self.modality.get('use_camera', False):
            # Prefer cams dict if available
            cam_list = []
            if 'cams' in info and isinstance(info['cams'], dict):
                cam_list = list(info['cams'].values())
                data['image_paths'] = [c['data_path'] for c in cam_list]
                camera_intrinsics = [np.eye(4, dtype=np.float32) for _ in cam_list]
                lidar2camera = []
                lidar2image = []
                camera2ego = []
                camera2lidar = []
                for cam in cam_list:
                    intr = np.eye(4, dtype=np.float32)
                    intr[:3, :3] = cam.get('cam_intrinsic', np.eye(3, dtype=np.float32))
                    camera_intrinsics[cam_list.index(cam)] = intr

                    # camera to lidar from converter
                    c2l = np.eye(4, dtype=np.float32)
                    c2l[:3, :3] = cam.get('sensor2lidar_rotation', np.eye(3, dtype=np.float32))
                    c2l[:3, 3] = cam.get('sensor2lidar_translation', np.zeros(3, dtype=np.float32))
                    camera2lidar.append(c2l)
                    # lidar to camera is inverse
                    l2c = np.linalg.inv(c2l)
                    lidar2camera.append(l2c)
                    # lidar to image
                    lidar2image.append(intr @ l2c)
                    # no ego frames, set identity
                    camera2ego.append(np.eye(4, dtype=np.float32))
            else:
                # Single camera fallback using P0/R0_rect/Tr_velo_to_cam
                camera_intrinsics = [P0]
                l2c = Tr_velo_to_cam
                lidar2camera = [l2c]
                lidar2image = [P0 @ l2c]
                camera2lidar = [np.linalg.inv(l2c)]
                camera2ego = [np.eye(4, dtype=np.float32)]

            data['camera_intrinsics'] = camera_intrinsics
            data['lidar2camera'] = lidar2camera
            data['lidar2image'] = lidar2image
            data['camera2lidar'] = camera2lidar
            data['camera2ego'] = camera2ego

        # lidar to ego (no IMU/ego frame in KITTI here), set identity
        data['lidar2ego'] = np.eye(4, dtype=np.float32)
        # default augment matrices (will be updated by pipeline transforms)
        data['img_aug_matrix'] = [np.eye(4, dtype=np.float32) for _ in data.get('image_paths', [None])]
        data['lidar_aug_matrix'] = np.eye(4, dtype=np.float32)

        # If using radar modality, reuse lidar_path as radar input (single sweep)
        # and wrap in list to match BEVFusion's expected structure
        if self.modality.get('use_radar', False):
            data['radar_path'] = info['lidar_path']

        annos = self.get_ann_info(index)
        data['ann_info'] = annos
        return data

    def get_ann_info(self, index: int) -> Dict[str, Any]:
        info = self.data_infos[index]
        boxes_cam = info.get('gt_boxes_cam', np.zeros((0, 7), dtype=np.float32))
        names = info.get('gt_names', np.array([], dtype=object))

        # convert camera boxes (x,y,z,h,w,l,ry) to LiDAR boxes (x,y,z,w,l,h,yaw)
        if boxes_cam.shape[0] > 0:
            boxes_lidar = box_np_ops.box_camera_to_lidar(
                boxes_cam, info.get('R0_rect', np.eye(4, dtype=np.float32)), info.get('Tr_velo_to_cam', np.eye(4, dtype=np.float32))
            )
        else:
            boxes_lidar = np.zeros((0, 7), dtype=np.float32)

        gt_labels_3d: List[int] = []
        for cls in names:
            cls_name = str(cls)
            gt_labels_3d.append(self.CLASSES.index(cls_name) if cls_name in self.CLASSES else -1)
        if len(gt_labels_3d):
            gt_labels_3d = np.array(gt_labels_3d, dtype=np.int64)
        else:
            gt_labels_3d = np.zeros((0,), dtype=np.int64)

        gt_bboxes_3d = LiDARInstance3DBoxes(boxes_lidar, box_dim=7, origin=(0.5, 0.5, 0.0))

        anns = dict(
            gt_bboxes_3d=gt_bboxes_3d,
            gt_labels_3d=gt_labels_3d,
            gt_names=names,
        )
        return anns

    def format_results(self, results, jsonfile_prefix=None):
        """Format and optionally dump results.

        For KITTI-Radar test-time export, generate a `label` folder with one
        txt per sample in KITTI-style 16-field lines. Fields 1, 9-11, 12-14,
        15, 16 are populated from predictions; others are filled with 0.

        Args:
            results (list[dict]): per-sample detection outputs.
            jsonfile_prefix (str|None): unused here.

        Returns:
            tuple: (results, out_dir)
        """
        out_dir = osp.join(self.dataset_root, 'label')
        try:
            os.makedirs(out_dir, exist_ok=True)
            self._dump_kitti_style_labels(results, out_dir)
        except Exception as e:
            # Don't crash formatting; just notify in logs
            print(f"[KittiRadarDataset] Warning: failed to write labels: {e}")
        return results, out_dir

    def _dump_kitti_style_labels(self, results, out_dir: str):
        """Write predictions to KITTI-style txt files with 16 fields.

        Required fields to be correct per user spec:
        1 class, 9-11 h,w,l, 12-14 center x,y,z (camera bottom center),
        15 rotation ry (camera), 16 score. Others filled as 0.
        """
        assert len(results) == len(self.data_infos), 'results/data length mismatch'

        for idx, det in enumerate(results):
            info = self.data_infos[idx]
            # File name: match input id, like 000001.txt
            sid = str(info.get('sample_idx', idx))
            fname = f"{int(sid):06d}.txt" if sid.isdigit() else f"{sid}.txt"
            out_path = osp.join(out_dir, fname)

            lines = []
            if det and det.get('boxes_3d', None) is not None and det['boxes_3d'].tensor.shape[0] > 0:
                boxes = det['boxes_3d']  # LiDARInstance3DBoxes, bottom-center (x,y,z,w,l,h,yaw)
                scores = det.get('scores_3d')
                labels = det.get('labels_3d')

                # Fetch calibration
                R0 = info.get('R0_rect') if info.get('R0_rect') is not None else np.eye(4, dtype=np.float32)
                Tr = info.get('Tr_velo_to_cam') if info.get('Tr_velo_to_cam') is not None else np.eye(4, dtype=np.float32)
                RT = (R0 @ Tr).T  # for (x,y,z,1) @ RT to go lidar->cam

                b = boxes.tensor.detach().cpu().numpy()
                # centers lidar -> camera
                ones = np.ones((b.shape[0], 1), dtype=b.dtype)
                xyz1 = np.concatenate([b[:, 0:3], ones], axis=1)
                xyz_cam = xyz1 @ RT
                xyz_cam = xyz_cam[:, :3]

                # dims: lidar (w,l,h) -> camera needs (h,w,l)
                h = b[:, 5:6]
                w = b[:, 3:4]
                l = b[:, 4:5]

                # yaw: lidar(yaw around z) -> camera ry around y
                yaw_lidar = b[:, 6]
                ry = -yaw_lidar - np.pi / 2.0

                sc = scores.detach().cpu().numpy() if scores is not None else np.ones((b.shape[0],), dtype=b.dtype)
                lb = labels.detach().cpu().numpy() if labels is not None else np.zeros((b.shape[0],), dtype=np.int64)

                for i in range(b.shape[0]):
                    cls_idx = int(lb[i])
                    cls_name = self.CLASSES[cls_idx] if 0 <= cls_idx < len(self.CLASSES) else 'Car'
                    # Fields: [type, trunc, occ, alpha, bbox(4), h,w,l, x,y,z, ry, score]
                    fields = [
                        cls_name,              # 1
                        0.0,                    # 2 truncation
                        0,                      # 3 occlusion
                        0.0,                    # 4 alpha
                        0.0, 0.0, 0.0, 0.0,     # 5-8 bbox 2D (not predicted)
                        float(h[i, 0]),         # 9 h
                        float(w[i, 0]),         # 10 w
                        float(l[i, 0]),         # 11 l
                        float(xyz_cam[i, 0]),   # 12 x (cam)
                        float(xyz_cam[i, 1]),   # 13 y (cam)
                        float(xyz_cam[i, 2]),   # 14 z (cam)
                        float(ry[i]),           # 15 ry
                        float(sc[i]),           # 16 score
                    ]

                    # format line
                    line = (
                        f"{fields[0]} "
                        + " ".join([
                            f"{fields[j]:.6f}" if isinstance(fields[j], float) else str(fields[j])
                            for j in range(1, 16)
                        ])
                    )
                    lines.append(line)

            with open(out_path, 'w', encoding='utf-8') as f:
                if lines:
                    f.write("\n".join(lines))
                else:
                    f.write("")
        print(f"[KittiRadarDataset] Wrote prediction labels to: {out_dir}")

    def evaluate(self, results, metric='bbox', iou_thr=0.5, **kwargs):
        """严格参照 KITTI 标准计算 BEV 与 3D 的 AP/mAP（40 点插值，IoU=0.5）。

        规则要点：
        - 按图像、按类别独立评测；预测按 score 降序；贪心一一匹配（每种 IoU 度量分别独立匹配）。
        - IoU 阈值统一为 iou_thr（默认 0.5）。
        - AP 使用 KITTI 新标准 40 采样点插值：对 recall 在 [0,1] 均匀 40 点采样，取该点及右侧的最大 precision 的均值。
        - 输出：每类 AP_BEV@0.5、AP_3D@0.5，以及 mAP_BEV@0.5、mAP_3D@0.5。

        实现细节：
        - IoU 3D 使用 BboxOverlaps3D；BEV IoU 使用 BboxOverlapsNearest3D（旋转矩形在 BEV）。
        - 预测与 GT 若 box 维度 >7（如含速度），IoU 统一截取前 7 维 [x,y,z,w,l,h,yaw]。
        - 对于没有 GT 的类别，不参与该项 mAP 的分母。
        """
        assert len(results) == len(self), 'Results length mismatch.'

        # coordinate string for IoU calculator
        coord_str = (
            self.box_mode_3d.name.lower()
            if hasattr(self.box_mode_3d, "name")
            else str(self.box_mode_3d).lower()
        )
        iou3d_calc = BboxOverlaps3D(coordinate=coord_str)
        iou_bev_calc = BboxOverlapsNearest3D(coordinate=coord_str)

        num_classes = len(self.CLASSES)

        # Aggregate GT boxes per image per class
        gt_boxes_per_img = []       # list of length = num_images, each: dict{cls: Tensor[M_c,7]}
        gt_counts_per_cls = [0 for _ in range(num_classes)]
        for idx in range(len(self)):
            ann = self.get_ann_info(idx)
            gt_boxes: LiDARInstance3DBoxes = ann['gt_bboxes_3d']
            gt_labels = ann['gt_labels_3d']
            gt_t = gt_boxes.tensor
            # force 7-dim for IoU purposes
            if gt_t.size(-1) > 7:
                gt_t = gt_t[..., :7]
            per_cls = {}
            for c in range(num_classes):
                mask = (gt_labels == c)
                if mask.sum() > 0:
                    per_cls[c] = gt_t[mask]
                    gt_counts_per_cls[c] += int(mask.sum())
                else:
                    per_cls[c] = gt_t.new_zeros((0, 7))
            gt_boxes_per_img.append(per_cls)

        # Aggregate detections per class across all images
        dets_per_cls = {c: [] for c in range(num_classes)}  # each item: (img_idx, score, box7 Tensor[7])
        for idx in range(len(self)):
            det = results[idx]
            if 'boxes_3d' not in det:
                continue
            boxes: LiDARInstance3DBoxes = det['boxes_3d']
            scores = det.get('scores_3d', torch.ones((boxes.tensor.shape[0],), device=boxes.tensor.device))
            labels = det.get('labels_3d', torch.zeros((boxes.tensor.shape[0],), dtype=torch.long, device=boxes.tensor.device))
            pred_t = boxes.tensor
            # force 7-dim
            if pred_t.size(-1) > 7:
                pred_t = pred_t[..., :7]
            # move to CPU for safe numpy ops in IoU path
            pred_t = pred_t.detach().cpu()
            scores = scores.detach().cpu()
            labels = labels.detach().cpu()
            for j in range(pred_t.shape[0]):
                c = int(labels[j])
                if c < 0 or c >= num_classes:
                    continue
                dets_per_cls[c].append((idx, float(scores[j].item()), pred_t[j:j+1]))

        # 40 点插值的 AP 计算函数
        def ap_40_from_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
            # precision 包络（从右向左单调不降）
            mpre = precisions.copy()
            for i in range(mpre.size - 2, -1, -1):
                mpre[i] = max(mpre[i], mpre[i + 1])
            # 40 个等间隔 recall 采样点
            recall_samples = np.linspace(0.0, 1.0, 40)
            p_interp = []
            for r in recall_samples:
                # 找到 recalls >= r 的最大 precision
                inds = np.where(recalls >= r)[0]
                p_interp.append(float(mpre[inds[0]]) if inds.size > 0 else 0.0)
            return float(np.mean(p_interp))

        # 按类别计算 AP（BEV 与 3D 各一次）
        ap3d_per_class = {}
        apbev_per_class = {}

        for c in range(num_classes):
            total_gt_c = gt_counts_per_cls[c]
            dets = dets_per_cls[c]
            if total_gt_c == 0:
                ap3d_per_class[self.CLASSES[c]] = 0.0
                apbev_per_class[self.CLASSES[c]] = 0.0
                continue

            # 预测按分数降序
            dets.sort(key=lambda x: x[1], reverse=True)

            # 两套匹配标记（3D / BEV 独立匹配）
            matched_3d = {}
            matched_bev = {}
            for img_idx in range(len(self)):
                m = gt_boxes_per_img[img_idx][c].shape[0]
                if m > 0:
                    matched_3d[img_idx] = np.zeros((m,), dtype=bool)
                    matched_bev[img_idx] = np.zeros((m,), dtype=bool)

            tp3d = np.zeros((len(dets),), dtype=np.float32)
            fp3d = np.zeros((len(dets),), dtype=np.float32)
            tpbev = np.zeros((len(dets),), dtype=np.float32)
            fpbev = np.zeros((len(dets),), dtype=np.float32)

            for i, (img_idx, score, box_pred) in enumerate(dets):
                gt_boxes_c = gt_boxes_per_img[img_idx][c]
                if gt_boxes_c.shape[0] == 0:
                    # 没有 GT：两个任务均计 FP
                    fp3d[i] = 1.0
                    fpbev[i] = 1.0
                    continue

                # 3D IoU 匹配
                ious3d = (
                    iou3d_calc(gt_boxes_c, box_pred, mode='iou')
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )
                best_gt_3d = int(np.argmax(ious3d))
                best_iou_3d = float(ious3d[best_gt_3d])
                if (
                    best_iou_3d >= iou_thr
                    and not matched_3d.get(img_idx, np.zeros(0, dtype=bool))[best_gt_3d]
                ):
                    tp3d[i] = 1.0
                    matched_3d[img_idx][best_gt_3d] = True
                else:
                    fp3d[i] = 1.0

                # BEV IoU 匹配（与 3D 独立）
                iousbev = (
                    iou_bev_calc(gt_boxes_c, box_pred, mode='iou')
                    .cpu()
                    .numpy()
                    .reshape(-1)
                )
                best_gt_bev = int(np.argmax(iousbev))
                best_iou_bev = float(iousbev[best_gt_bev])
                if (
                    best_iou_bev >= iou_thr
                    and not matched_bev.get(img_idx, np.zeros(0, dtype=bool))[best_gt_bev]
                ):
                    tpbev[i] = 1.0
                    matched_bev[img_idx][best_gt_bev] = True
                else:
                    fpbev[i] = 1.0

            # PR 与 AP(40点)
            tp3d_cum = np.cumsum(tp3d)
            fp3d_cum = np.cumsum(fp3d)
            rec3d = tp3d_cum / max(total_gt_c, 1)
            prec3d = tp3d_cum / np.maximum(tp3d_cum + fp3d_cum, 1e-12)
            ap3d = ap_40_from_pr(rec3d, prec3d)

            tpbev_cum = np.cumsum(tpbev)
            fpbev_cum = np.cumsum(fpbev)
            recbev = tpbev_cum / max(total_gt_c, 1)
            precbev = tpbev_cum / np.maximum(tpbev_cum + fpbev_cum, 1e-12)
            apbev = ap_40_from_pr(recbev, precbev)

            ap3d_per_class[self.CLASSES[c]] = float(ap3d)
            apbev_per_class[self.CLASSES[c]] = float(apbev)

        # mAP：仅对 GT>0 的类别取平均
        valid_cls = [c for c in range(num_classes) if gt_counts_per_cls[c] > 0]
        if len(valid_cls) > 0:
            mAP_3D = float(np.mean([ap3d_per_class[self.CLASSES[c]] for c in valid_cls]))
            mAP_BEV = float(np.mean([apbev_per_class[self.CLASSES[c]] for c in valid_cls]))
        else:
            mAP_3D, mAP_BEV = 0.0, 0.0

        metrics = {
            'AP_3D@0.5': ap3d_per_class,
            'AP_BEV@0.5': apbev_per_class,
            'mAP_3D@0.5': mAP_3D,
            'mAP_BEV@0.5': mAP_BEV,
        }

        # Optional: dump labels if requested
        out_dir = kwargs.get('out_dir', None)
        if out_dir is not None:
            os.makedirs(out_dir, exist_ok=True)
            self._dump_kitti_style_labels(results, out_dir)

        # 评估钩子会打印该 dict；配置中将 save_best/early_stop 监控设置为 mAP_3D@0.5
        return metrics
