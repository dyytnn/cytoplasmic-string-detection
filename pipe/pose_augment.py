"""Pose augmentation that preserves string endpoints."""

from __future__ import annotations

import math
import random
import sys
from typing import Union

import cv2
import numpy as np


from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import colorstr
from ultralytics.utils.instance import Bboxes

from obb_augment import _build_crop_dataset  # noqa: E402 -- generic helper, safe to import (no live state)


class RandomResizedCropPose:
    """RandomResizedCrop for pose (2-keypoint) instances. Box visibility
    decided exactly like RandomResizedCropHBB (intersection/original-area
    >= min_visibility); keypoints transformed by the same linear map,
    clipped to bounds, visibility flag zeroed if a point falls outside."""

    def __init__(self, size: Union[int, tuple], scale: tuple = (0.5, 1.0), ratio: tuple = (3 / 4, 4 / 3),
                 min_visibility: float = 0.3, p: float = 1.0, interpolation: int = cv2.INTER_LINEAR):
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.scale = scale
        self.ratio = ratio
        self.min_visibility = min_visibility
        self.p = p
        self.interpolation = interpolation

    def _sample_crop(self, img_h: int, img_w: int):
        area = img_h * img_w
        log_ratio = math.log(self.ratio[0]), math.log(self.ratio[1])
        for _ in range(10):
            target_area = area * random.uniform(*self.scale)
            ar = math.exp(random.uniform(*log_ratio))
            crop_w = int(round(math.sqrt(target_area * ar)))
            crop_h = int(round(math.sqrt(target_area / ar)))
            if 0 < crop_w <= img_w and 0 < crop_h <= img_h:
                y1 = random.randint(0, img_h - crop_h)
                x1 = random.randint(0, img_w - crop_w)
                return y1, x1, crop_h, crop_w
        in_ratio = img_w / img_h
        if in_ratio < self.ratio[0]:
            crop_w = img_w
            crop_h = int(round(crop_w / self.ratio[0]))
        elif in_ratio > self.ratio[1]:
            crop_h = img_h
            crop_w = int(round(crop_h * self.ratio[1]))
        else:
            crop_h, crop_w = img_h, img_w
        return (img_h - crop_h) // 2, (img_w - crop_w) // 2, crop_h, crop_w

    def __call__(self, labels: dict) -> dict:
        if random.random() > self.p:
            return labels

        img = labels["img"]
        H, W = img.shape[:2]
        out_h, out_w = self.size
        y1, x1, ch, cw = self._sample_crop(H, W)
        y2, x2 = y1 + ch, x1 + cw

        labels["img"] = cv2.resize(img[y1:y2, x1:x2], (out_w, out_h), interpolation=self.interpolation)

        instances = labels.get("instances")
        if instances is None or len(instances) == 0:
            return labels

        bboxes_xywh = instances.bboxes.copy().astype(np.float32)  # (N,4) xywh norm
        if len(bboxes_xywh) == 0:
            return labels

        cx, cy, bw, bh = bboxes_xywh[:, 0] * W, bboxes_xywh[:, 1] * H, bboxes_xywh[:, 2] * W, bboxes_xywh[:, 3] * H
        bx1, by1, bx2, by2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2

        sx, sy = out_w / cw, out_h / ch
        bx1 = (bx1 - x1) * sx
        by1 = (by1 - y1) * sy
        bx2 = (bx2 - x1) * sx
        by2 = (by2 - y1) * sy

        ix1, iy1 = np.clip(bx1, 0, out_w), np.clip(by1, 0, out_h)
        ix2, iy2 = np.clip(bx2, 0, out_w), np.clip(by2, 0, out_h)
        inter_area = np.maximum(ix2 - ix1, 0) * np.maximum(iy2 - iy1, 0)
        orig_area = np.maximum(bx2 - bx1, 1) * np.maximum(by2 - by1, 1)
        # 2026-09-06 BUG FOUND & FIXED: CS objects are thin/elongated, so a box
        # can pass the area-ratio visibility check yet still come out of
        # clipping with a near-zero WIDTH or HEIGHT (e.g. clipped flush against
        # a crop edge). A degenerate (~0 px) target box feeds a ~0 area into
        # the pose/OKS loss and produced a box_loss/pose_loss NaN explosion
        # that poisoned training irrecoverably (seg_pose__s0, epoch ~94-95,

        # top of the area-ratio check so such boxes are dropped like any
        # other invalid instance instead of reaching the loss.
        MIN_BOX_PX = 2.0
        clipped_w = np.maximum(ix2 - ix1, 0)
        clipped_h = np.maximum(iy2 - iy1, 0)
        valid = (inter_area / orig_area >= self.min_visibility) & (clipped_w >= MIN_BOX_PX) & (clipped_h >= MIN_BOX_PX)

        labels["cls"] = labels["cls"][valid]

        kpts = instances.keypoints  # (N, K, 3) x,y,visibility -- normalized (same convention as bboxes)
        # heuristic: Instances stores normalized 0-1 coords pre-Format -- check ONLY the x,y
        # channels (index :2), NOT visibility (index 2, which is 0/1/2 and would pollute a
        # max()-over-everything check into always looking "unnormalized").
        kpts_normalized = kpts is not None and len(kpts) and kpts[..., :2].max() <= 1.5

        if not valid.any():
            instances._bboxes = Bboxes(np.zeros((0, 4), dtype=np.float32), format="xywh")
            instances.normalized = True
            if kpts is not None:
                instances.keypoints = np.zeros((0,) + kpts.shape[1:], dtype=np.float32)
            return labels

        bx1, by1, bx2, by2 = bx1[valid], by1[valid], bx2[valid], by2[valid]
        bx1, by1 = np.clip(bx1, 0, out_w), np.clip(by1, 0, out_h)
        bx2, by2 = np.clip(bx2, 0, out_w), np.clip(by2, 0, out_h)

        new_cx, new_cy = ((bx1 + bx2) / 2) / out_w, ((by1 + by2) / 2) / out_h
        new_bw, new_bh = (bx2 - bx1) / out_w, (by2 - by1) / out_h
        instances._bboxes = Bboxes(np.stack([new_cx, new_cy, new_bw, new_bh], axis=1).astype(np.float32), format="xywh")
        instances.normalized = True

        if kpts is not None:
            k = kpts[valid].astype(np.float32).copy()  # (n_valid, K, 3)
            kx, ky = k[..., 0].copy(), k[..., 1].copy()
            if kpts_normalized:
                kx, ky = kx * W, ky * H
            kx = (kx - x1) * sx
            ky = (ky - y1) * sy
            out_of_bounds = (kx < 0) | (kx > out_w) | (ky < 0) | (ky > out_h)
            kx, ky = np.clip(kx, 0, out_w), np.clip(ky, 0, out_h)
            if kpts_normalized:
                kx, ky = kx / out_w, ky / out_h
            k[..., 0], k[..., 1] = kx, ky
            k[..., 2] = np.where(out_of_bounds, 0.0, k[..., 2])
            instances.keypoints = k

        return labels


class PoseDatasetWithCrop(YOLODataset):
    """YOLODataset (task='pose') with RandomResizedCropPose -- same
    augmentation PROFILE as HBBDatasetWithCrop (crop only, no extra
    rotation), so it is directly comparable to the HBB baseline."""

    def __init__(self, *args, crop_scale=(0.5, 1.0), crop_ratio=(3 / 4, 4 / 3),
                 crop_min_visibility: float = 0.3, crop_p: float = 1.0, **kwargs):
        self.crop_scale = crop_scale
        self.crop_ratio = crop_ratio
        self.crop_min_visibility = crop_min_visibility
        self.crop_p = crop_p
        self._use_crop = True
        super().__init__(*args, **kwargs)

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.augment and self._use_crop:
            crop = RandomResizedCropPose(
                size=self.imgsz, scale=self.crop_scale, ratio=self.crop_ratio,
                min_visibility=self.crop_min_visibility, p=self.crop_p,
            )
            transforms.transforms.insert(0, crop)
        return transforms

    def close_mosaic(self, hyp):
        self._use_crop = False
        super().close_mosaic(hyp)


try:
    from ultralytics.models.yolo.pose.train import PoseTrainer

    class PoseTrainerWithCrop(PoseTrainer):
        """PoseTrainer injecting RandomResizedCropPose into the pipeline."""

        def build_dataset(self, img_path, mode="train", batch=None):
            return _build_crop_dataset(self, PoseDatasetWithCrop, img_path, mode, batch)

except ImportError:
    PoseTrainerWithCrop = None
