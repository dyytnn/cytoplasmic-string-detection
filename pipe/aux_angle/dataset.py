"""Transform oriented annotations into horizontal boxes with aligned angle targets."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

from ultralytics.data.dataset import YOLODataset
from ultralytics.utils.ops import xyxyxyxy2xywhr

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "pipe").is_dir()) / "pipe"))
from obb_augment import RandomResizedCropOBB  # noqa: E402 -- reuse, already tested/used in production by OBB baseline
from ultralytics.utils import colorstr
from ultralytics.utils.torch_utils import unwrap_model

OBB_SOURCE_ROOT = Path(os.getenv("CS_DATA_ROOT", Path(__file__).resolve().parents[2] / "data")).resolve() / "obb"


def _load_obb_segments_for_stem(stem: str, split: str) -> list:
    """Read the OBB-source label file for one image, return a list of
    (4,2) normalized-coord arrays, one per instance, in FILE LINE ORDER --
    this must match the HBB label file's line order 1:1 (both are derived
    from the same OBB source by pipe/obb2hbb.py, verified 2026-09-05 across
    all 693 test stems: box counts match exactly, 0 mismatches)."""
    label_path = OBB_SOURCE_ROOT / "labels" / split / f"{stem}.txt"
    segs = []
    if not label_path.exists():
        return segs
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 9:
            continue
        coords = np.array(list(map(float, parts[1:])), dtype=np.float32).reshape(4, 2)
        segs.append(coords)
    return segs


class AttachThetaFromSegments:
    """Transform step (insert right before `Format`): derive per-instance
    theta (radians, Ultralytics OBB convention: minAreaRect -> [-pi/4, 3pi/4))
    from `instances.segments` AFTER all upstream geometric augmentation has
    already run, and stash it as `labels["theta"]`. Does not modify
    bboxes/segments/cls -- purely additive."""

    def __call__(self, labels: dict) -> dict:
        instances = labels.get("instances")
        segs = instances.segments if instances is not None else None
        if segs is None or len(segs) == 0:
            labels["theta"] = np.zeros((0,), dtype=np.float32)
            return labels
        flat = segs.reshape(len(segs), -1).astype(np.float32)  # (N, K*2), K any >= 4
        rboxes = xyxyxyxy2xywhr(flat)  # (N, 5): cx,cy,w,h,theta(rad)
        theta = np.asarray(rboxes)[:, 4].astype(np.float32)
        labels["theta"] = theta
        return labels


class HBBAuxDataset(YOLODataset):
    """YOLODataset (task='detect') that attaches OBB-source segments to
    each instance (for theta tracking) and uses RandomResizedCropOBB
    (crop only, no rotate -- reused unmodified from obb_augment.py) instead
    of RandomResizedCropHBB, since it is the crop transform that already
    knows how to carry segments correctly."""

    def __init__(self, *args, split: str = "train", crop_scale=(0.5, 1.0), crop_ratio=(3 / 4, 4 / 3),
                 crop_min_visibility: float = 0.3, crop_p: float = 1.0, **kwargs):
        self._split = split
        self.crop_scale = crop_scale
        self.crop_ratio = crop_ratio
        self.crop_min_visibility = crop_min_visibility
        self.crop_p = crop_p
        self._use_crop = True
        super().__init__(*args, **kwargs)

    def get_labels(self) -> list:
        labels = super().get_labels()  # standard HBB labels (cls, bboxes, segments=[])
        for lb in labels:
            stem = Path(lb["im_file"]).stem
            segs = _load_obb_segments_for_stem(stem, self._split)
            n_boxes = len(lb["cls"])
            if len(segs) != n_boxes:
                raise ValueError(
                    f"{stem}: HBB label has {n_boxes} boxes but OBB source has {len(segs)} segments -- "
                    "line-order assumption violated, theta targets would be misaligned. Aborting."
                )
            lb["segments"] = segs
        return labels

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.augment and self._use_crop:
            crop = RandomResizedCropOBB(
                size=self.imgsz, scale=self.crop_scale, ratio=self.crop_ratio,
                min_visibility=self.crop_min_visibility, p=self.crop_p,
            )
            transforms.transforms.insert(0, crop)
        # insert right before the final Format() step
        transforms.transforms.insert(-1, AttachThetaFromSegments())
        return transforms

    def close_mosaic(self, hyp):
        self._use_crop = False
        super().close_mosaic(hyp)

    @staticmethod
    def collate_fn(batch: list) -> dict:
        """2026-09-07 BUG FOUND & FIXED: `YOLODataset.collate_fn` only
        `torch.cat`s a fixed whitelist of keys ({"masks","keypoints",
        "bboxes","cls","segments","obb"}) -- our custom per-instance
        "theta" key falls through untouched and comes out as a tuple of
        per-sample numpy arrays instead of one flattened tensor aligned
        with batch["cls"]/batch["bboxes"], which is exactly the contract
        aux_angle/loss.py::AuxAngleLoss._angle_loss requires (see its
        docstring). Symptom: AttributeError 'list' object has no
        attribute 'view' at batch["theta"].view(-1) on the very first
        training batch. Fix: pop "theta" out before the
        parent collate (which doesn't know the key and would otherwise
        leave it as a raw tuple), then torch.cat it ourselves in the
        same per-instance-concatenated convention as cls/bboxes."""
        thetas = [b.pop("theta") for b in batch]
        new_batch = YOLODataset.collate_fn(batch)
        new_batch["theta"] = torch.cat(
            [torch.as_tensor(t, dtype=torch.float32) for t in thetas], dim=0
        )
        return new_batch


def build_hbb_aux_dataset(trainer_self, img_path, mode: str = "train", batch=None):
    """Builder passed to a Trainer's `build_dataset`. Mirrors
    obb_augment.py::_build_crop_dataset exactly, EXCEPT it also passes
    `split=mode` so HBBAuxDataset knows which OBB-source label dir to read
    ("train" or "val" -- "test" is never used here, test-set evaluation
    goes through eval/common_protocol.py, a fully separate path with no
    theta involved)."""
    gs = max(int(unwrap_model(trainer_self.model).stride.max()), 32)
    return HBBAuxDataset(
        img_path=img_path,
        imgsz=trainer_self.args.imgsz,
        batch_size=batch,
        augment=mode == "train",
        hyp=trainer_self.args,
        rect=trainer_self.args.rect or mode == "val",
        cache=trainer_self.args.cache or None,
        single_cls=trainer_self.args.single_cls or False,
        stride=gs,
        pad=0.0 if mode == "train" else 0.5,
        prefix=colorstr(f"{mode}: "),
        task=trainer_self.args.task,
        classes=trainer_self.args.classes,
        data=trainer_self.data,
        fraction=trainer_self.args.fraction if mode == "train" else 1.0,
        split=mode,
    )
