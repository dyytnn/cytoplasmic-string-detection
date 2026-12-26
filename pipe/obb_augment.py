"""
obb_augment.py
==============
Custom RandomResizedCrop augmentation cho YOLOv11 OBB training.

Tại sao cần file này?
---------------------
YOLO's built-in Albumentations class chỉ hỗ trợ axis-aligned bbox (BboxParams YOLO format).
Với OBB, YOLO lưu 4 góc xoay dưới dạng `instances.segments` shape (N, 100, 2) —
100 điểm nội suy dọc theo chu vi polygon. Albumentations không biết gì về cấu trúc này.

Chiến lược:
-----------
1. Lấy crop params (y1, x1, crop_h, crop_w) theo logic RandomResizedCrop
2. Crop + resize ảnh bằng OpenCV
3. Transform tất cả 100 điểm segment qua cùng crop transform
4. Lọc các box có ít hơn `min_visibility` điểm nằm trong bounds mới
5. Clip + normalize lại → cập nhật instances

Cách dùng:
----------

Option 1 — Thay Mosaic bằng crop (no-mosaic training):
    from obb_augment import OBBTrainerWithCrop
    model.train(data="data.yaml", epochs=200, mosaic=0.0, trainer=OBBTrainerWithCrop)

Option 2 — Crop sau Mosaic (thêm vào pipeline có sẵn):
    from obb_augment import OBBTrainerWithCropAfterMosaic
    model.train(data="data.yaml", epochs=200, trainer=OBBTrainerWithCropAfterMosaic)

Option 3 — Tuỳ chỉnh crop params (subclass):
    from obb_augment import OBBDatasetWithCrop, _build_crop_dataset
    from ultralytics.models.yolo.obb.train import OBBTrainer

    class MyDataset(OBBDatasetWithCrop):
        def __init__(self, *args, **kwargs):
            kwargs.setdefault("crop_scale", (0.3, 1.0))
            kwargs.setdefault("crop_min_visibility", 0.2)
            super().__init__(*args, **kwargs)

    class MyTrainer(OBBTrainer):
        def build_dataset(self, img_path, mode="train", batch=None):
            return _build_crop_dataset(self, MyDataset, img_path, mode, batch)

    model.train(data="data.yaml", epochs=200, mosaic=0.0, trainer=MyTrainer)
"""

import math
import random
from typing import Union

import cv2
import numpy as np

from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.obb.train import OBBTrainer
from ultralytics.utils import colorstr
from ultralytics.utils.instance import Bboxes
try:
    from ultralytics.utils.torch_utils import unwrap_model
except ImportError:
    unwrap_model = lambda x: x  # fallback: pip-installed ultralytics không có hàm này


# ---------------------------------------------------------------------------
# Core transforms
# ---------------------------------------------------------------------------

class RandomRotateOBB:
    """
    Full 360° rotation augmentation tương thích với YOLOv11 OBB pipeline.

    Xoay ảnh + tất cả 100 điểm segment theo góc ngẫu nhiên. Hỗ trợ
    cả normalized=True (raw image) và normalized=False (sau Mosaic/Perspective).

    Args:
        max_angle:      Góc xoay tối đa (độ). Random trong [-max_angle, +max_angle].
                        Default 180 (full 360° range).
        p:              Xác suất áp dụng. Default 0.5.
        border_mode:    OpenCV border fill mode. Default BORDER_REFLECT_101.
        min_visibility: Tỷ lệ tối thiểu điểm segment nằm trong bounds sau xoay.
                        Default 0.5.
    """

    def __init__(
        self,
        max_angle: float = 180.0,
        p: float = 0.5,
        border_mode: int = cv2.BORDER_REFLECT_101,
        min_visibility: float = 0.5,
    ):
        self.max_angle = max_angle
        self.p = p
        self.border_mode = border_mode
        self.min_visibility = min_visibility

    def __call__(self, labels: dict) -> dict:
        if random.random() > self.p:
            return labels

        img = labels["img"]
        H, W = img.shape[:2]
        angle = random.uniform(-self.max_angle, self.max_angle)

        # Rotation matrix around image center
        cx, cy = W / 2.0, H / 2.0
        M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)

        # Rotate image
        labels["img"] = cv2.warpAffine(
            img, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=self.border_mode
        )

        instances = labels.get("instances")
        if instances is None or len(instances) == 0:
            return labels

        segs = instances.segments  # (N, K, 2)
        if len(segs) == 0:
            return labels

        N, K = segs.shape[:2]
        segs = segs.astype(np.float32).copy()

        # Denormalize nếu cần
        normalized = getattr(instances, "normalized", True)
        if normalized:
            segs[..., 0] *= W
            segs[..., 1] *= H

        # Áp dụng rotation matrix M (2×3) lên từng điểm
        # M = [[cos, sin, tx], [-sin, cos, ty]]
        pts = segs.reshape(-1, 2)  # (N*K, 2)
        ones = np.ones((len(pts), 1), dtype=np.float32)
        pts_h = np.concatenate([pts, ones], axis=1)  # (N*K, 3)
        pts_rot = (M @ pts_h.T).T  # (N*K, 2)
        segs = pts_rot.reshape(N, K, 2)

        # Tính visibility: điểm nằm trong [0, W] × [0, H]
        inside = (
            (segs[..., 0] >= 0) & (segs[..., 0] <= W) &
            (segs[..., 1] >= 0) & (segs[..., 1] <= H)
        )
        visibility = inside.mean(axis=1)  # (N,)
        valid = visibility >= self.min_visibility

        labels["cls"] = labels["cls"][valid]

        if not valid.any():
            instances.segments = np.zeros((0, K, 2), dtype=np.float32)
            instances._bboxes = Bboxes(np.zeros((0, 4), dtype=np.float32), format="xyxy")
            instances.normalized = normalized
            return labels

        segs = segs[valid]
        segs[..., 0] = np.clip(segs[..., 0], 0.0, W)
        segs[..., 1] = np.clip(segs[..., 1], 0.0, H)

        if normalized:
            segs[..., 0] /= W
            segs[..., 1] /= H

        xs, ys = segs[..., 0], segs[..., 1]
        new_bboxes = np.stack([xs.min(1), ys.min(1), xs.max(1), ys.max(1)], axis=1)

        instances.segments = segs.astype(np.float32)
        instances._bboxes = Bboxes(new_bboxes.astype(np.float32), format="xyxy")
        instances.normalized = normalized

        return labels

class RandomResizedCropOBB:
    """
    RandomResizedCrop augmentation tương thích với YOLOv11 OBB pipeline.

    Hoạt động trên `instances.segments` (N, K, 2) — YOLO lưu OBB dưới dạng
    K=100 điểm nội suy dọc chu vi mỗi polygon. Hỗ trợ cả normalized=True
    (ảnh raw) và normalized=False (sau Mosaic/Perspective, pixel coords).

    Args:
        size:           Kích thước output (int hoặc (h, w)).
        scale:          Khoảng diện tích crop / diện tích ảnh gốc. Default (0.5, 1.0).
        ratio:          Khoảng aspect ratio. Default (3/4, 4/3).
        min_visibility: Tỷ lệ tối thiểu các điểm segment phải nằm trong crop
                        để giữ lại box. Default 0.3.
        p:              Xác suất áp dụng. Default 1.0.
        interpolation:  OpenCV interpolation mode. Default INTER_LINEAR.
    """

    def __init__(
        self,
        size: Union[int, tuple],
        scale: tuple = (0.5, 1.0),
        ratio: tuple = (3 / 4, 4 / 3),
        min_visibility: float = 0.3,
        p: float = 1.0,
        interpolation: int = cv2.INTER_LINEAR,
    ):
        self.size = (size, size) if isinstance(size, int) else tuple(size)  # (h, w)
        self.scale = scale
        self.ratio = ratio
        self.min_visibility = min_visibility
        self.p = p
        self.interpolation = interpolation

    def _sample_crop(self, img_h: int, img_w: int):
        """
        Sample crop region theo logic của torchvision/albumentations RandomResizedCrop.
        Trả về (y1, x1, crop_h, crop_w).
        """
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

        # Fallback: center crop giữ aspect ratio
        in_ratio = img_w / img_h
        if in_ratio < self.ratio[0]:
            crop_w = img_w
            crop_h = int(round(crop_w / self.ratio[0]))
        elif in_ratio > self.ratio[1]:
            crop_h = img_h
            crop_w = int(round(crop_h * self.ratio[1]))
        else:
            crop_h, crop_w = img_h, img_w
        y1 = (img_h - crop_h) // 2
        x1 = (img_w - crop_w) // 2
        return y1, x1, crop_h, crop_w

    def __call__(self, labels: dict) -> dict:
        if random.random() > self.p:
            return labels

        img = labels["img"]
        H, W = img.shape[:2]
        out_h, out_w = self.size

        # 1. Sample crop region
        y1, x1, ch, cw = self._sample_crop(H, W)
        y2, x2 = y1 + ch, x1 + cw

        # 2. Crop + resize image
        labels["img"] = cv2.resize(
            img[y1:y2, x1:x2], (out_w, out_h), interpolation=self.interpolation
        )

        instances = labels.get("instances")
        if instances is None or len(instances) == 0:
            return labels

        segs = instances.segments  # (N, K, 2)
        if len(segs) == 0:
            return labels

        N, K = segs.shape[:2]
        segs = segs.astype(np.float32).copy()

        # 3. Denormalize nếu cần (instances.normalized=True → pixel coords)
        normalized = getattr(instances, "normalized", True)
        if normalized:
            segs[..., 0] *= W   # x
            segs[..., 1] *= H   # y
        # Nếu normalized=False thì segs đã là pixel coords rồi

        # 4. Áp dụng crop transform:  new_coord = (old_coord - crop_origin) * scale
        sx = out_w / cw
        sy = out_h / ch
        segs[..., 0] = (segs[..., 0] - x1) * sx
        segs[..., 1] = (segs[..., 1] - y1) * sy

        # 5. Tính visibility: tỷ lệ điểm segment nằm trong bounds [0, out_w] × [0, out_h]
        inside = (
            (segs[..., 0] >= 0) & (segs[..., 0] <= out_w) &
            (segs[..., 1] >= 0) & (segs[..., 1] <= out_h)
        )  # (N, K) bool
        visibility = inside.mean(axis=1)   # (N,) float, 0.0 → 1.0
        valid = visibility >= self.min_visibility  # (N,) bool

        # 6. Cập nhật cls
        labels["cls"] = labels["cls"][valid]

        # 7. Xử lý không còn box nào
        if not valid.any():
            instances.segments = np.zeros((0, K, 2), dtype=np.float32)
            instances._bboxes = Bboxes(np.zeros((0, 4), dtype=np.float32), format="xyxy")
            instances.normalized = normalized
            return labels

        # 8. Giữ lại box hợp lệ, clip về output bounds
        segs = segs[valid]
        segs[..., 0] = np.clip(segs[..., 0], 0.0, out_w)
        segs[..., 1] = np.clip(segs[..., 1], 0.0, out_h)

        # 9. Normalize lại về [0,1] nếu ban đầu normalized=True
        #    Nếu normalized=False, giữ nguyên pixel coords cho nhất quán với pipeline
        if normalized:
            segs[..., 0] /= out_w
            segs[..., 1] /= out_h

        # 10. Tính lại axis-aligned bbox (xyxy) từ segments mới
        xs, ys = segs[..., 0], segs[..., 1]
        new_bboxes = np.stack([xs.min(1), ys.min(1), xs.max(1), ys.max(1)], axis=1)

        # 11. Cập nhật instances
        instances.segments = segs.astype(np.float32)
        instances._bboxes = Bboxes(new_bboxes.astype(np.float32), format="xyxy")
        instances.normalized = normalized

        return labels


# ---------------------------------------------------------------------------
# HBB (axis-aligned) crop transform
# ---------------------------------------------------------------------------

class RandomResizedCropHBB:
    """
    RandomResizedCrop cho YOLO HBB detect pipeline.
    Hoạt động trên instances._bboxes (N,4) xyxy format.
    """

    def __init__(self, size, scale=(0.5, 1.0), ratio=(3/4, 4/3),
                 min_visibility=0.3, p=1.0, interpolation=cv2.INTER_LINEAR):
        self.size = (size, size) if isinstance(size, int) else tuple(size)
        self.scale = scale
        self.ratio = ratio
        self.min_visibility = min_visibility
        self.p = p
        self.interpolation = interpolation

    def _sample_crop(self, img_h, img_w):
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

        labels["img"] = cv2.resize(img[y1:y2, x1:x2], (out_w, out_h),
                                   interpolation=self.interpolation)

        instances = labels.get("instances")
        if instances is None or len(instances) == 0:
            return labels

        # Lấy bbox ở dạng xywh normalized (format thực tế của YOLO detect)
        bboxes_xywh = instances.bboxes.copy().astype(np.float32)  # (N,4) xywh norm
        if len(bboxes_xywh) == 0:
            return labels

        # Convert xywh norm → xyxy pixel
        cx, cy, bw, bh = bboxes_xywh[:, 0]*W, bboxes_xywh[:, 1]*H, \
                          bboxes_xywh[:, 2]*W, bboxes_xywh[:, 3]*H
        bx1 = cx - bw / 2
        by1 = cy - bh / 2
        bx2 = cx + bw / 2
        by2 = cy + bh / 2

        # Apply crop + scale transform
        sx, sy = out_w / cw, out_h / ch
        bx1 = (bx1 - x1) * sx
        by1 = (by1 - y1) * sy
        bx2 = (bx2 - x1) * sx
        by2 = (by2 - y1) * sy

        # Visibility: intersection / original area
        ix1 = np.clip(bx1, 0, out_w)
        iy1 = np.clip(by1, 0, out_h)
        ix2 = np.clip(bx2, 0, out_w)
        iy2 = np.clip(by2, 0, out_h)
        inter_area = np.maximum(ix2 - ix1, 0) * np.maximum(iy2 - iy1, 0)
        orig_area  = np.maximum(bx2 - bx1, 1) * np.maximum(by2 - by1, 1)
        valid = (inter_area / orig_area) >= self.min_visibility

        labels["cls"] = labels["cls"][valid]

        if not valid.any():
            instances._bboxes = Bboxes(np.zeros((0, 4), dtype=np.float32), format="xywh")
            instances.normalized = True
            return labels

        # Clip và convert về xywh normalized
        bx1, by1, bx2, by2 = bx1[valid], by1[valid], bx2[valid], by2[valid]
        bx1 = np.clip(bx1, 0, out_w)
        by1 = np.clip(by1, 0, out_h)
        bx2 = np.clip(bx2, 0, out_w)
        by2 = np.clip(by2, 0, out_h)

        new_cx = ((bx1 + bx2) / 2) / out_w
        new_cy = ((by1 + by2) / 2) / out_h
        new_bw = (bx2 - bx1) / out_w
        new_bh = (by2 - by1) / out_h
        new_bboxes = np.stack([new_cx, new_cy, new_bw, new_bh], axis=1)

        instances._bboxes = Bboxes(new_bboxes.astype(np.float32), format="xywh")
        instances.normalized = True
        return labels


# ---------------------------------------------------------------------------
# Dataset subclasses
# ---------------------------------------------------------------------------

class OBBDatasetWithCrop(YOLODataset):
    """
    YOLODataset cho OBB với RandomResizedCrop thay thế Mosaic.

    Pipeline khi augment=True:
        RandomResizedCropOBB → RandomPerspective → Albumentations → HSV → Flip → Format

    Pipeline khi augment=False (val/test):
        LetterBox → Format  (không thay đổi)

    Args:
        crop_scale:          Scale range cho RandomResizedCrop. Default (0.5, 1.0).
        crop_ratio:          Aspect ratio range. Default (3/4, 4/3).
        crop_min_visibility: Min visibility để giữ box. Default 0.3.
        crop_p:              Xác suất áp dụng crop. Default 1.0.
        *args, **kwargs:     Truyền vào YOLODataset bình thường.

    Ví dụ:
        from ultralytics import YOLO
        from obb_augment import OBBDatasetWithCrop

        model = YOLO("yolo11n-obb.pt")
        model.train(
            data="data.yaml",
            task="obb",
            epochs=100,
            imgsz=640,
            mosaic=0.0,
            trainer=OBBTrainerWithCrop,  # inject qua trainer=, không phải dataset_cls=
        )
    """

    def __init__(
        self,
        *args,
        crop_scale: tuple = (0.5, 1.0),
        crop_ratio: tuple = (3 / 4, 4 / 3),
        crop_min_visibility: float = 0.3,
        crop_p: float = 1.0,
        **kwargs,
    ):
        self.crop_scale = crop_scale
        self.crop_ratio = crop_ratio
        self.crop_min_visibility = crop_min_visibility
        self.crop_p = crop_p
        self._use_crop = True   # flag để close_mosaic có thể tắt crop
        super().__init__(*args, **kwargs)

    def build_transforms(self, hyp=None):
        """Override: chèn RandomResizedCropOBB vào đầu pipeline.

        Với mosaic=0.0: pipeline thực tế là
            crop → LetterBox → RandomPerspective → Albumentations → HSV → Flip → Format
        LetterBox trên ảnh đã đúng size là no-op nên crop là bước resize chính.
        Khi _use_crop=False (sau close_mosaic): không chèn crop →
            pipeline giống val (LetterBox → Perspective → ...) → thu hẹp distribution gap.
        """
        transforms = super().build_transforms(hyp)
        if self.augment and self._use_crop:
            crop = RandomResizedCropOBB(
                size=self.imgsz,
                scale=self.crop_scale,
                ratio=self.crop_ratio,
                min_visibility=self.crop_min_visibility,
                p=self.crop_p,
            )
            transforms.transforms.insert(0, crop)
        return transforms

    def close_mosaic(self, hyp):
        """Tắt crop augmentation (giống YOLO close_mosaic).
        Gọi bởi trainer khi còn `close_mosaic` epochs cuối.
        Lúc này pipeline align với val distribution → gap giảm.
        """
        self._use_crop = False
        super().close_mosaic(hyp)


class OBBDatasetWithCropAfterMosaic(YOLODataset):
    """
    Thêm RandomResizedCropOBB VÀO CUỐI pipeline hiện tại (sau Mosaic).

    Crop được áp dụng sau khi Mosaic + Perspective đã chạy xong.
    Ảnh lúc đó đã là imgsz×imgsz, coordinates trong pixel space (normalized=False).
    Crop tạo thêm scale/position diversity trên top của Mosaic.

    Phù hợp khi: muốn giữ Mosaic nhưng thêm crop augmentation.

    Args:
        crop_scale:          Scale range. Default (0.7, 1.0) — crop nhỏ hơn vì sau Mosaic.
        crop_ratio:          Aspect ratio range. Default (0.9, 1.1) — gần vuông.
        crop_min_visibility: Min visibility. Default 0.4.
        crop_p:              Probability. Default 0.3.
    """

    def __init__(
        self,
        *args,
        crop_scale: tuple = (0.7, 1.0),
        crop_ratio: tuple = (0.9, 1.1),
        crop_min_visibility: float = 0.4,
        crop_p: float = 0.3,
        **kwargs,
    ):
        self.crop_scale = crop_scale
        self.crop_ratio = crop_ratio
        self.crop_min_visibility = crop_min_visibility
        self.crop_p = crop_p
        super().__init__(*args, **kwargs)

    def build_transforms(self, hyp=None):
        """Override: chèn RandomResizedCropOBB trước Format (sau tất cả augmentations)."""
        transforms = super().build_transforms(hyp)

        crop = RandomResizedCropOBB(
            size=self.imgsz,
            scale=self.crop_scale,
            ratio=self.crop_ratio,
            min_visibility=self.crop_min_visibility,
            p=self.crop_p,
        )

        # Chèn crop TRƯỚC Format transform (Format luôn là phần tử cuối cùng)
        # transforms.transforms là list của Compose
        transforms.transforms.insert(-1, crop)
        return transforms


# ---------------------------------------------------------------------------
# Custom Trainers — đây là cách ĐÚNG để inject custom dataset vào YOLO
# ---------------------------------------------------------------------------

def _build_crop_dataset(trainer_self, dataset_cls, img_path, mode="train", batch=None):
    """Helper dùng chung cho cả hai trainer."""
    gs = max(int(unwrap_model(trainer_self.model).stride.max()), 32)
    return dataset_cls(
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
    )


class OBBTrainerWithCrop(OBBTrainer):
    """
    OBBTrainer dùng pipeline Crop thay Mosaic.

    Cách dùng:
        from ultralytics import YOLO
        from obb_augment import OBBTrainerWithCrop

        model = YOLO("yolo11n-obb.pt")
        model.train(
            data="data.yaml",
            epochs=200,
            imgsz=640,
            mosaic=0.0,
            trainer=OBBTrainerWithCrop,
            # Crop config qua hyp (optional):
            # crop_scale=(0.5, 1.0), crop_ratio=(0.75, 1.33),
            # crop_min_visibility=0.3, crop_p=1.0
        )
    """

    def build_dataset(self, img_path, mode="train", batch=None):
        return _build_crop_dataset(self, OBBDatasetWithCrop, img_path, mode, batch)


class OBBTrainerWithCropAfterMosaic(OBBTrainer):
    """
    OBBTrainer giữ Mosaic, thêm Crop sau Mosaic.

    Cách dùng:
        from obb_augment import OBBTrainerWithCropAfterMosaic

        model.train(
            data="data.yaml",
            epochs=200,
            imgsz=640,
            trainer=OBBTrainerWithCropAfterMosaic,
        )
    """

    def build_dataset(self, img_path, mode="train", batch=None):
        return _build_crop_dataset(self, OBBDatasetWithCropAfterMosaic, img_path, mode, batch)


class OBBDatasetWithCropAndRotate(YOLODataset):
    """
    YOLODataset cho OBB với RandomResizedCrop + RandomRotate (360°).

    Pipeline khi augment=True:
        RandomResizedCropOBB → RandomRotateOBB → RandomPerspective →
        Albumentations → HSV → Flip → Format

    Flip (lr + ud=0.5) + RandomRotate(360°) cung cấp invariance hoàn toàn
    về hướng → phù hợp với cytoplasmic strings (không có orientation preference).

    Args:
        crop_scale:          Scale range. Default (0.5, 1.0).
        crop_ratio:          Aspect ratio range. Default (3/4, 4/3).
        crop_min_visibility: Min visibility cho crop. Default 0.3.
        crop_p:              Prob cho crop. Default 1.0.
        rotate_max_angle:    Max rotation degrees. Default 180.
        rotate_p:            Prob cho rotate. Default 0.5.
        rotate_min_visibility: Min visibility sau rotate. Default 0.5.
    """

    def __init__(
        self,
        *args,
        crop_scale: tuple = (0.5, 1.0),
        crop_ratio: tuple = (3 / 4, 4 / 3),
        crop_min_visibility: float = 0.3,
        crop_p: float = 1.0,
        rotate_max_angle: float = 180.0,
        rotate_p: float = 0.5,
        rotate_min_visibility: float = 0.5,
        **kwargs,
    ):
        self.crop_scale = crop_scale
        self.crop_ratio = crop_ratio
        self.crop_min_visibility = crop_min_visibility
        self.crop_p = crop_p
        self.rotate_max_angle = rotate_max_angle
        self.rotate_p = rotate_p
        self.rotate_min_visibility = rotate_min_visibility
        self._use_crop = True
        super().__init__(*args, **kwargs)

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.augment and self._use_crop:
            rotate = RandomRotateOBB(
                max_angle=self.rotate_max_angle,
                p=self.rotate_p,
                min_visibility=self.rotate_min_visibility,
            )
            crop = RandomResizedCropOBB(
                size=self.imgsz,
                scale=self.crop_scale,
                ratio=self.crop_ratio,
                min_visibility=self.crop_min_visibility,
                p=self.crop_p,
            )
            # Crop trước để resize, sau đó rotate trên ảnh đã đúng size
            transforms.transforms.insert(0, rotate)
            transforms.transforms.insert(0, crop)
        return transforms

    def close_mosaic(self, hyp):
        self._use_crop = False
        super().close_mosaic(hyp)


class OBBTrainerWithCropAndRotate(OBBTrainer):
    """
    OBBTrainer dùng pipeline Crop + Rotate (dành cho CBAM model hoặc v5+).

    Cách dùng:
        from obb_augment import OBBTrainerWithCropAndRotate

        model.train(
            data="data.yaml",
            epochs=250,
            mosaic=0.0,
            flipud=0.5,        # enable vertical flip
            close_mosaic=50,
            trainer=OBBTrainerWithCropAndRotate,
        )
    """

    def build_dataset(self, img_path, mode="train", batch=None):
        return _build_crop_dataset(self, OBBDatasetWithCropAndRotate, img_path, mode, batch)


# ---------------------------------------------------------------------------
# HBB (detect) dataset + trainer với RandomResizedCropHBB
# ---------------------------------------------------------------------------

class HBBDatasetWithCrop(YOLODataset):
    """YOLODataset cho HBB detect với RandomResizedCropHBB."""

    def __init__(self, *args, crop_scale=(0.5, 1.0), crop_ratio=(3/4, 4/3),
                 crop_min_visibility=0.3, crop_p=1.0, **kwargs):
        self.crop_scale = crop_scale
        self.crop_ratio = crop_ratio
        self.crop_min_visibility = crop_min_visibility
        self.crop_p = crop_p
        self._use_crop = True
        super().__init__(*args, **kwargs)

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.augment and self._use_crop:
            crop = RandomResizedCropHBB(
                size=self.imgsz,
                scale=self.crop_scale,
                ratio=self.crop_ratio,
                min_visibility=self.crop_min_visibility,
                p=self.crop_p,
            )
            transforms.transforms.insert(0, crop)
        return transforms

    def close_mosaic(self, hyp):
        self._use_crop = False
        super().close_mosaic(hyp)


try:
    from ultralytics.models.yolo.detect.train import DetectionTrainer

    class HBBTrainerWithCrop(DetectionTrainer):
        """DetectionTrainer inject RandomResizedCropHBB vào pipeline."""

        def build_dataset(self, img_path, mode="train", batch=None):
            return _build_crop_dataset(self, HBBDatasetWithCrop, img_path, mode, batch)

except ImportError:
    HBBTrainerWithCrop = None
