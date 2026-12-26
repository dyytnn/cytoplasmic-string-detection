"""
cbam_yolo.py
============
Train YOLOv11s-OBB-CBAM với weight transfer từ pretrained yolo11s-obb.pt.

Tại sao cần weight transfer?
- CBAM model có 3 layer CBAM mới (layers 5, 8, 11) không có trong yolo11s-obb.pt
- Các layer còn lại (backbone P1-P5, SPPF, C2PSA, head) ĐỒNG NHẤT về tên/shape
- Transfer tất cả weights khớp → model hội tụ nhanh hơn train từ đầu

Pipeline augmentation:
- RandomResizedCropOBB (scale=0.5-1.0)     — zoom in tiny objects
- RandomRotateOBB (max_angle=180, p=0.5)   — rotational invariance
- YOLO default: HSV, flip(lr + ud), perspective
- flipud=0.5 bật lên (mặc định 0.0)        — strings no up/down preference
- close_mosaic=50: tắt crop 50 epoch cuối → align với val distribution

Cách dùng:
    python cbam_yolo.py

Hoặc import vào notebook:
    from cbam_yolo import train_cbam
    train_cbam(epochs=250, device="cuda:0")
"""

import os
import sys
from pathlib import Path

# Đảm bảo import được obb_augment từ cùng thư mục
sys.path.insert(0, str(Path(__file__).parent))

import torch
from ultralytics import YOLO

from obb_augment import OBBTrainerWithCropAndRotate


# ---------------------------------------------------------------------------
# Weight transfer
# ---------------------------------------------------------------------------

def _build_cbam_key_map():
    """
    Map key names từ yolo11m-obb (gốc) → yolo11m-obb-cbam (có CBAM).

    CBAM được chèn tại layer 5, 8, 11 → tất cả layer sau đó bị shift index.
    Mapping: original_layer_idx → cbam_layer_idx

        0-4   → 0-4   (không đổi)
        5     → 6     (CBAM mới tại 5)
        6     → 7
        7     → 9     (CBAM mới tại 8)
        8     → 10
        9     → 12    (CBAM mới tại 11)
        10-22 → 13-25 (+3 shift)
    """
    mapping = {}
    for i in range(5):       # 0-4 → 0-4
        mapping[i] = i
    mapping[5] = 6
    mapping[6] = 7
    mapping[7] = 9
    mapping[8] = 10
    mapping[9] = 12
    for i in range(10, 24):  # 10-23 → 13-26
        mapping[i] = i + 3
    return mapping


def transfer_weights(cbam_model, pretrained_path: str, verbose: bool = True):
    """
    Copy weights từ yolo11m-obb.pt sang CBAM model với layer index remapping.

    CBAM có 3 layer mới tại index 5, 8, 11 → các layer sau bị shift.
    Hàm này remap đúng key names để transfer được tất cả backbone + head weights.
    Chỉ 3 CBAM layers (model.5, model.8, model.11) giữ random init.
    """
    from pathlib import Path
    import re

    pretrained = torch.load(pretrained_path, map_location="cpu", weights_only=False)
    if "model" in pretrained:
        src_state = pretrained["model"].float().state_dict()
    else:
        src_state = pretrained

    dst_state = cbam_model.model.state_dict()
    key_map = _build_cbam_key_map()

    # Build remapped source state: đổi "model.model.{old_idx}.*" → "model.model.{new_idx}.*"
    remapped_src = {}
    for src_key, val in src_state.items():
        m = re.match(r'^model\.(\d+)\.(.+)$', src_key)
        if m:
            old_idx = int(m.group(1))
            suffix  = m.group(2)
            new_idx = key_map.get(old_idx)
            if new_idx is not None:
                remapped_src[f"model.{new_idx}.{suffix}"] = val
        else:
            remapped_src[src_key] = val  # e.g. "model.stride", "model.nc"

    transferred, skipped_cbam, skipped_shape = 0, 0, 0
    new_state = {}
    for key, dst_val in dst_state.items():
        if key in remapped_src and remapped_src[key].shape == dst_val.shape:
            new_state[key] = remapped_src[key]
            transferred += 1
        else:
            new_state[key] = dst_val  # CBAM layers hoặc shape mismatch
            m = re.match(r'^model\.(\d+)\.', key)
            if m and int(m.group(1)) in (5, 8, 11):
                skipped_cbam += 1
            else:
                skipped_shape += 1

    cbam_model.model.load_state_dict(new_state)

    if verbose:
        total = transferred + skipped_cbam + skipped_shape
        print(f"[transfer_weights] Transferred: {transferred}/{total} "
              f"({100*transferred/total:.1f}%)  |  "
              f"CBAM-new: {skipped_cbam}  shape-mismatch: {skipped_shape}")

    return cbam_model


# ---------------------------------------------------------------------------
# Training function
# ---------------------------------------------------------------------------

def train_cbam(
    yaml_path: str = "pipe/yolo11m-obb-cbam.yaml",
    pretrained_path: str = "yolo11m-obb.pt",
    data_yaml: str = "data/obb/data.yaml",
    project: str = "runs/obb",
    name: str = "yolo11m_cbam_v1",
    epochs: int = 250,
    imgsz: int = 800,
    batch: int = 8,
    device: str = "cuda:0",
    workers: int = 4,
    # Augmentation
    close_mosaic: int = 50,
    flipud: float = 0.0,
    fliplr: float = 0.5,
    degrees: float = 10.0,
    scale: float = 0.3,
    shear: float = 2.0,
    # Optimizer
    optimizer: str = "AdamW",
    lr0: float = 0.001,
    lrf: float = 0.01,
    weight_decay: float = 5e-4,
    warmup_epochs: float = 3.0,
    # Early stop
    patience: int = 50,
    seed: int = 0,
):
    """
    Train CBAM model với full augmentation pipeline.

    Args:
        yaml_path:       Path tới yolo11s-obb-cbam.yaml
        pretrained_path: Path tới yolo11s-obb.pt (để transfer weights)
        data_yaml:       Path tới data.yaml của dataset
        project/name:    Output directory = project/name/
        epochs:          Số epochs. Default 250.
        ...

    Returns:
        results object từ model.train()
    """


    # 1. Khởi tạo model từ CBAM yaml (random weights)
    print(f"[cbam_yolo] Loading CBAM architecture from: {yaml_path}")
    model = YOLO(yaml_path, task="obb")

    # 2. Transfer weights từ pretrained yolo11s-obb.pt
    print(f"[cbam_yolo] Transferring weights from: {pretrained_path}")
    model = transfer_weights(model, pretrained_path, verbose=True)

    # 3. Train với custom augmentation trainer
    print(f"[cbam_yolo] Starting training: {name}  ({epochs} epochs, imgsz={imgsz})")
    results = model.train(
        data=data_yaml,
        task="obb",
        epochs=epochs,
        seed=seed,
        imgsz=imgsz,
        batch=batch,
        device=device,
        workers=workers,
        project=project,
        name=name,
        exist_ok=False,
        # Augmentation
        mosaic=0.0,
        close_mosaic=close_mosaic,
        flipud=flipud,
        fliplr=fliplr,
        degrees=degrees,
        scale=scale,
        shear=shear,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        auto_augment="randaugment",
        erasing=0.4,
        # Optimizer
        optimizer=optimizer,
        lr0=lr0,
        lrf=lrf,
        weight_decay=weight_decay,
        warmup_epochs=warmup_epochs,
        # Misc
        patience=patience,
        save=True,
        plots=True,
        val=True,
        # Inject custom trainer (crop + rotate augmentation)
        trainer=OBBTrainerWithCropAndRotate,
    )

    print(f"\n[cbam_yolo] Done. Best: {project}/{name}/weights/best.pt")
    return results


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_cbam()
