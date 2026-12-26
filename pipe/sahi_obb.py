"""
sahi_obb.py
===========
Tiled (SAHI-style) inference cho YOLOv11 OBB.

Tại sao cần:
- Strings chiếm <1% diện tích ảnh → tiny objects
- SAHI chia ảnh thành tiles → mỗi tile zoom in vào vùng nhỏ
- Model thấy objects to hơn → detect tốt hơn
- Sau đó merge + NMS để loại duplicate

Pipeline:
    ảnh gốc (800×800)
        ↓ slice thành tiles (vd 400×400, stride 200)
        ↓ run OBB inference trên mỗi tile
        ↓ transform OBB coords về full image
        ↓ rotated NMS
        ↓ kết quả cuối

Cách dùng:
    from sahi_obb import tiled_obb_predict, evaluate_sahi

    # Single image
    result = tiled_obb_predict(model, image_path, tile_size=400, overlap=0.3)

    # Evaluate toàn bộ test set
    metrics = evaluate_sahi(model_path, test_txt, tile_size=400, overlap=0.3)
"""

import math
from pathlib import Path

import cv2
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Tile generation
# ---------------------------------------------------------------------------

def generate_tiles(img_h: int, img_w: int, tile_size: int, overlap: float):
    """
    Sinh danh sách tile coordinates (x1, y1, x2, y2) với sliding window.

    Args:
        img_h, img_w: kích thước ảnh gốc
        tile_size:    kích thước mỗi tile (vuông)
        overlap:      tỷ lệ overlap giữa các tile [0, 1)
    """
    stride = int(tile_size * (1 - overlap))
    tiles = []

    for y1 in range(0, img_h, stride):
        for x1 in range(0, img_w, stride):
            x2 = min(x1 + tile_size, img_w)
            y2 = min(y1 + tile_size, img_h)
            # Nếu tile nhỏ hơn tile_size, shift ngược lại để đủ kích thước
            x1 = max(0, x2 - tile_size)
            y1 = max(0, y2 - tile_size)
            tile = (x1, y1, x2, y2)
            if tile not in tiles:
                tiles.append(tile)

    # Luôn thêm full image như 1 tile để catch objects bị split
    tiles.append((0, 0, img_w, img_h))
    return tiles


# ---------------------------------------------------------------------------
# Core: tiled inference on single image
# ---------------------------------------------------------------------------

def tiled_obb_predict(
    model,
    image,              # np.ndarray BGR hoặc str path
    tile_size: int = 400,
    overlap: float = 0.3,
    conf: float = 0.25,
    iou_nms: float = 0.35,
    imgsz: int = 800,
):
    """
    Chạy tiled OBB inference trên 1 ảnh.

    Returns:
        dict với keys:
            'xyxyxyxy': np.ndarray (N, 4, 2) — corners in pixel coords
            'conf':     np.ndarray (N,)
            'cls':      np.ndarray (N,)
    """
    if isinstance(image, (str, Path)):
        img = cv2.imread(str(image))
    else:
        img = image.copy()

    img_h, img_w = img.shape[:2]
    tiles = generate_tiles(img_h, img_w, tile_size, overlap)

    all_corners = []   # list of (4, 2) arrays in full image pixel coords
    all_conf = []
    all_cls = []

    for (x1, y1, x2, y2) in tiles:
        tile_img = img[y1:y2, x1:x2]

        results = model(tile_img, imgsz=imgsz, conf=conf, verbose=False)

        for r in results:
            if r.obb is None or len(r.obb) == 0:
                continue

            # xyxyxyxy: (N, 8) — 4 corners in tile pixel coords
            corners_tile = r.obb.xyxyxyxy.cpu().numpy()  # (N, 4, 2)
            confs = r.obb.conf.cpu().numpy()             # (N,)
            clss = r.obb.cls.cpu().numpy()               # (N,)

            # Transform về full image coords
            corners_full = corners_tile.copy()
            corners_full[..., 0] += x1   # x offset
            corners_full[..., 1] += y1   # y offset

            all_corners.append(corners_full)
            all_conf.append(confs)
            all_cls.append(clss)

    if not all_corners:
        return {'xyxyxyxy': np.zeros((0, 4, 2)), 'conf': np.zeros(0), 'cls': np.zeros(0)}

    all_corners = np.concatenate(all_corners, axis=0)   # (N_total, 4, 2)
    all_conf = np.concatenate(all_conf, axis=0)         # (N_total,)
    all_cls = np.concatenate(all_cls, axis=0)           # (N_total,)

    # NMS trên axis-aligned bbox của mỗi OBB
    keep = _obb_nms(all_corners, all_conf, all_cls, iou_threshold=iou_nms)

    return {
        'xyxyxyxy': all_corners[keep],
        'conf': all_conf[keep],
        'cls': all_cls[keep],
    }


def _obb_nms(corners, confs, clss, iou_threshold=0.35):
    """NMS dùng axis-aligned bbox của OBB (đủ tốt cho thin elongated objects)."""
    if len(corners) == 0:
        return []

    # Compute axis-aligned bbox từ 4 corners
    xs = corners[..., 0]  # (N, 4)
    ys = corners[..., 1]  # (N, 4)
    x1 = xs.min(1); y1 = ys.min(1)
    x2 = xs.max(1); y2 = ys.max(1)

    boxes = torch.tensor(np.stack([x1, y1, x2, y2], axis=1), dtype=torch.float32)
    scores = torch.tensor(confs, dtype=torch.float32)

    # Per-class NMS
    keep_idx = []
    for cls_id in np.unique(clss):
        mask = clss == cls_id
        idx = np.where(mask)[0]
        kept = torch.ops.torchvision.nms(boxes[idx], scores[idx], iou_threshold)
        keep_idx.extend(idx[kept.numpy()])

    return sorted(keep_idx)


# ---------------------------------------------------------------------------
# Evaluation trên toàn test set
# ---------------------------------------------------------------------------

def evaluate_sahi(
    model_path: str,
    test_txt: str,
    label_dir: str,
    tile_size: int = 400,
    overlap: float = 0.3,
    conf: float = 0.25,
    iou_nms: float = 0.35,
    iou_match: float = 0.5,   # IoU threshold để match pred vs gt
    imgsz: int = 800,
    device: str = "cuda:0",
    img_root: str = ".",
):
    """
    Evaluate mAP50 của tiled inference trên test set.

    Args:
        model_path: path tới best.pt
        test_txt:   path tới test.txt
        label_dir:  thư mục chứa label .txt files (OBB format: cls x1y1x2y2x3y3x4y4)
        img_root:   root để resolve relative paths trong test.txt
    """
    from ultralytics import YOLO

    model = YOLO(model_path)
    model.to(device)

    img_paths = Path(test_txt).read_text().strip().splitlines()

    all_tp, all_fp, all_fn = 0, 0, 0
    per_image_results = []

    for rel_path in img_paths:
        img_path = Path(img_root) / rel_path

        # Load ground truth
        label_path = Path(label_dir) / (img_path.stem + ".txt")
        gt_corners = _load_gt(label_path, img_path)

        # Tiled predict
        pred = tiled_obb_predict(model, str(img_path), tile_size, overlap, conf, iou_nms, imgsz)
        pred_corners = pred['xyxyxyxy']  # (N, 4, 2) pixel coords
        pred_confs = pred['conf']

        # Match predictions to GT
        tp, fp, fn = _match(pred_corners, gt_corners, iou_match)
        all_tp += tp; all_fp += fp; all_fn += fn

        per_image_results.append({
            'image': img_path.name,
            'gt': len(gt_corners),
            'pred': len(pred_corners),
            'tp': tp, 'fp': fp, 'fn': fn,
        })

    precision = all_tp / (all_tp + all_fp + 1e-6)
    recall = all_tp / (all_tp + all_fn + 1e-6)
    f1 = 2 * precision * recall / (precision + recall + 1e-6)

    print(f"\n=== SAHI OBB Evaluation (tile={tile_size}, overlap={overlap}) ===")
    print(f"Total GT boxes:   {all_tp + all_fn}")
    print(f"Total Pred boxes: {all_tp + all_fp}")
    print(f"TP={all_tp}  FP={all_fp}  FN={all_fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1:        {f1:.4f}")
    print(f"(Note: mAP50 requires per-class AP curve; đây là P/R/F1 ở conf={conf})")

    return {'precision': precision, 'recall': recall, 'f1': f1,
            'tp': all_tp, 'fp': all_fp, 'fn': all_fn,
            'per_image': per_image_results}


def _load_gt(label_path: Path, img_path: Path):
    """Load GT OBB corners từ label file, trả về (N, 4, 2) pixel coords."""
    if not label_path.exists():
        return np.zeros((0, 4, 2))

    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]

    corners = []
    for line in label_path.read_text().strip().splitlines():
        vals = list(map(float, line.split()))
        pts = np.array(vals[1:]).reshape(4, 2)  # normalized
        pts[:, 0] *= w
        pts[:, 1] *= h
        corners.append(pts)

    return np.array(corners) if corners else np.zeros((0, 4, 2))


def _poly_iou(p1: np.ndarray, p2: np.ndarray) -> float:
    """IoU của 2 convex polygon dùng Sutherland-Hodgman (via cv2)."""
    r1 = cv2.rotatedRectangleIntersection(
        cv2.minAreaRect(p1.astype(np.float32)),
        cv2.minAreaRect(p2.astype(np.float32)),
    )
    if r1[0] == 0:
        return 0.0
    inter = cv2.contourArea(r1[1])
    a1 = cv2.contourArea(p1.astype(np.float32))
    a2 = cv2.contourArea(p2.astype(np.float32))
    union = a1 + a2 - inter
    return inter / (union + 1e-6)


def _match(preds: np.ndarray, gts: np.ndarray, iou_thr: float):
    """Greedy matching pred→gt, trả về (tp, fp, fn)."""
    if len(preds) == 0:
        return 0, 0, len(gts)
    if len(gts) == 0:
        return 0, len(preds), 0

    matched_gt = set()
    tp = 0
    for pred in preds:
        best_iou, best_j = 0, -1
        for j, gt in enumerate(gts):
            if j in matched_gt:
                continue
            iou = _poly_iou(pred, gt)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thr:
            tp += 1
            matched_gt.add(best_j)

    fp = len(preds) - tp
    fn = len(gts) - len(matched_gt)
    return tp, fp, fn
