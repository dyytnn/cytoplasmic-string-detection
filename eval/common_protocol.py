"""Historical P1/P2 evaluation. Use revision_protocol for the patient-disjoint split."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "pipe"))
DATA_ROOT = Path(os.environ.get("CS_DATA_ROOT", REPO / "data")).resolve()
DATA_OBB_DIR = DATA_ROOT / "obb"
DATA_HBB_DIR = DATA_ROOT / "hbb"
OUT_DIR = REPO / "eval" / "outputs" / "common_protocol"
PRED_CACHE_DIR = OUT_DIR / "preds"
IMGSZ_DEFAULT = 800

IOUV = np.linspace(0.5, 0.95, 10)  # COCO-style IoU thresholds, same convention as ultralytics


# ---------------------------------------------------------------------------
# Ultralytics AP integration (reuse, don't reimplement)
# ---------------------------------------------------------------------------

def _ap_per_class(tp: np.ndarray, conf: np.ndarray, pred_cls: np.ndarray, target_cls: np.ndarray):
    """Thin wrapper around ultralytics.utils.metrics.ap_per_class.

    tp: (N_pred, 10) bool array, True at iouv[k] if that prediction is a
        correct match at IoU threshold k (after greedy class-aware matching
        — see `greedy_match`).
    """

    from ultralytics.utils.metrics import ap_per_class

    results = ap_per_class(tp, conf, pred_cls, target_cls, plot=False)
    # ap_per_class returns (tp, fp, p, r, f1, ap, unique_classes, p_curve, r_curve, f1_curve, x, prec_values)
    ap = results[5]  # shape (nc, 10)
    p, r = results[2], results[3]
    map50 = float(ap[:, 0].mean()) if ap.size else 0.0
    map5095 = float(ap.mean()) if ap.size else 0.0
    precision = float(p.mean()) if len(p) else 0.0
    recall = float(r.mean()) if len(r) else 0.0
    return {"map50": map50, "map5095": map5095, "precision": precision, "recall": recall}


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def obb8_to_hbb_xyxy(poly: np.ndarray) -> np.ndarray:
    """4x2 polygon (pixel coords) -> axis-aligned [x1,y1,x2,y2].

    Same rule as pipe/obb2hbb.py::obb_line_to_hbb (min-enclosing rect),
    just operating on pixel coords instead of normalized coords.
    """
    xs = poly[:, 0]
    ys = poly[:, 1]
    return np.array([xs.min(), ys.min(), xs.max(), ys.max()], dtype=np.float64)


def hbb_xyxy_to_poly(box: np.ndarray) -> np.ndarray:
    """[x1,y1,x2,y2] -> 4x2 polygon (clockwise), so an HBB can be treated
    as a degenerate (axis-aligned) polygon under P2."""
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float64)


def xyxy_iou_matrix(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    """Axis-aligned IoU matrix, boxes1: (N,4), boxes2: (M,4) xyxy."""
    if len(boxes1) == 0 or len(boxes2) == 0:
        return np.zeros((len(boxes1), len(boxes2)))
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    lt = np.maximum(boxes1[:, None, :2], boxes2[None, :, :2])
    rb = np.minimum(boxes1[:, None, 2:], boxes2[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def polygon_iou_matrix(polys1: List[np.ndarray], polys2: List[np.ndarray]) -> np.ndarray:
    """Compute polygon IoU, preserving rows for degenerate polygons."""
    from shapely.geometry import Polygon

    def polygon(coords):
        shape = Polygon(np.asarray(coords).reshape(-1, 2))
        return shape if shape.is_valid else shape.buffer(0)

    gt, pred = [list(map(polygon, group)) for group in (polys1, polys2)]
    scores = np.zeros((len(gt), len(pred)))
    for i, a in enumerate(gt):
        for j, b in enumerate(pred):
            overlap = a.intersection(b).area
            union = a.area + b.area - overlap
            if union > 0:
                scores[i, j] = overlap / union
    return scores


def greedy_match(iou_mat: np.ndarray, pred_conf: np.ndarray, iouv: np.ndarray = IOUV) -> np.ndarray:
    """Greedy, confidence-ordered, class-agnostic (single class here) match,
    same semantics as ultralytics DetectionValidator.match_predictions:
    for each IoU threshold independently, each GT can be matched at most once,
    predictions considered in descending confidence order.

    iou_mat: (n_gt, n_pred)
    Returns tp: (n_pred, len(iouv)) bool, in the ORIGINAL pred order (not
    confidence-sorted) — caller passes conf separately to ap_per_class which
    re-sorts internally, so we must keep pred order consistent with `conf`.
    """
    n_gt, n_pred = iou_mat.shape
    tp = np.zeros((n_pred, len(iouv)), dtype=bool)
    if n_gt == 0 or n_pred == 0:
        return tp
    order = np.argsort(-pred_conf)  # high confidence first
    for k, thr in enumerate(iouv):
        matched_gt = set()
        for pi in order:
            if n_gt == 0:
                break
            ious = iou_mat[:, pi]
            best_gt = int(np.argmax(ious))
            if ious[best_gt] >= thr and best_gt not in matched_gt:
                tp[pi, k] = True
                matched_gt.add(best_gt)
    return tp


# ---------------------------------------------------------------------------
# Label / prediction loading
# ---------------------------------------------------------------------------

def read_split_list(split: str, space: str = "obb") -> List[str]:
    """Return list of image stems (no ext) for a split, from the *.txt files
    used by data.yaml (these are the POSITIVE frames only -- 1758/613/693)."""
    d = DATA_OBB_DIR if space == "obb" else DATA_HBB_DIR
    txt = d / f"{split}.txt"
    stems = []
    for line in txt.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        stems.append(Path(line).stem)
    return stems


def load_gt_obb_polygon_split(stem: str, split: str, img_size: int = 800) -> List[np.ndarray]:
    label_path = DATA_OBB_DIR / "labels" / split / f"{stem}.txt"
    polys = []
    if not label_path.exists():
        return polys
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 9:
            continue
        coords = np.array(list(map(float, parts[1:])), dtype=np.float64).reshape(4, 2)
        coords *= img_size
        polys.append(coords)
    return polys


def negative_test_stems() -> List[str]:
    """Return test images absent from the historical positive manifest."""
    pos = set(read_split_list("test", "obb"))
    img_dir = DATA_OBB_DIR / "images" / "test"
    all_stems = {p.stem for p in img_dir.glob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png")}
    return sorted(all_stems - pos)


def run_inference(weights: str, task: str, split: str, imgsz: int = IMGSZ_DEFAULT,
                   conf: float = 0.001, device: str = "0") -> Dict[str, List[dict]]:
    """Run model on every image (positive split + negatives if split=='test')
    and return {stem: [{"poly": 4x2 list, "conf": float}, ...]}.

    task: 'detect' (HBB) | 'obb' | 'pose' (future, Phase 2).
    """
    from ultralytics import YOLO

    model = YOLO(weights)
    img_dir = DATA_OBB_DIR / "images" / split
    stems = read_split_list(split, "obb")
    if split == "test":
        stems = stems + negative_test_stems()

    preds: Dict[str, List[dict]] = {}
    for stem in stems:
        img_path = None
        for ext in (".jpg", ".jpeg", ".png"):
            p = img_dir / f"{stem}{ext}"
            if p.exists():
                img_path = p
                break
        if img_path is None:
            preds[stem] = []
            continue
        r = model.predict(source=str(img_path), imgsz=imgsz, conf=conf, verbose=False, save=False)[0]
        entries = []
        if task == "obb" and getattr(r, "obb", None) is not None and len(r.obb):
            corners = r.obb.xyxyxyxy.cpu().numpy()  # (N,4,2)
            confs = r.obb.conf.cpu().numpy()
            for c, cf in zip(corners, confs):
                entries.append({"poly": c.tolist(), "conf": float(cf)})
        elif task == "detect" and getattr(r, "boxes", None) is not None and len(r.boxes):
            xyxy = r.boxes.xyxy.cpu().numpy()
            confs = r.boxes.conf.cpu().numpy()
            for b, cf in zip(xyxy, confs):
                entries.append({"poly": hbb_xyxy_to_poly(b).tolist(), "conf": float(cf)})
        preds[stem] = entries
    return preds


def cache_path(name: str, split: str) -> Path:
    return PRED_CACHE_DIR / f"{name}_{split}.json"


def save_predictions(name: str, split: str, preds: Dict[str, List[dict]]):
    PRED_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_path(name, split), "w") as f:
        json.dump(preds, f)


def load_predictions(name: str, split: str) -> Dict[str, List[dict]]:
    with open(cache_path(name, split)) as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Metric computation from cached predictions
# ---------------------------------------------------------------------------

def compute_p1_p2(preds: Dict[str, List[dict]], split: str, task: str) -> Dict[str, dict]:
    """Compute P1 (HBB-space) and P2 (polygon-space) mAP50/mAP50-95/P/R.

    Also returns Neg FP-rate (mean predictions/image on negative frames,
    at the confidence that maximizes val F1 -- caller should pass a
    val-selected conf via `preds` already filtered, OR we report raw
    counts at all cached confidences here and let the caller threshold).
    """
    pos_stems = read_split_list(split, "obb")
    neg_stems = negative_test_stems() if split == "test" else []

    all_p1_tp, all_p1_conf = [], []
    all_p2_tp, all_p2_conf = [], []
    n_pos_gt = 0

    for stem in pos_stems:
        gt_polys = load_gt_obb_polygon_split(stem, split)
        n_pos_gt += len(gt_polys)
        pred_entries = preds.get(stem, [])
        pred_polys = [np.array(e["poly"], dtype=np.float64) for e in pred_entries]
        pred_conf = np.array([e["conf"] for e in pred_entries], dtype=np.float64)

        # P1: reduce everything to axis-aligned HBB
        gt_hbb = np.array([obb8_to_hbb_xyxy(p) for p in gt_polys]) if gt_polys else np.zeros((0, 4))
        pred_hbb = np.array([obb8_to_hbb_xyxy(p) for p in pred_polys]) if pred_polys else np.zeros((0, 4))
        iou1 = xyxy_iou_matrix(gt_hbb, pred_hbb)
        tp1 = greedy_match(iou1, pred_conf)
        all_p1_tp.append(tp1)
        all_p1_conf.append(pred_conf)

        # P2: polygon space (GT stays rotated OBB polygon; HBB pred becomes
        # an axis-aligned polygon, i.e. gets penalized for background)
        iou2 = polygon_iou_matrix(gt_polys, pred_polys)
        tp2 = greedy_match(iou2, pred_conf)
        all_p2_tp.append(tp2)
        all_p2_conf.append(pred_conf)

    def _agg(tps, confs, n_gt):
        tp = np.concatenate(tps, axis=0) if tps else np.zeros((0, len(IOUV)))
        conf = np.concatenate(confs, axis=0) if confs else np.zeros((0,))
        pred_cls = np.zeros_like(conf)
        target_cls = np.zeros(n_gt)
        if len(conf) == 0 or n_gt == 0:
            return {"map50": 0.0, "map5095": 0.0, "precision": 0.0, "recall": 0.0}
        return _ap_per_class(tp, conf, pred_cls, target_cls)

    p1 = _agg(all_p1_tp, all_p1_conf, n_pos_gt)
    p2 = _agg(all_p2_tp, all_p2_conf, n_pos_gt)

    # Neg FP-rate at a fixed conf grid (report a small table; caller picks
    # the operating point from val when writing the manuscript table)
    neg_fp = {}
    if neg_stems:
        for thr in (0.25, 0.5):
            total = 0
            for stem in neg_stems:
                total += sum(1 for e in preds.get(stem, []) if e["conf"] >= thr)
            neg_fp[f"conf>={thr}"] = round(total / len(neg_stems), 4)

    return {"P1": p1, "P2": p2, "neg_fp_per_image": neg_fp, "n_gt": n_pos_gt, "n_neg_frames": len(neg_stems)}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--task", required=True, choices=["detect", "obb"])
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--name", required=True, help="run identifier, e.g. yolo_hbb__s0")
    ap.add_argument("--imgsz", type=int, default=IMGSZ_DEFAULT)
    ap.add_argument("--conf", type=float, default=0.001)
    ap.add_argument("--from-cache", action="store_true", help="skip inference, reuse cached predictions")
    args = ap.parse_args()

    if args.from_cache and cache_path(args.name, args.split).exists():
        preds = load_predictions(args.name, args.split)
    else:
        preds = run_inference(args.weights, args.task, args.split, args.imgsz, args.conf)
        save_predictions(args.name, args.split, preds)

    metrics = compute_p1_p2(preds, args.split, args.task)
    metrics["meta"] = {"weights": args.weights, "task": args.task, "split": args.split,
                        "imgsz": args.imgsz, "conf": args.conf}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"{args.name}_{args.split}.json"
    with open(out_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()

