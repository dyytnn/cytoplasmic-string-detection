"""Historical P1 helpers shared by the two protocols."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# 2026-09-07 BUG FOUND & FIXED: a checkpoint trained via an I-C
# (detect_aux/HBBAuxTrainer) arm pickles its custom head module as
# top-level `aux_angle.head` (train_matrix.py inserts REPO/pipe onto
# sys.path so `pipe/aux_angle/` resolves as the top-level package
# `aux_angle`) -- loading such a checkpoint from a script that never put
# `pipe/` on sys.path raises `ModuleNotFoundError: No module named
# 'aux_angle'` at unpickle time. Insert the same path here so eval can
# load any checkpoint (plain HBB/OBB or I-C aux) uniformly.
sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "pipe").is_dir()) / "pipe"))

# ---------------------------------------------------------------------------
# Paths (Phase 0.1 fix: correct stale paths used by base.py / run_test_eval.py)
# ---------------------------------------------------------------------------

REPO = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(__import__("os").environ.get("JMLMC_DATA_ROOT", "data"))
DATA_OBB_DIR = DATA_ROOT / "data_622_2"          # images/, labels/ (OBB, 8-coord)
DATA_HBB_DIR = DATA_ROOT / "data_622_2_hbb"      # images/, labels/ (HBB, cx cy w h)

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


# ---------------------------------------------------------------------------
# Inference (cached)
# ---------------------------------------------------------------------------

