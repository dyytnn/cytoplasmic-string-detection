"""Evaluate paired endpoints predicted by the pose model."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from common_protocol import IOUV, DATA_ROOT  # noqa: E402 (reuse the 10-threshold convention for ap_per_class)

DATA_SEG = DATA_ROOT / "pose"
SAP_THRESHOLDS_PX = (5.0, 10.0, 15.0)
IMG_SIZE = 800


def _canonical_order(e1, e2, eps_px=2.0):
    if abs(e1[0] - e2[0]) < eps_px:
        return (e1, e2) if e1[1] <= e2[1] else (e2, e1)
    return (e1, e2) if e1[0] <= e2[0] else (e2, e1)


def load_gt_endpoints(stem: str, split: str):
    """Return list of (e1,e2) pixel-coord endpoint pairs for one image,
    from the pose-format label (already has exactly 2 endpoints/instance,
    no derivation needed)."""
    p = DATA_SEG / "labels" / split / f"{stem}.txt"
    out = []
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) != 11:
            continue
        vals = list(map(float, parts[1:]))
        x1, y1 = vals[4] * IMG_SIZE, vals[5] * IMG_SIZE
        x2, y2 = vals[7] * IMG_SIZE, vals[8] * IMG_SIZE
        e1, e2 = _canonical_order(np.array([x1, y1]), np.array([x2, y2]))
        out.append((e1, e2))
    return out


def endpoint_pair_distance(e1a, e2a, e1b, e2b):
    d_direct = np.sum((e1a - e1b) ** 2) + np.sum((e2a - e2b) ** 2)
    d_swapped = np.sum((e1a - e2b) ** 2) + np.sum((e2a - e1b) ** 2)
    return float(min(d_direct, d_swapped))


def run_inference(weights: str, split: str, imgsz: int = 800, conf: float = 0.001):
    from ultralytics import YOLO
    model = YOLO(weights)
    img_dir = DATA_SEG / "images" / split
    stems = sorted(p.stem for p in (DATA_SEG / "labels" / split).glob("*.txt"))
    preds = {}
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
        if getattr(r, "keypoints", None) is not None and len(r.keypoints):
            kpts = r.keypoints.xy.cpu().numpy()  # (N, 2, 2)
            confs = r.boxes.conf.cpu().numpy() if r.boxes is not None else np.ones(len(kpts))
            for kp, cf in zip(kpts, confs):
                e1, e2 = _canonical_order(kp[0], kp[1])
                entries.append({"e1": e1.tolist(), "e2": e2.tolist(), "conf": float(cf)})
        preds[stem] = entries
    return preds, stems


def evaluate(weights: str, split: str):
    from ultralytics.utils.metrics import ap_per_class

    preds, stems = run_inference(weights, split)

    epe_all, ang_err_all = [], []
    sap_tp = {t: [] for t in SAP_THRESHOLDS_PX}
    sap_conf = {t: [] for t in SAP_THRESHOLDS_PX}
    n_gt_total = 0

    for stem in stems:
        gts = load_gt_endpoints(stem, split)
        n_gt_total += len(gts)
        pe = preds.get(stem, [])
        pred_eps = [(np.array(e["e1"]), np.array(e["e2"])) for e in pe]
        pred_conf = [e["conf"] for e in pe]
        order = np.argsort([-c for c in pred_conf])

        n_gt_here = len(gts)
        dist_mat = np.full((n_gt_here, len(pred_eps)), np.inf)
        for gi, (ge1, ge2) in enumerate(gts):
            for pi, (pe1, pe2) in enumerate(pred_eps):
                dist_mat[gi, pi] = endpoint_pair_distance(ge1, ge2, pe1, pe2)

        for thr in SAP_THRESHOLDS_PX:
            tp = np.zeros(len(pred_eps), dtype=bool)
            matched = set()
            for pi in order:
                if n_gt_here == 0:
                    break
                d2 = dist_mat[:, pi]
                gi = int(np.argmin(d2)) if len(d2) else -1
                if gi >= 0 and d2[gi] < thr ** 2 and gi not in matched:
                    tp[pi] = True
                    matched.add(gi)
            sap_tp[thr].append(tp)
            sap_conf[thr].append(np.array(pred_conf))

        matched_gt = set()
        for pi in order:
            if n_gt_here == 0:
                break
            d2 = dist_mat[:, pi]
            gi = int(np.argmin(d2)) if len(d2) else -1
            if gi < 0 or gi in matched_gt:
                continue
            matched_gt.add(gi)
            pe1, pe2 = pred_eps[pi]
            ge1, ge2 = gts[gi]
            epe_all.append(np.sqrt(min(
                np.sum((pe1 - ge1) ** 2) + np.sum((pe2 - ge2) ** 2),
                np.sum((pe1 - ge2) ** 2) + np.sum((pe2 - ge1) ** 2),
            ) / 2))

    sap_results = {}
    for thr in SAP_THRESHOLDS_PX:
        tp = np.concatenate(sap_tp[thr], axis=0)[:, None] if sap_tp[thr] else np.zeros((0, 1), dtype=bool)
        tp = np.repeat(tp, len(IOUV), axis=1)
        conf = np.concatenate(sap_conf[thr], axis=0) if sap_conf[thr] else np.zeros((0,))
        pred_cls = np.zeros_like(conf)
        target_cls = np.zeros(n_gt_total)
        if len(conf) == 0 or n_gt_total == 0:
            sap_results[f"sAP{int(thr)}"] = 0.0
            continue
        res = ap_per_class(tp, conf, pred_cls, target_cls, plot=False)
        sap_results[f"sAP{int(thr)}"] = float(res[5][:, 0].mean())

    return {
        "epe_px_mean": float(np.mean(epe_all)) if epe_all else None,
        "n_matched_for_localisation": len(epe_all),
        "n_gt": n_gt_total,
        **sap_results,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test"])
    args = ap.parse_args()
    result = evaluate(args.weights, args.split)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
