"""Manifest-based full-cohort P1 evaluation for JMLMC-67455."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common_protocol import (
    DATA_OBB_DIR, IOUV, _ap_per_class, greedy_match, hbb_xyxy_to_poly,
    load_gt_obb_polygon_split, obb8_to_hbb_xyxy, read_split_list, xyxy_iou_matrix,
)
from revision_manifest import Frame, load_manifest, sha256_file

SCORE_SETTINGS = {"imgsz": 800, "conf": 0.001, "iou": 0.7, "max_det": 300,
                  "rect": False, "half": False, "batch": 1}


@dataclass(frozen=True)
class Matches:
    frame: Frame
    confidence: np.ndarray
    true_positives: np.ndarray


def match_frame(frame: Frame, predictions: list, height: int, width: int) -> Matches:
    if min(height, width) <= 0:
        raise ValueError(f"invalid image shape for {frame.stem}")
    if not isinstance(predictions, list):
        raise ValueError(f"predictions must be a list for {frame.stem}")
    polygons = np.asarray([p["poly"] for p in predictions], dtype=float)
    if not predictions:
        polygons = polygons.reshape(0, 4, 2)
    conf = np.asarray([p["conf"] for p in predictions], dtype=float)
    if (polygons.shape != (len(predictions), 4, 2) or not np.isfinite(polygons).all()
            or conf.shape != (len(predictions),) or not np.isfinite(conf).all()
            or np.any((conf < 0) | (conf > 1))):
        raise ValueError(f"invalid prediction geometry or confidence for {frame.stem}")
    reference = frame.polygons * [width, height]
    gt = np.asarray([obb8_to_hbb_xyxy(p) for p in reference]).reshape(-1, 4)
    boxes = np.asarray([obb8_to_hbb_xyxy(p) for p in polygons]).reshape(-1, 4)
    return Matches(frame, conf, confidence_match(xyxy_iou_matrix(gt, boxes), conf))


def confidence_match(iou: np.ndarray, confidence: np.ndarray) -> np.ndarray:
    """Assign each detection its highest-IoU available GT, with stable ties."""
    n_gt, n_pred = iou.shape
    hits = np.zeros((n_pred, len(IOUV)), dtype=bool)
    if not n_gt or not n_pred:
        return hits
    order = np.argsort(-confidence, kind="stable")
    for column, cutoff in enumerate(IOUV):
        available = np.ones(n_gt, dtype=bool)
        for index in order:
            eligible = np.where(available, iou[:, index], -1.0)
            best = int(eligible.argmax())
            if eligible[best] >= cutoff:
                hits[index, column] = True
                available[best] = False
                if not available.any():
                    break
    return hits


def match_predictions(frames: list[Frame], predictions: dict) -> list[Matches]:
    expected = {frame.stem for frame in frames}
    actual = set(predictions)
    if expected != actual:
        raise ValueError(f"cache coverage mismatch: {len(expected - actual)} missing, "
                         f"{len(actual - expected)} unexpected")
    matches = []
    for frame in frames:
        entry = predictions[frame.stem]
        matches.append(match_frame(frame, entry["predictions"], *entry["shape"]))
    return matches


def pooled_ap(matches: list[Matches]) -> dict:
    n_gt = sum(len(m.frame.polygons) for m in matches)
    if not n_gt or not any(len(m.confidence) for m in matches):
        return dict.fromkeys(("map50", "map5095", "precision", "recall"), 0.0 if n_gt else None)
    conf = np.concatenate([m.confidence for m in matches])
    tp = np.concatenate([m.true_positives for m in matches])
    return _ap_per_class(tp, conf, np.zeros(len(conf)), np.zeros(n_gt))


def pooled_metrics(matches: list[Matches]) -> dict:
    negative = [m for m in matches if not len(m.frame.polygons)]
    ap = pooled_ap(matches)
    return {
        "n_frames": len(matches),
        "n_gt": sum(len(m.frame.polygons) for m in matches),
        "n_pred": sum(len(m.confidence) for m in matches),
        "n_negative_frames": len(negative),
        "P1": {
            "map50": ap["map50"], "map5095": ap["map5095"],
            "precision_at_max_f1": ap["precision"], "recall_at_max_f1": ap["recall"],
        },
        "fp_per_negative_frame": {
            str(threshold): (sum(np.count_nonzero(m.confidence >= threshold) for m in negative)
                             / len(negative)) if negative else None
            for threshold in (0.25, 0.5)
        },
    }


def paired_bootstrap(reference: list[list[Matches]], candidate: list[list[Matches]],
                     group: str, replicates: int, seed: int) -> dict:
    if group not in {"patient", "video"} or replicates < 1:
        raise ValueError("use patient/video grouping and at least one bootstrap replicate")
    if not reference or len(reference) != len(candidate):
        raise ValueError("paired bootstrap requires matching nonempty seed lists")
    frames = [m.frame for m in reference[0]]
    if not frames or not any(len(f.polygons) for f in frames):
        raise ValueError("paired bootstrap requires ground truth")
    for run in reference + candidate:
        if [m.frame.stem for m in run] != [f.stem for f in frames]:
            raise ValueError("paired runs must cover the same frames in the same order")
    groups = {}
    for idx, frame in enumerate(frames):
        groups.setdefault(getattr(frame, group), []).append(idx)
    if len(groups) < 2:
        raise ValueError("paired bootstrap requires at least two clusters")
    members = list(groups.values())
    rng = np.random.default_rng(seed)

    def delta(indices: list[int]) -> float:
        ref = [pooled_ap([run[i] for i in indices])["map5095"] for run in reference]
        cand = [pooled_ap([run[i] for i in indices])["map5095"] for run in candidate]
        return float(np.mean(np.subtract(cand, ref)))

    samples = []
    for _ in range(replicates):
        indices = [i for cluster in rng.integers(len(members), size=len(members)) for i in members[cluster]]
        if any(len(frames[i].polygons) for i in indices):
            samples.append(delta(indices))
    if not samples:
        raise ValueError("no valid bootstrap replicates with ground truth")
    return {
        "delta_map5095": delta(list(range(len(frames)))),
        "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        "cluster": group, "n_clusters": len(members), "seed": seed,
        "replicates": replicates, "valid_replicates": len(samples),
    }


def cohort_metadata(frames_csv: Path, groups_json: Path, split: str, frames: list[Frame]) -> dict:
    reference = hashlib.sha256()
    for frame in frames:
        reference.update(frame.stem.encode())
        reference.update(b"\x00")
        reference.update(len(frame.polygons).to_bytes(8, "little"))
        reference.update(frame.polygons.astype("<f8", copy=False).tobytes())
    return {"frames_sha256": sha256_file(frames_csv), "groups_sha256": sha256_file(groups_json),
            "reference_sha256": reference.hexdigest(), "split": split,
            "coordinates": "original_image_pixels", "prediction_settings": SCORE_SETTINGS}


def load_cache(path: Path, metadata: dict) -> dict:
    cache = json.loads(path.read_text())
    if not isinstance(cache.get("metadata"), dict):
        raise ValueError("cache has no cohort metadata")
    if any(cache["metadata"].get(key) != value for key, value in metadata.items()):
        raise ValueError("cache metadata disagrees with the requested cohort")
    return cache["frames"]


def infer(frames: list[Frame], weights: Path, task: str, device: str) -> tuple[dict, dict]:

    # Auxiliary trainer checkpoints can contain the original top-level head and loss modules.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipe" / "aux_angle"))
    import torch
    import ultralytics

    model = ultralytics.YOLO(str(weights))
    if model.task != task:
        raise ValueError(f"checkpoint task {model.task!r} does not match {task!r}")
    predictions = {}
    for frame in frames:
        # For one input image, the fork's NMS timeout is checked after output is stored.
        result = model.predict(source=str(frame.image), **SCORE_SETTINGS,
                               device=device, verbose=False, save=False)[0]
        detections = result.obb if task == "obb" else result.boxes
        if detections is None:
            raise ValueError(f"model returned no {task} detection object for {frame.stem}")
        if task == "obb":
            polygons = detections.xyxyxyxy.cpu().numpy()
        else:
            polygons = np.asarray([hbb_xyxy_to_poly(b) for b in detections.xyxy.cpu().numpy()])
        predictions[frame.stem] = {
            "shape": list(result.orig_shape),
            "predictions": [{"poly": poly.tolist(), "conf": float(score)}
                            for poly, score in zip(polygons, detections.conf.cpu().numpy())],
        }
    provenance = {"weights_sha256": sha256_file(weights), "task": task, "device": device,
                  "torch_version": torch.__version__, "ultralytics_version": ultralytics.__version__}
    return predictions, provenance


def write_cache(output: Path, payload: dict) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            json.dump(payload, stream, allow_nan=False)
            stream.close()
            temp.replace(output)
        finally:
            temp.unlink(missing_ok=True)


def audit_historical(cache_paths: list[Path]) -> dict:
    """Isolate cohort and matcher effects using the original positive-only caches."""

    import torch
    from ultralytics.engine.validator import BaseValidator

    class Validator:
        iouv = torch.tensor(IOUV, dtype=torch.float32)

    validator = Validator()
    hbb_stems = set(read_split_list("test", "hbb"))
    frames = []
    for stem in read_split_list("test", "obb"):
        polygons = np.asarray(load_gt_obb_polygon_split(stem, "test")).reshape(-1, 4, 2) / 800
        frames.append(Frame(stem, "", "", 0, "test", DATA_OBB_DIR / stem, "", polygons, False))
    if hbb_stems - {f.stem for f in frames}:
        raise ValueError("native reference has frames outside the P1 cohort")

    rows = {}
    for path in cache_paths:
        cached = json.loads(path.read_text())
        p1, native = [], []
        for frame in frames:
            preds = cached[frame.stem]
            confidence = np.asarray([p["conf"] for p in preds])
            gt = np.asarray([obb8_to_hbb_xyxy(p * 800) for p in frame.polygons]).reshape(-1, 4)
            boxes = np.asarray([obb8_to_hbb_xyxy(np.asarray(p["poly"])) for p in preds]).reshape(-1, 4)
            iou = xyxy_iou_matrix(gt, boxes)
            p1.append(Matches(frame, confidence, greedy_match(iou, confidence)))
            matches = BaseValidator.match_predictions(
                validator, torch.zeros(len(boxes)), torch.zeros(len(gt)), torch.tensor(iou),
            )
            native.append(Matches(frame, confidence, matches.numpy()))
        rows[path.stem] = {
            "cache_sha256": sha256_file(path),
            "p1_full_positive": pooled_metrics(p1),
            "p1_native_subset": pooled_metrics([m for m in p1 if m.frame.stem in hbb_stems]),
            "native_matcher_full_positive": pooled_metrics(native),
        }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    audit = subs.add_parser("audit-historical")
    audit.add_argument("cache", type=Path, nargs="+")
    score = subs.add_parser("score")
    score.add_argument("cache", type=Path)
    collect = subs.add_parser("infer")
    collect.add_argument("--weights", type=Path, required=True)
    collect.add_argument("--task", choices=("detect", "obb"), required=True)
    collect.add_argument("--device", default="0")
    collect.add_argument("--output", type=Path, required=True)
    bootstrap = subs.add_parser("bootstrap")
    bootstrap.add_argument("--pair", nargs=3, action="append", required=True,
                           metavar=("SEED", "REFERENCE_CACHE", "CANDIDATE_CACHE"))
    bootstrap.add_argument("--cluster", choices=("patient", "video"), default="patient")
    bootstrap.add_argument("--replicates", type=int, default=2000)
    bootstrap.add_argument("--seed", type=int, default=67455)
    for command in (score, collect, bootstrap):
        command.add_argument("--frames", type=Path, required=True)
        command.add_argument("--groups", type=Path, required=True)
        command.add_argument("--split", choices=("val", "test"), required=True)
        command.add_argument("--allow-pending-review", action="store_true",
                             help="for a pilot only, keep negatives flagged in the older manifest")
    args = parser.parse_args()
    try:
        if args.command == "audit-historical":
            result = audit_historical(args.cache)
        else:
            frames = [f for f in load_manifest(args.frames, args.groups) if f.split == args.split]
            if not frames:
                raise ValueError("requested split has no frames")
            pending = sum(f.pending_review for f in frames)
            if pending and not args.allow_pending_review:
                raise ValueError(f"{pending} frames have pending review in the manifest; "
                                 "use the final annotations or opt in to a pilot")
            metadata = cohort_metadata(args.frames, args.groups, args.split, frames)
            result = {"cohort": metadata, "pending_review_in_manifest": pending, "pilot": bool(pending)}
            if args.command == "infer":
                if args.output.exists():
                    raise ValueError(f"cache output already exists: {args.output}")
                predictions, provenance = infer(frames, args.weights, args.task, args.device)
                match_predictions(frames, predictions)
                write_cache(args.output, {"metadata": {**metadata, **provenance}, "frames": predictions})
                result.update(provenance, cache_sha256=sha256_file(args.output))
            elif args.command == "score":
                matches = match_predictions(frames, load_cache(args.cache, metadata))
                result.update(cache_sha256=sha256_file(args.cache), full=pooled_metrics(matches),
                              positive_only=pooled_metrics([m for m in matches if len(m.frame.polygons)]))
            else:
                if len({pair[0] for pair in args.pair}) != len(args.pair):
                    raise ValueError("duplicate training seed in --pair")
                refs, candidates, cache_pairs = [], [], []
                for seed, ref, candidate in args.pair:
                    a, b = Path(ref), Path(candidate)
                    refs.append(match_predictions(frames, load_cache(a, metadata)))
                    candidates.append(match_predictions(frames, load_cache(b, metadata)))
                    cache_pairs.append({"training_seed": seed, "reference": sha256_file(a),
                                        "candidate": sha256_file(b)})
                result.update(paired_bootstrap(refs, candidates, args.cluster, args.replicates, args.seed),
                              cache_pairs=cache_pairs)
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
