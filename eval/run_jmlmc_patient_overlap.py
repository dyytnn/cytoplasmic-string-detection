"""Does the historical OBB advantage depend on patients shared with training?

Re-scores the ORIGINAL cached test predictions (no training, no GPU) under P1,
separately for test patients who also contributed videos to the original
training set and for patients who did not.

Run from the repository root:

    python eval/run_jmlmc_patient_overlap.py --output logs/jmlmc_67455/patient_overlap.json

Only counts and scores are written; patient identifiers are never printed.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import common_protocol as cp

PREDS = Path("eval/outputs/common_protocol/preds")
FRAMES = Path("data/splits/cs_frames_v1.csv")
HBB = ["yolo_hbb__s0", "hbb_base__s1", "hbb_base__s2"]
OBB = ["yolo_obb__s0", "obb_base__s1", "obb_base__s2"]
# Published historical P1 values: HBB per seed (Table S3) and the OBB mean.
HBB_EXPECTED = [0.25818, 0.25093, 0.25418]
OBB_EXPECTED_MEAN = 0.268


def original_patients(frames_csv: Path) -> tuple[dict, dict]:
    """Return patients per original split and the patient of each positive test frame."""
    patients, test_frames = defaultdict(set), {}
    with frames_csv.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if not row["source"].startswith("data_622_2/"):
                continue
            split = row["source"].split("/")[1]
            patients[split].add(row["patient"])
            if split == "test":
                test_frames[Path(row["image"]).stem] = row["patient"]
    return patients, test_frames


def score_frames(cache: Path, stems: list[str], references: dict) -> dict:
    """Match one cache frame by frame, exactly as in the historical P1 audit."""
    predictions = json.loads(cache.read_text())
    out = {}
    for stem in stems:
        preds = predictions[stem]
        conf = np.asarray([p["conf"] for p in preds], dtype=float)
        boxes = np.asarray([cp.obb8_to_hbb_xyxy(np.asarray(p["poly"])) for p in preds]).reshape(-1, 4)
        out[stem] = (conf, cp.greedy_match(cp.xyxy_iou_matrix(references[stem], boxes), conf))
    return out


def map5095(run: dict, stems: list[str], n_gt: dict) -> float:
    conf = np.concatenate([run[s][0] for s in stems])
    hits = np.concatenate([run[s][1] for s in stems])
    total = sum(n_gt[s] for s in stems)
    if not len(conf) or not total:
        return 0.0
    return cp._ap_per_class(hits, conf, np.zeros(len(conf)), np.zeros(total))["map5095"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--frames", type=Path, default=FRAMES)
    parser.add_argument("--preds", type=Path, default=PREDS)
    parser.add_argument("--hbb", nargs=3, default=HBB, metavar="NAME", help="seeds 0 1 2")
    parser.add_argument("--obb", nargs=3, default=OBB, metavar="NAME", help="seeds 0 1 2")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.replicates < 1:
        parser.error("replicates must be positive")

    caches = {kind: [args.preds / f"{name}_test.json" for name in names]
              for kind, names in (("hbb", args.hbb), ("obb", args.obb))}
    absent = [str(p) for paths in caches.values() for p in paths if not p.is_file()]
    if absent:
        parser.error("missing prediction caches: " + ", ".join(absent))

    patients, frame_patient = original_patients(args.frames)
    stems = sorted(frame_patient)
    if set(stems) != set(cp.read_split_list("test", "obb")):
        parser.error("test frames in the CSV and in the original test list differ")
    references = {s: np.asarray([cp.obb8_to_hbb_xyxy(p) for p in
                                 cp.load_gt_obb_polygon_split(s, "test")]).reshape(-1, 4) for s in stems}
    n_gt = {s: len(r) for s, r in references.items()}

    runs = {k: [score_frames(p, stems, references) for p in paths] for k, paths in caches.items()}

    shared = patients["test"] & patients["train"]
    groups = {"all": patients["test"], "shared_with_train": shared,
              "not_in_train": patients["test"] - shared}
    by_patient = defaultdict(list)
    for stem in stems:
        by_patient[frame_patient[stem]].append(stem)

    def scores(selected: list[str]) -> tuple[list, list]:
        return tuple([map5095(run, selected, n_gt) for run in runs[k]] for k in ("hbb", "obb"))

    result = {"metric": "P1 mAP50:95, original positive test frames, original models", "groups": {}}
    for name, members in groups.items():
        chosen = [s for p in sorted(members) for s in by_patient[p]]
        hbb, obb = scores(chosen)
        result["groups"][name] = {
            "patients": len(members), "frames": len(chosen), "boxes": sum(n_gt[s] for s in chosen),
            "hbb_per_seed": hbb, "obb_per_seed": obb,
            "hbb_mean": float(np.mean(hbb)), "obb_mean": float(np.mean(obb)),
            "obb_minus_hbb_per_seed": np.subtract(obb, hbb).tolist(),
            "obb_minus_hbb": float(np.mean(np.subtract(obb, hbb))),
        }

    # The whole-test scores must reproduce the published values before anything is interpreted.
    whole = result["groups"]["all"]
    result["reproduces_published"] = bool(
        np.allclose(whole["hbb_per_seed"], HBB_EXPECTED, atol=2e-4)
        and abs(whole["obb_mean"] - OBB_EXPECTED_MEAN) < 1e-3)

    # Patients are resampled within each group; the same draw is used for both models and all seeds.
    rng = np.random.default_rng(67455)
    draws = {"shared_with_train": [], "not_in_train": []}
    for _ in range(args.replicates):
        for name, values in draws.items():
            members = sorted(groups[name])
            picked = rng.integers(len(members), size=len(members))
            hbb, obb = scores([s for i in picked for s in by_patient[members[i]]])
            values.append(float(np.mean(np.subtract(obb, hbb))))
    for name, values in draws.items():
        result["groups"][name]["ci95"] = np.quantile(values, [0.025, 0.975]).tolist()
    difference = np.subtract(draws["shared_with_train"], draws["not_in_train"])
    result["shared_minus_not_shared"] = {
        "delta": (result["groups"]["shared_with_train"]["obb_minus_hbb"]
                  - result["groups"]["not_in_train"]["obb_minus_hbb"]),
        "ci95": np.quantile(difference, [0.025, 0.975]).tolist(), "replicates": args.replicates,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    if not result["reproduces_published"]:
        print("\nWARNING: whole-test scores do not reproduce the published values. "
              "Check the cache names before using these results.")


if __name__ == "__main__":
    main()
