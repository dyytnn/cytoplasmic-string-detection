"""Read and audit the patient-level manifests for the JMLMC revision."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SPLITS = ("train", "val", "test")
REQUIRED_FIELDS = {"video", "patient", "frame", "label", "n_boxes", "source",
                   "image", "label_file", "split"}


@dataclass(frozen=True)
class Frame:
    stem: str
    video: str
    patient: str
    index: int
    split: str
    image: Path
    source: str
    polygons: np.ndarray
    pending_review: bool


def _assignments(groups: dict, field: str) -> dict[str, str]:
    by_id = {}
    if set(groups[field]) != set(SPLITS):
        raise ValueError(f"expected train, val and test in {field}")
    for split in SPLITS:
        for identifier in groups[field][split]:
            if identifier in by_id:
                raise ValueError(f"duplicate {field} identifier in split JSON")
            by_id[identifier] = split
    return by_id


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _location(value: str, base: Path) -> Path:
    return base / value


def _read_polygons(path: Path) -> np.ndarray:
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 9 or parts[0] != "0":
            raise ValueError("expected single-class YOLO OBB label")
        boxes.append([float(v) for v in parts[1:]])
    polygons = np.asarray(boxes, dtype=np.float64).reshape(-1, 4, 2)
    if not np.isfinite(polygons).all() or np.any((polygons < 0) | (polygons > 1)):
        raise ValueError("reference coordinates must be normalized to [0,1]")
    if np.any(np.ptp(polygons, axis=1) == 0):
        raise ValueError("reference contains a zero-extent box")
    return polygons


def load_manifest(frames_csv: Path, groups_json: Path, *,
                  train_val_only: bool = False) -> list[Frame]:
    groups = json.loads(groups_json.read_text())
    videos = _assignments(groups, "videos")
    patients = _assignments(groups, "patients")
    frames, stems, frame_ids = [], set(), set()
    video_patients = {}
    with frames_csv.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = REQUIRED_FIELDS - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            try:
                patient, video, split = row["patient"], row["video"], row["split"]
                if train_val_only and split not in {"train", "val"}:
                    raise ValueError("train/val-only manifest includes a different split")
                index = int(row["frame"])
                if index < 0 or split != videos.get(video) or split != patients.get(patient):
                    raise ValueError("frame split disagrees with video/patient split")
                if video_patients.setdefault(video, patient) != patient:
                    raise ValueError("video is assigned to multiple patients")
                image = _location(row["image"], frames_csv.parent)
                key = (video, index)
                if key in frame_ids or image.stem in stems:
                    raise ValueError("duplicate video/frame or image stem")
                if not row["image"] or not image.is_file():
                    raise ValueError("missing image")
                label, n_boxes = int(row["label"]), int(row["n_boxes"])
                if n_boxes < 0 or label != int(n_boxes > 0):
                    raise ValueError("label and box count disagree")
                label_file = row["label_file"]
                if not label_file and n_boxes:
                    raise ValueError("positive frame has no label file")
                polygons = (_read_polygons(_location(label_file, frames_csv.parent))
                            if label_file else np.zeros((0, 4, 2)))
                if len(polygons) != n_boxes:
                    raise ValueError("file and manifest box count disagree")
                if label:
                    pending_review = False
                elif row.get("review_status"):
                    if row["review_status"] not in {"confirmed_negative", "unreviewed"}:
                        raise ValueError("invalid negative review_status")
                    pending_review = row["review_status"] != "confirmed_negative"
                else:
                    pending_review = (int(row.get("neg_raters") or "0") <= 0
                                      or row.get("neg_disputed", "").lower() == "true")
                frames.append(Frame(image.stem, video, patient, index, split, image,
                                    row["source"], polygons, pending_review))
                frame_ids.add(key)
                stems.add(image.stem)
            except (ValueError, OSError, TypeError) as exc:
                raise ValueError(f"{frames_csv.name}:{reader.line_num}: {exc}") from exc
    if set(video_patients) != set(videos) or set(video_patients.values()) != set(patients):
        raise ValueError("frame manifest and split JSON cover different videos/patients")
    return frames


def audit_manifest(frames: list[Frame]) -> dict:
    report = {}
    for split in SPLITS:
        rows = [f for f in frames if f.split == split]
        negative = [f for f in rows if not len(f.polygons)]
        report[split] = {
            "patients": len({f.patient for f in rows}),
            "videos": len({f.video for f in rows}),
            "positive_frames": len(rows) - len(negative),
            "negative_frames": len(negative),
            "boxes": sum(len(f.polygons) for f in rows),
            "pending_review_in_manifest_by_source": dict(Counter(
                f.source for f in negative if f.pending_review
            )),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    args = parser.parse_args()
    try:
        frames = load_manifest(args.frames, args.groups)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps({"frames_sha256": sha256_file(args.frames),
                      "groups_sha256": sha256_file(args.groups),
                      "splits": audit_manifest(frames)}, indent=2))


if __name__ == "__main__":
    main()
