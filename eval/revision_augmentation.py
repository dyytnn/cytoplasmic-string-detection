"""Compare HBB-first and polygon-first labels under the same augmentation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from revision_manifest import Frame, load_manifest


def corners(box: np.ndarray) -> np.ndarray:
    lo, hi = box.min(axis=0), box.max(axis=0)
    return np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]]], dtype=np.float32)


def transform_box_pair(polygon: np.ndarray, transform: np.ndarray, canvas: int) -> tuple:
    loose = cv2.transform(corners(polygon)[None], transform)[0]
    warped = cv2.transform(polygon.astype(np.float32)[None], transform)[0]
    window = np.array([[0, 0], [canvas, 0], [canvas, canvas], [0, canvas]], dtype=np.float32)
    visible_area, visible = cv2.intersectConvexConvex(warped, window)
    enclosing = corners(np.clip(loose, 0, canvas))
    if visible_area <= 0 or visible is None:
        return enclosing, None, None, 0.0
    visible = visible.reshape(-1, 2)
    full_area = abs(cv2.contourArea(warped))
    return enclosing, corners(visible), visible, visible_area / full_area


def area(box: np.ndarray) -> float:
    return float(np.ptp(box, axis=0).prod())


def transforms(size: int):
    mid = (size / 2, size / 2)
    for degrees in (0, -5, 5, -10, 10):
        yield "rotate_only", degrees, cv2.getRotationMatrix2D(mid, degrees, 1.0)
        matrix = cv2.getRotationMatrix2D(mid, degrees, 1.2)
        shear = np.array([[1, np.tan(np.deg2rad(2)), 0],
                          [0, 1, 0], [0, 0, 1]], dtype=float)
        shear[0, 2] = -shear[0, 1] * mid[1] + size * 0.08
        shear[1, 2] = -size * 0.06
        affine = (shear @ np.vstack((matrix, [0, 0, 1])))[:2]
        yield "zoom_shear_crop", degrees, affine


def audit_augmentation(frames: list[Frame], size: int) -> tuple[dict, dict]:
    stats, examples = {}, {}
    for scenario, degrees, transform in transforms(size):
        ratios, clipped, loose_only = [], 0, 0
        for frame in frames:
            for label in frame.polygons:
                loose, tight, polygon, visible = transform_box_pair(label * size, transform, size)
                if tight is None:
                    loose_only += area(loose) > 0
                    continue
                clipped += visible < 0.999
                ratio = area(loose) / area(tight)
                ratios.append(ratio)
                if visible < 0.999 and ratio > 1.1 and scenario not in examples:
                    examples[scenario] = (frame.image, degrees, transform, loose, tight, polygon)
        if not ratios:
            raise ValueError("no intersecting training polygons")
        values = np.array(ratios)
        stats[f"{scenario}_{degrees:+d}deg"] = {
            "jointly_visible_boxes": len(values),
            "clipped_polygons": int(clipped),
            "legacy_box_visible_without_polygon": int(loose_only),
            "median_legacy_to_polygon_area": float(np.median(values)),
            "p90_legacy_to_polygon_area": float(np.quantile(values, 0.9)),
            "median_pair_iou": float(np.median(1 / values)),
            "fraction_legacy_over_10pct_larger": float(np.mean(values > 1.1)),
        }
    return stats, examples


def save_examples(output: Path, examples: dict, size: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for name, (image, degrees, transform, loose, tight, polygon) in examples.items():
        source = cv2.imread(str(image))
        if source is None:
            raise ValueError(f"cannot read augmentation example {image.name}")
        source = cv2.resize(source, (size, size))
        canvas = cv2.warpAffine(source, transform, (size, size), borderValue=(114, 114, 114))
        for points, color in [(loose, (20, 125, 255)), (tight, (255, 235, 30)), (polygon, (85, 210, 80))]:
            cv2.polylines(canvas, [np.rint(points).astype(np.int32)], True, color, 3)
        path = output / f"{name}_{degrees:+d}deg.png"
        if not cv2.imwrite(str(path), canvas):
            raise OSError(f"cannot write {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--private-example-dir", type=Path,
                        help="optionally write clinical-image overlays to a private directory")
    args = parser.parse_args()
    frames = [f for f in load_manifest(args.frames, args.groups) if f.split == "train"]
    size = 800
    stats, examples = audit_augmentation(frames, size)
    if args.private_example_dir:
        save_examples(args.private_example_dir, examples, size)
    print(json.dumps({"split": "train", "n_input_boxes": sum(len(f.polygons) for f in frames),
                      "geometry": stats}, indent=2))


if __name__ == "__main__":
    main()
