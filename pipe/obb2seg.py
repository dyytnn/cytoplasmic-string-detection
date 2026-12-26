"""Convert oriented labels to horizontal boxes and two endpoint keypoints."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from obb2hbb import obb_line_to_hbb  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent.parent / "eval"))
from sap import polygon_to_endpoints  # noqa: E402

IMG_SIZE = 800  # all images are 800x800


def obb_line_to_pose(line: str, img_size: int = IMG_SIZE):
    """1 OBB label line (normalized 8-coord) -> pose line fields, or None."""
    hbb = obb_line_to_hbb(line)
    if hbb is None:
        return None
    cls_id, cx, cy, w, h = hbb

    parts = line.strip().split()
    coords = np.array(list(map(float, parts[1:])), dtype=np.float64).reshape(4, 2)
    poly_px = coords * img_size
    e1_px, e2_px = polygon_to_endpoints(poly_px)
    e1 = e1_px / img_size
    e2 = e2_px / img_size
    e1 = np.clip(e1, 0.0, 1.0)
    e2 = np.clip(e2, 0.0, 1.0)

    return cls_id, cx, cy, w, h, e1[0], e1[1], e2[0], e2[1]


def convert(src_root: Path, dst_root: Path, splits=("train", "val", "test"),
            class_names=("string",)):
    dst_root.mkdir(parents=True, exist_ok=True)
    n_boxes_total = 0
    n_images_total = 0

    for split in splits:
        src_img_dir = src_root / "images" / split
        src_lbl_dir = src_root / "labels" / split
        dst_img_dir = dst_root / "images" / split
        dst_lbl_dir = dst_root / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        img_files = sorted(src_img_dir.glob("*"))
        img_files = [p for p in img_files if p.suffix.lower() in (".jpg", ".jpeg", ".png")]
        print(f"[{split}] {len(img_files)} images")
        n_images_total += len(img_files)

        for img_path in tqdm(img_files, desc=f"  SEG {split}"):
            dst_img = dst_img_dir / img_path.name
            if not dst_img.exists():
                shutil.copy2(img_path, dst_img)

            lbl_path = src_lbl_dir / (img_path.stem + ".txt")
            dst_lbl = dst_lbl_dir / (img_path.stem + ".txt")
            if not lbl_path.exists():
                dst_lbl.write_text("")
                continue

            lines_out = []
            for line in lbl_path.read_text().splitlines():
                if not line.strip():
                    continue
                result = obb_line_to_pose(line)
                if result is None:
                    continue
                cls_id, cx, cy, w, h, x1, y1, x2, y2 = result
                lines_out.append(
                    f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f} "
                    f"{x1:.6f} {y1:.6f} 2 {x2:.6f} {y2:.6f} 2"
                )
                n_boxes_total += 1
            dst_lbl.write_text("\n".join(lines_out) + ("\n" if lines_out else ""))

    yaml_content = f"""# Segment (2-endpoint pose) representation of Cytoplasmic Strings.
# Endpoints defined identically to eval/sap.py::polygon_to_endpoints
# (midpoints of the OBB's short edges, canonical left-to-right order).
path: {dst_root.resolve()}
train: images/train
val: images/val
test: images/test

kpt_shape: [2, 3]  # x, y, visibility per endpoint
flip_idx: [0, 1]   # identity -- endpoint identity is "leftmost", not anatomical

nc: {len(class_names)}
names: {list(class_names)}
"""
    (dst_root / "data.yaml").write_text(yaml_content)
    print(f"\n[obb2seg] Done -> {dst_root}")
    print(f"  images: {n_images_total}  boxes converted: {n_boxes_total}")
    print(f"  data.yaml: {dst_root / 'data.yaml'}")


def visual_check(dst_root: Path, split: str = "val", n: int = 30, seed: int = 0):
    """Draw OBB (reconstructed from HBB is NOT possible -- draw HBB box +
    2 endpoints) on `n` random images, save under dst_root/_visual_check/,
    for a human sanity pass ."""
    import cv2

    rng = np.random.default_rng(seed)
    img_dir = dst_root / "images" / split
    lbl_dir = dst_root / "labels" / split
    out_dir = dst_root / "_visual_check"
    out_dir.mkdir(exist_ok=True)

    candidates = [p for p in img_dir.glob("*")
                  if p.suffix.lower() in (".jpg", ".jpeg", ".png")
                  and (lbl_dir / (p.stem + ".txt")).exists()
                  and (lbl_dir / (p.stem + ".txt")).read_text().strip()]
    chosen = rng.choice(candidates, min(n, len(candidates)), replace=False)

    for img_path in chosen:
        img = cv2.imread(str(img_path))
        h_img, w_img = img.shape[:2]
        for line in (lbl_dir / (img_path.stem + ".txt")).read_text().splitlines():
            parts = line.split()
            if len(parts) != 11:
                continue
            _, cx, cy, w, h, x1, y1, _, x2, y2, _ = map(float, parts)
            cx, w = cx * w_img, w * w_img
            cy, h = cy * h_img, h * h_img
            x1i, y1i = int(x1 * w_img), int(y1 * h_img)
            x2i, y2i = int(x2 * w_img), int(y2 * h_img)
            cv2.rectangle(img, (int(cx - w / 2), int(cy - h / 2)),
                           (int(cx + w / 2), int(cy + h / 2)), (0, 255, 0), 1)
            cv2.circle(img, (x1i, y1i), 4, (0, 0, 255), -1)   # endpoint 1 = red
            cv2.circle(img, (x2i, y2i), 4, (255, 0, 0), -1)   # endpoint 2 = blue
            cv2.line(img, (x1i, y1i), (x2i, y2i), (0, 255, 255), 1)
        cv2.imwrite(str(out_dir / img_path.name), img)
    print(f"[visual_check] wrote {len(chosen)} images -> {out_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/obb")
    ap.add_argument("--dst", default="data/pose")
    ap.add_argument("--skip-visual-check", action="store_true")
    args = ap.parse_args()

    src_root, dst_root = Path(args.src), Path(args.dst)
    convert(src_root, dst_root)
    if not args.skip_visual_check:
        visual_check(dst_root, split="val", n=30)


if __name__ == "__main__":
    main()
