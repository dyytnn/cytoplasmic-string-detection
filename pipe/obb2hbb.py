"""
obb2hbb.py
==========
Convert OBB labels (YOLOv11 OBB format) → HBB labels cho:
  1. YOLO HBB detect  (data_622_hbb/)
  2. COCO JSON format (data_622_rfdetr/)  dùng cho RF-DETR / RT-DETR

OBB label format (per line):
    class_id  x1 y1 x2 y2 x3 y3 x4 y4   (8 floats, normalized [0,1])

HBB YOLO format (per line):
    class_id  cx cy w h   (4 floats, normalized [0,1])

COCO format:
    annotations/instances_{split}.json

Cách dùng:
    python obb2hbb.py

    # Hoặc tuỳ chỉnh:
    python obb2hbb.py \
        --src  data/obb \
        --dst-yolo  data/hbb \
        --dst-coco  data/coco \
        --names string
"""

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Core conversion
# ---------------------------------------------------------------------------

def obb_line_to_hbb(line: str):
    """
    Parse 1 dòng OBB label → (cls_id, cx, cy, w, h) normalized.

    Returns None nếu dòng không hợp lệ.
    """
    parts = line.strip().split()
    if len(parts) != 9:
        return None
    cls_id = int(parts[0])
    coords = list(map(float, parts[1:]))
    xs = coords[0::2]  # x1,x2,x3,x4
    ys = coords[1::2]  # y1,y2,y3,y4
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    cx = (x_min + x_max) / 2
    cy = (y_min + y_max) / 2
    w  = x_max - x_min
    h  = y_max - y_min
    # Clip to [0, 1]
    cx = np.clip(cx, 0.0, 1.0)
    cy = np.clip(cy, 0.0, 1.0)
    w  = np.clip(w,  0.0, 1.0)
    h  = np.clip(h,  0.0, 1.0)
    return cls_id, cx, cy, w, h


# ---------------------------------------------------------------------------
# YOLO HBB output
# ---------------------------------------------------------------------------

def convert_to_yolo_hbb(
    src_root: Path,
    dst_root: Path,
    splits: list = ("train", "val", "test"),
    class_names: list = ("string",),
):
    """Convert OBB dataset → YOLO HBB dataset."""
    dst_root.mkdir(parents=True, exist_ok=True)

    for split in splits:
        src_img_dir = src_root / "images" / split
        src_lbl_dir = src_root / "labels" / split
        dst_img_dir = dst_root / "images" / split
        dst_lbl_dir = dst_root / "labels" / split
        dst_img_dir.mkdir(parents=True, exist_ok=True)
        dst_lbl_dir.mkdir(parents=True, exist_ok=True)

        img_files = sorted(src_img_dir.glob("*"))
        print(f"[{split}] {len(img_files)} images")

        for img_path in tqdm(img_files, desc=f"  HBB {split}"):
            # Copy image
            dst_img = dst_img_dir / img_path.name
            if not dst_img.exists():
                shutil.copy2(img_path, dst_img)

            # Convert label
            lbl_path = src_lbl_dir / (img_path.stem + ".txt")
            dst_lbl = dst_lbl_dir / (img_path.stem + ".txt")
            if not lbl_path.exists():
                dst_lbl.write_text("")
                continue

            lines_out = []
            for line in lbl_path.read_text().splitlines():
                result = obb_line_to_hbb(line)
                if result is None:
                    continue
                cls_id, cx, cy, w, h = result
                lines_out.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
            dst_lbl.write_text("\n".join(lines_out) + ("\n" if lines_out else ""))

    # Write data.yaml
    yaml_content = f"""path: {dst_root.resolve()}
train: images/train
val: images/val
test: images/test

nc: {len(class_names)}
names: {list(class_names)}
"""
    (dst_root / "data.yaml").write_text(yaml_content)
    print(f"\n[YOLO HBB] Done → {dst_root}")
    print(f"  data.yaml: {dst_root / 'data.yaml'}")


# ---------------------------------------------------------------------------
# COCO JSON output (for RF-DETR / RT-DETR)
# ---------------------------------------------------------------------------

def convert_to_coco(
    src_root: Path,
    dst_root: Path,
    splits: list = ("train", "val", "test"),
    class_names: list = ("string",),
):
    """Convert OBB dataset → COCO JSON format for RF-DETR."""
    dst_root.mkdir(parents=True, exist_ok=True)
    ann_dir = dst_root / "annotations"
    ann_dir.mkdir(exist_ok=True)

    # RF-DETR filters out categories with supercategory "none" when loading classes.
    categories = [{"id": i, "name": name, "supercategory": "object"}
                  for i, name in enumerate(class_names)]

    # RF-DETR expects: {split}/_annotations.coco.json  (images + json in same folder)
    split_map = {"train": "train", "val": "valid", "test": "test"}

    for split in splits:
        src_img_dir = src_root / "images" / split
        src_lbl_dir = src_root / "labels" / split
        coco_split  = split_map.get(split, split)
        dst_split_dir = dst_root / coco_split
        dst_split_dir.mkdir(parents=True, exist_ok=True)

        img_files = sorted(src_img_dir.glob("*"))
        print(f"[{split}] {len(img_files)} images → {coco_split}/")

        images_list = []
        annotations_list = []
        ann_id = 1

        for img_id, img_path in enumerate(tqdm(img_files, desc=f"  COCO {split}"), start=1):
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  [WARN] Cannot read: {img_path}")
                continue
            H, W = img.shape[:2]

            # Copy image vào cùng folder với annotation
            dst_img = dst_split_dir / img_path.name
            if not dst_img.exists():
                shutil.copy2(img_path, dst_img)

            images_list.append({
                "id": img_id,
                "file_name": img_path.name,
                "width": W,
                "height": H,
            })

            lbl_path = src_lbl_dir / (img_path.stem + ".txt")
            if not lbl_path.exists():
                continue

            for line in lbl_path.read_text().splitlines():
                result = obb_line_to_hbb(line)
                if result is None:
                    continue
                cls_id, cx, cy, w, h = result
                if not 0 <= cls_id < len(categories):
                    raise ValueError("class id is not covered by --names")

                bw = w * W
                bh = h * H
                bx = (cx - w / 2) * W
                by = (cy - h / 2) * H
                bx = max(0.0, bx)
                by = max(0.0, by)
                bw = min(bw, W - bx)
                bh = min(bh, H - by)

                annotations_list.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id,
                    "bbox": [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)],
                    "area": round(bw * bh, 2),
                    "iscrowd": 0,
                })
                ann_id += 1

        coco_json = {
            "info": {"description": f"Detection {split} - converted from OBB"},
            "categories": categories,
            "images": images_list,
            "annotations": annotations_list,
        }

        # RF-DETR expects _annotations.coco.json inside the split folder
        out_json = dst_split_dir / "_annotations.coco.json"
        with open(out_json, "w") as f:
            json.dump(coco_json, f)
        print(f"  Saved: {out_json}  ({len(images_list)} imgs, {len(annotations_list)} anns)")

    print(f"\n[COCO] Done → {dst_root}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Convert OBB → HBB (YOLO + COCO)")
    parser.add_argument("--src",       default="data/obb")
    parser.add_argument("--dst-yolo",  default="data/hbb")
    parser.add_argument("--dst-coco",  default="data/coco")
    parser.add_argument("--names",     nargs="+", default=["string"])
    parser.add_argument("--splits",    nargs="+", default=["train", "val", "test"])
    parser.add_argument("--yolo-only", action="store_true")
    parser.add_argument("--coco-only", action="store_true")
    args = parser.parse_args()

    src  = Path(args.src)
    names = args.names

    if not args.coco_only:
        print("\n=== Converting to YOLO HBB ===")
        convert_to_yolo_hbb(src, Path(args.dst_yolo), args.splits, names)

    if not args.yolo_only:
        print("\n=== Converting to COCO (RF-DETR) ===")
        convert_to_coco(src, Path(args.dst_coco), args.splits, names)


if __name__ == "__main__":
    main()
