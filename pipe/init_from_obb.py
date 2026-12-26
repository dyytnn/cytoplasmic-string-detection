"""Initialize a horizontal detector with compatible oriented checkpoint tensors."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def build_init_checkpoint(obb_weights: str, out_path: str,
                           base_arch: str = "runs/hbb/yolo11m_baseline_hbb_v1/weights/best.pt"):
    # NOTE: base_arch must be an nc=1 (single-class "string") detect checkpoint,
    # purely as an architecture SCAFFOLD -- every one of its 649 tensors gets
    # overwritten by the OBB checkpoint below (100% replacement, verified),
    # so its own trained weights never actually survive into the output.
    # Using stock COCO "yolo11m.pt" (nc=80) here is WRONG: the cv3 (cls)
    # output layer shape differs (80 vs 1 classes) and load_state_dict will
    # silently keep the mismatched-shape COCO weights for that layer.
    from ultralytics import YOLO

    obb_model = YOLO(obb_weights)
    hbb_model = YOLO(base_arch)  # detect-task architecture (random/COCO init as scaffold)

    obb_sd = obb_model.model.state_dict()
    hbb_sd = hbb_model.model.state_dict()

    matched, shape_mismatch, missing_in_obb = [], [], []
    for k, v in hbb_sd.items():
        if k not in obb_sd:
            missing_in_obb.append(k)
        elif obb_sd[k].shape != v.shape:
            shape_mismatch.append((k, tuple(v.shape), tuple(obb_sd[k].shape)))
        else:
            matched.append(k)

    print(f"HBB detect model tensors total : {len(hbb_sd)}")
    print(f"  matched (loaded from OBB)     : {len(matched)}")
    print(f"  shape mismatch (kept HBB init): {len(shape_mismatch)}")
    print(f"  missing in OBB (kept HBB init): {len(missing_in_obb)}")
    if shape_mismatch:
        print("  [WARN] shape mismatches (unexpected -- check architecture versions):")
        for k, hs, os_ in shape_mismatch[:10]:
            print(f"    {k}: hbb={hs} obb={os_}")

    new_sd = dict(hbb_sd)
    for k in matched:
        new_sd[k] = obb_sd[k].clone()

    missing, unexpected = hbb_model.model.load_state_dict(new_sd, strict=False)
    assert not missing, f"unexpected missing keys after transplant: {missing}"

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    hbb_model.save(out_path)
    print(f"\nSaved initialized HBB checkpoint -> {out_path}")
    print(f"  (train with --overrides freeze=23 for the frozen-backbone arm, "
          f"omit freeze for the fine-tune-all arm)")

    return {"n_matched": len(matched), "n_shape_mismatch": len(shape_mismatch),
            "n_missing_in_obb": len(missing_in_obb)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--obb-weights", default="runs/obb/yolo11m_baseline_obb_v1/weights/best.pt")
    ap.add_argument("--out", default="runs/p1/init_checkpoints/hbb_from_obb_init.pt")
    ap.add_argument("--base-arch",
                    default="runs/hbb/yolo11m_baseline_hbb_v1/weights/best.pt")
    args = ap.parse_args()
    stats = build_init_checkpoint(args.obb_weights, args.out, args.base_arch)
    assert stats["n_matched"] == 649, (
        f"expected 649 matched tensors (verified 2026-09-05), got {stats['n_matched']} -- "
        "architecture may have changed; re-verify before using this checkpoint for Phase 1."
    )


if __name__ == "__main__":
    main()
