"""Recompute RT-DETR-L metrics without the additional IoU 0.25 column."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def corrected(weights, split, device, data, output):
    import ultralytics.utils.metrics as M
    from ultralytics.utils.metrics import ap_per_class as orig
    from ultralytics import RTDETR

    cap = {}

    def patched(tp, conf, pred_cls, target_cls, *a, **kw):
        cap.update(tp=tp.copy(), conf=conf.copy(), pred_cls=pred_cls.copy(), target_cls=target_cls.copy())
        return orig(tp, conf, pred_cls, target_cls, *a, **kw)

    M.ap_per_class = patched
    try:
        RTDETR(weights).val(data=str(data), split=split, imgsz=800, batch=16, device=device,
                          verbose=False, plots=False,
                          project=str(output.parent / "_val_tmp"), name=split, exist_ok=True)
    finally:
        M.ap_per_class = orig
    tp = cap["tp"]
    assert tp.shape[1] == 11, f"expected 11 IoU columns (0.25 + 0.50..0.95), got {tp.shape}"
    std = orig(tp[:, 1:], cap["conf"], cap["pred_cls"], cap["target_cls"], plot=False)
    p, r, ap = std[2], std[3], std[5]          # (nc,), (nc,), (nc, 10) at IoU 0.50..0.95
    ap25 = orig(tp[:, :1], cap["conf"], cap["pred_cls"], cap["target_cls"], plot=False)[5]
    return dict(map25=float(ap25[:, 0].mean()), map50=float(ap[:, 0].mean()),
                map75=float(ap[:, 5].mean()), map5095=float(ap.mean()),
                precision=float(p.mean()), recall=float(r.mean()),
                n_gt=int(len(cap["target_cls"])), n_pred=int(len(cap["conf"])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="label=run_dir (uses weights/best.pt)")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--output", type=Path, default=Path("runs/rtdetr/metrics.json"))
    args = ap.parse_args()
    res = json.loads(args.output.read_text()) if args.output.exists() else {}
    for spec in args.run:
        label, run_dir = spec.split("=", 1)
        w = str(Path(run_dir) / "weights" / "best.pt")
        for split in args.splits.split(","):
            m = corrected(w, split, args.device, args.data, args.output)
            m["weights"] = w
            res[f"{label}_{split}"] = m
            print(label, split, json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in m.items() if k != "weights"}), flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
