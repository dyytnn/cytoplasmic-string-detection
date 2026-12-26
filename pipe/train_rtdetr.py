"""RT-DETR-L horizontal detection, shared recipe across seeds."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="HBB dataset YAML")
    parser.add_argument("--weights", default="rtdetr-l.pt")
    parser.add_argument("--device", default="0")
    parser.add_argument("--project", type=Path, default=Path("runs/rtdetr"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()

    from ultralytics import RTDETR

    model = RTDETR(args.weights)
    model.train(
        data=str(args.data.resolve(strict=True)), task="detect",
        device=args.device, seed=args.seed, deterministic=True,
        project=str(args.project.resolve()), name=f"rtdetr_l_hbb_s{args.seed}",
        epochs=args.epochs,
        imgsz=800,
        batch=4,
        workers=4,
        mosaic=0.0,
        flipud=0.0,
        fliplr=0.5,
        degrees=10.0,
        scale=0.3,
        shear=2.0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        auto_augment="randaugment",
        erasing=0.4,
        optimizer="AdamW",
        lr0=1e-4,
        lrf=0.01,
        weight_decay=1e-4,
        warmup_epochs=5.0,
        patience=30,
        save=True,
        plots=True,
    )


if __name__ == "__main__":
    main()
