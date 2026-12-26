"""YOLO11 baselines and CBAM variants. Use jmlmc_training.py for patient-disjoint runs."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Ultralytics dataset YAML")
    parser.add_argument("--arm", required=True, choices=("hbb", "obb", "hbb-plain", "hbb-cbam", "obb-cbam"))
    parser.add_argument("--weights", help="Override pretrained YOLO11m weights")
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--project", type=Path, default=Path("runs"))
    args = parser.parse_args()

    from ultralytics import YOLO
    from obb_augment import HBBTrainerWithCrop, OBBTrainerWithCropAndRotate

    task = "obb" if args.arm.startswith("obb") else "detect"
    weights = args.weights or ("yolo11m-obb.pt" if task == "obb" else "yolo11m.pt")
    project = str(args.project.resolve() / ("obb" if task == "obb" else "hbb"))
    data = str(args.data.resolve(strict=True))
    common = dict(epochs=args.epochs, device=args.device, project=project)
    if args.arm == "obb-cbam":
        from cbam_yolo import train_cbam
        train_cbam(
            yaml_path=str(Path(__file__).with_name("yolo11m-obb-cbam.yaml")),
            pretrained_path=weights, data_yaml=data, name=f"yolo11m_cbam_s{args.seed}",
            seed=args.seed, **common,
            imgsz=800,
            batch=8,
            workers=4,
            close_mosaic=50,
            flipud=0.0,

            optimizer="AdamW",
            lr0=0.001,
            lrf=0.01,
            weight_decay=5e-4,
            warmup_epochs=3.0,
            degrees=10.0,
            scale=0.3,
            shear=2.0,
            patience=50,
        )
        return

    if args.arm == "hbb-cbam":
        from cbam_yolo import transfer_weights
        model = YOLO(str(Path(__file__).with_name("yolo11m-hbb-cbam.yaml")), task=task)
        transfer_weights(model, weights, verbose=True)
    else:
        model = YOLO(weights, task=task)
    if args.arm == "hbb-plain":
        options = dict(
            imgsz=800,
            batch=8,
            workers=4,
            mosaic=0.0,
            close_mosaic=50,
            flipud=0.5,
            fliplr=0.5,
            hsv_h=0.015,
            hsv_s=0.7,
            hsv_v=0.4,
            lr0=0.01,
            lrf=0.01,
            weight_decay=5e-4,
            warmup_epochs=3.0,
            patience=50,
            save=True,
            plots=True,
        )
    else:
        options = dict(
            trainer=OBBTrainerWithCropAndRotate if task == "obb" else HBBTrainerWithCrop,
            imgsz=800,
            batch=8,
            workers=4,

            mosaic=0.0,
            close_mosaic=50,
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
            lr0=0.001,
            lrf=0.01,
            weight_decay=5e-4,
            warmup_epochs=3.0,
            patience=50,
            save=True,
            plots=True,

        )
    name = f"yolo11m_{args.arm}_s{args.seed}"
    if args.seed == 0 and args.arm in ("hbb", "obb"):
        name = f"yolo11m_baseline_{args.arm}_v1"
    model.train(data=data, task=task, seed=args.seed, name=name,
                **common, **options)


if __name__ == "__main__":
    main()
