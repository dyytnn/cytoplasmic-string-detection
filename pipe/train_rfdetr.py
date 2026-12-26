"""RF-DETR Large baseline. Convert OBB labels using pipe/obb2hbb.py --coco-only."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="COCO root with train, valid and test")
    parser.add_argument("--output", type=Path, default=Path("runs/rfdetr"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu", "mps"))
    parser.add_argument("--epochs", type=int, default=150)
    args = parser.parse_args()
    for split in ("train", "valid", "test"):
        labels = args.data / split / "_annotations.coco.json"
        if not labels.is_file():
            parser.error(f"missing COCO annotations: {labels}")

    from rfdetr import RFDETRLarge

    init = {"device": args.device}
    if args.weights:
        init["pretrain_weights"] = str(args.weights.resolve(strict=True))
    model = RFDETRLarge(**init)
    model.train(
        dataset_dir=str(args.data.resolve()),
        output_dir=str(args.output.resolve()),
        epochs=args.epochs,
        batch_size=2,
        grad_accum_steps=8,
        lr=3e-5,
        lr_encoder=5e-5,
        lr_scheduler="cosine",
        lr_min_factor=0.01,
        warmup_epochs=5.0,
        lr_vit_layer_decay=0.75,
        lr_component_decay=0.6,
        drop_path=0.15,
        weight_decay=5e-4,
        use_ema=True,
        ema_decay=0.9995,
        ema_tau=200,
        multi_scale=True,
        expanded_scales=True,
        early_stopping=True,
        early_stopping_patience=25,
        early_stopping_min_delta=0.001,
        early_stopping_use_ema=True,
        num_workers=4,
        checkpoint_interval=10,
        tensorboard=True,
    )


if __name__ == "__main__":
    main()
