"""Run one local image through YOLO11, RT-DETR-L or RF-DETR Large."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "pipe"))


def predict(family, weights, image, confidence, device):
    if family == "rfdetr":
        from rfdetr import RFDETRLarge

        model = RFDETRLarge(pretrain_weights=str(weights), device=device)
        result = model.predict(str(image), threshold=confidence)
        return [{"xyxy": box.tolist(), "confidence": float(score), "class_id": int(label)}
                for box, score, label in zip(result.xyxy, result.confidence, result.class_id)]

    from ultralytics import RTDETR, YOLO

    model = (RTDETR if family == "rtdetr" else YOLO)(str(weights))
    result = model.predict(source=str(image), device=device, imgsz=800, conf=confidence,
                           save=False, verbose=False)[0]
    oriented = result.obb is not None
    boxes = result.obb if oriented else result.boxes
    key = "corners" if oriented else "xyxy"
    coords = boxes.xyxyxyxy if oriented else boxes.xyxy
    return [{key: box.tolist(), "confidence": float(score), "class_id": int(label)}
            for box, score, label in zip(coords, boxes.conf, boxes.cls)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("yolo", "rtdetr", "rfdetr"), required=True)
    parser.add_argument("--weights", type=Path, required=True, help="Trusted local checkpoint")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--device", default="cpu", help="cpu or cuda (select GPU using CUDA_VISIBLE_DEVICES)")
    args = parser.parse_args()
    if not 0 <= args.conf <= 1:
        parser.error("--conf must be in [0,1]")
    if not args.weights.is_file() or not args.image.is_file():
        parser.error("provide local checkpoint and image files")
    print(json.dumps(predict(args.family, args.weights.resolve(), args.image.resolve(),
                             args.conf, args.device)))


if __name__ == "__main__":
    main()
