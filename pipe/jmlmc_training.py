"""Train JMLMC controls with one polygon dataset and common P1 validation."""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from copy import copy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
if os.environ.get("JMLMC_ULTRALYTICS"):
    sys.path.insert(0, os.environ["JMLMC_ULTRALYTICS"])

import numpy as np
import torch
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.models.yolo.obb.train import OBBTrainer
from ultralytics.models.yolo.obb.val import OBBValidator
from ultralytics.utils import nms, ops
from ultralytics.utils.instance import Instances
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.torch_utils import unwrap_model

from aux_angle.trainer import HBBAuxTrainer
from obb_augment import RandomResizedCropOBB
from common_protocol import IOUV
from revision_manifest import load_manifest, sha256_file
from revision_protocol import confidence_match, cohort_metadata


class PolygonTargets:
    def __init__(self, auxiliary, validation):
        self.auxiliary = auxiliary
        self.validation = validation

    def __call__(self, labels):
        instances = labels["instances"]
        h, w = labels["img"].shape[:2]
        instances.denormalize(w, h)
        instances.convert_bbox("xyxy")
        points = instances.segments
        low, high = points.min(axis=1), points.max(axis=1)
        boxes = np.column_stack((low, high))
        instances.update(bboxes=boxes)
        if self.auxiliary:
            rb = ops.xyxyxyxy2xywhr(points) if len(points) else np.empty((0, 5))
            labels["theta"] = torch.from_numpy(rb[:, 4].astype(np.float32))
        if self.validation:
            labels["p1_boxes"] = torch.from_numpy(boxes.copy())
        return labels


class RevisionDataset(YOLODataset):
    def __init__(self, *, frames, auxiliary=False, **kwargs):
        self.frames = frames
        self.auxiliary = auxiliary
        super().__init__(**kwargs)

    def get_labels(self):
        labels = []
        for filename in self.im_files:
            frame = self.frames[filename]
            segments = frame.polygons.astype(np.float32)
            low, high = segments.min(axis=1), segments.max(axis=1)
            labels.append({"im_file": filename, "cls": np.zeros((len(segments), 1), np.float32),
                           "bboxes": np.column_stack((low, high)), "segments": list(segments),
                           "normalized": True, "bbox_format": "xyxy"})
        return labels

    def update_labels_info(self, label):
        # All variants carry the same 100 perimeter points through the transforms.
        segments = label.pop("segments")
        rings = (np.stack(ops.resample_segments(segments, n=100))
                 if segments else np.empty((0, 100, 2), dtype=np.float32))
        label["instances"] = Instances(label.pop("bboxes"), rings,
                                       bbox_format=label.pop("bbox_format"),
                                       normalized=label.pop("normalized"))
        return label

    def build_transforms(self, hyp=None):
        transforms = super().build_transforms(hyp)
        if self.augment:
            transforms.transforms.insert(0, RandomResizedCropOBB(self.imgsz))
        transforms.transforms.insert(-1, PolygonTargets(self.auxiliary, not self.augment))
        return transforms

    @staticmethod
    def collate_fn(batch):
        extra = {key: torch.cat([row.pop(key) for row in batch])
                 for key in ("theta", "p1_boxes") if key in batch[0]}
        return {**YOLODataset.collate_fn(batch), **extra}


class P1Validation:
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.iouv = torch.as_tensor(IOUV, dtype=torch.float32)
        self.niou = len(IOUV)

    def _prepare_batch(self, si, batch):
        prepared = super()._prepare_batch(si, batch)
        prepared["p1_boxes"] = batch["p1_boxes"][batch["batch_idx"] == si].to(self.device)
        return prepared

    def postprocess(self, preds):
        oriented = self.args.task == "obb"
        outputs = nms.non_max_suppression(
            preds, self.args.conf, self.args.iou, nc=self.nc if oriented else 0,
            multi_label=True, max_det=self.args.max_det, end2end=self.end2end,
            rotated=oriented, max_time_img=3600,
        )
        return [{"bboxes": torch.cat((x[:, :4], x[:, 6:]), dim=1) if oriented else x[:, :4],
                 "conf": x[:, 4], "cls": x[:, 5]} for x in outputs]

    def _process_batch(self, preds, batch):
        boxes = preds["bboxes"]
        if boxes.shape[1] == 5:
            corners = ops.xywhr2xyxyxyxy(boxes)
            boxes = torch.cat((corners.amin(dim=1), corners.amax(dim=1)), dim=1)
        if not len(boxes) or not len(batch["p1_boxes"]):
            return {"tp": np.zeros((len(boxes), len(IOUV)), dtype=bool)}
        iou = box_iou(batch["p1_boxes"], boxes).cpu().numpy()
        return {"tp": confidence_match(iou, preds["conf"].cpu().numpy())}


class P1HBBValidator(P1Validation, DetectionValidator):
    pass


class P1OBBValidator(P1Validation, OBBValidator):
    pass


class RevisionTrainer:
    auxiliary = False

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights=None, verbose=verbose)
        if weights is None:
            raise ValueError("a shared or parent checkpoint must be provided")
        source = weights.model[:-1].float()
        target = model.model[:-1]
        target.load_state_dict(source.state_dict(), strict=True)
        return model

    def build_dataset(self, img_path, mode="train", batch=None):
        return RevisionDataset(
            frames=self.manifest, auxiliary=self.auxiliary, img_path=img_path,
            imgsz=self.args.imgsz, batch_size=batch, augment=mode == "train",
            hyp=self.args, rect=False, cache=False, task=self.args.task, data=self.data,
            stride=max(int(unwrap_model(self.model).stride.max()), 32),
        )

    def get_validator(self):
        oriented = self.args.task == "obb"
        self.loss_names = ("box_loss", "cls_loss", "dfl_loss")
        if oriented or self.auxiliary:
            self.loss_names += ("angle_loss",)
        cls = P1OBBValidator if oriented else P1HBBValidator
        return cls(self.test_loader, save_dir=self.save_dir, args=copy(self.args),
                   _callbacks=self.callbacks)

    def final_eval(self):
        # The native standalone validator cannot reconstruct manifest-backed targets.
        # Epoch validation has already selected and saved best.pt with full metadata.
        if not self.best.is_file():
            raise RuntimeError("training did not produce a P1-selected checkpoint")


class HBBRevisionTrainer(RevisionTrainer, DetectionTrainer):
    pass


class OBBRevisionTrainer(RevisionTrainer, OBBTrainer):
    pass


class AuxRevisionTrainer(RevisionTrainer, HBBAuxTrainer):
    auxiliary = True


def run(args):
    args.output = args.output.resolve()
    marker = args.output.parent / "defer_new_training"
    if marker.is_file():
        raise SystemExit(f"New training disabled for this queue: {marker.read_text().strip()}")
    args.weights = args.weights.resolve(strict=True)
    frames = load_manifest(args.frames, args.groups, train_val_only=args.train_val_only)
    relevant = [f for f in frames if f.split in {"train", "val"}]
    pending = sum(f.pending_review for f in relevant)
    if pending and not args.smoke:
        raise ValueError(f"{pending} train/val labels await reconciliation with the final manifest")

    from ultralytics import YOLO, __version__ as ultralytics_version

    manifest = {}
    args.output.mkdir(parents=True, exist_ok=False)
    lists = {}
    for split in ("train", "val"):
        subset = [f for f in relevant if f.split == split]
        if args.smoke:
            subset = ([f for f in subset if len(f.polygons)][:12]
                      + [f for f in subset if not len(f.polygons)][:4])
        paths = [str(f.image) for f in subset]
        manifest.update(zip(paths, subset))
        path = args.output / f"{split}.txt"
        path.write_text("\n".join(paths) + "\n")
        lists[split] = str(path)
    config = args.output / "dataset.yaml"
    config.write_text(json.dumps({"path": str(args.output), **lists, "names": ["CS"]}))

    source = YOLO(str(args.weights))
    oriented = args.arm == "obb"
    trainer_cls = {"hbb": HBBRevisionTrainer, "obb": OBBRevisionTrainer,
                   "aux": AuxRevisionTrainer}[args.arm]
    if args.arm == "aux":
        os.environ["AUX_ANG_WEIGHT"] = str(args.angle_weight)
    task = "obb" if oriented else "detect"
    model = YOLO("yolo11m-obb.yaml" if oriented else "yolo11m.yaml")
    options = {
        "model": model.cfg, "data": str(config), "task": task, "device": args.device,
        "project": str(args.output), "name": "train", "exist_ok": True,
        "epochs": 1 if args.smoke else args.epochs, "seed": args.seed,
        "imgsz": 800, "batch": args.batch, "workers": args.workers,
        "optimizer": "AdamW", "lr0": 0.001, "weight_decay": 0.0005,
        "deterministic": True, "patience": 0, "amp": False,
        "mosaic": 0.0, "mixup": 0.0, "cutmix": 0.0, "copy_paste": 0.0,
        "close_mosaic": 0, "perspective": 0.0, "degrees": args.degrees,
        "shear": 2.0, "scale": 0.3, "translate": 0.1, "fliplr": 0.5,
        "plots": False, "val": True, "save": True, "iou": 0.7, "conf": 0.001,
        "freeze": 23 if args.freeze else None,
    }
    trainer = trainer_cls(overrides=options)
    trainer.manifest = manifest
    trainer.model = trainer.get_model(cfg=model.model.yaml, weights=source.model)
    head_index = trainer.model.model[-1].i
    if head_index != 23:
        raise ValueError(f"unexpected prediction-head index: {head_index}")
    del source, model
    evidence = {**cohort_metadata(args.frames, args.groups, "train+val", relevant),
                "initial_weights_sha256": sha256_file(args.weights),
                "smoke": args.smoke, "pending_review_in_manifest": pending,
                "arm": args.arm, "angle_weight": args.angle_weight, "options": options,
                "environment": {"machine": platform.machine(), "torch": torch.__version__,
                                "cuda": torch.version.cuda, "ultralytics": ultralytics_version,
                                "gpu": (torch.cuda.get_device_name(trainer.device)
                                        if trainer.device.type == "cuda" else None)},
                "validation_metric": "P1 mAP50:95"}
    (args.output / "provenance.json").write_text(json.dumps(evidence, indent=2))
    trainer.train()
    expected_epochs = options["epochs"]
    if trainer.batch_size != args.batch or trainer.epoch + 1 != expected_epochs:
        raise RuntimeError("train stopped before the matched budget or the batch size changed")
    (args.output / "complete.json").write_text(json.dumps({
        "best_checkpoint_sha256": sha256_file(trainer.best),
        "validation_fitness": float(trainer.best_fitness),
        "epochs": trainer.epoch + 1,
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--groups", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--arm", choices=("hbb", "obb", "aux"), required=True)
    parser.add_argument("--angle-weight", type=float, choices=(0.0, 1.0), default=1.0)
    parser.add_argument("--degrees", type=float, choices=(0.0, 10.0), required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-val-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
