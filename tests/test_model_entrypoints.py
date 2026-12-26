"""CPU smoke tests with synthetic data; no weights or external downloads."""
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipe"))

from obb2hbb import convert_to_coco, convert_to_yolo_hbb
from pipe import train_rfdetr, train_rtdetr, train_yolo
from predict import predict


@pytest.mark.parametrize("family", ["revision", "matrix", "yolo", "rtdetr", "rfdetr"])
def test_cli(family):
    subprocess.run([sys.executable, str(ROOT / "train.py"), family, "--help"],
                   check=True, capture_output=True)


@pytest.mark.parametrize("family,arm,task", [
    ("yolo", "hbb", "detect"), ("yolo", "obb", "obb"), ("rtdetr", None, "detect"),
])
def test_ultralytics_training(monkeypatch, tmp_path, family, arm, task):
    import ultralytics

    dataset = tmp_path / "data.yaml"
    dataset.touch()
    factory = Mock()
    monkeypatch.setattr(ultralytics, "RTDETR" if family == "rtdetr" else "YOLO", factory)
    argv = ["train", "--data", str(dataset), "--seed", "2", "--device", "cpu"]
    monkeypatch.setattr(sys, "argv", argv + (["--arm", arm] if arm else []))
    (train_rtdetr if family == "rtdetr" else train_yolo).main()
    cfg = factory.return_value.train.call_args.kwargs
    assert (cfg["task"], cfg["seed"], cfg["device"]) == (task, 2, "cpu")
    assert cfg["epochs"] == (150 if family == "rtdetr" else 250)


def test_coco_and_rfdetr_launcher(tmp_path, monkeypatch):
    source = tmp_path / "obb"
    coco = tmp_path / "coco"
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (source / kind / split).mkdir(parents=True)
        cv2.imwrite(str(source / "images" / split / "fixture.png"), np.zeros((40, 80, 3), np.uint8))
        (source / "labels" / split / "fixture.txt").write_text(
            "0 0.25 0.25 0.75 0.25 0.75 0.75 0.25 0.75\n")
    convert_to_coco(source, coco)
    convert_to_yolo_hbb(source, tmp_path / "hbb")
    for split in ("train", "valid", "test"):
        doc = json.loads((coco / split / "_annotations.coco.json").read_text())
        assert doc["annotations"][0]["bbox"] == [20, 10, 40, 20]
        assert doc["categories"][0]["supercategory"] != "none"
    assert (tmp_path / "hbb/labels/train/fixture.txt").read_text().split() == [
        "0", "0.500000", "0.500000", "0.500000", "0.500000"]
    factory = Mock()
    monkeypatch.setitem(sys.modules, "rfdetr", SimpleNamespace(RFDETRLarge=factory))
    monkeypatch.setattr(sys, "argv", ["train", "--data", str(coco), "--device", "cpu"])
    train_rfdetr.main()
    factory.assert_called_once_with(device="cpu")
    cfg = factory.return_value.train.call_args.kwargs
    assert cfg["dataset_dir"] == str(coco) and cfg["epochs"] == 150
    factory.return_value.predict.return_value = SimpleNamespace(
        xyxy=np.array([[20, 10, 60, 30]]), confidence=np.array([0.8]), class_id=np.array([0]))
    assert predict("rfdetr", Path("fixture.pth"), Path("fixture.png"), 0.25, "cpu")[0]["xyxy"] == [20, 10, 60, 30]
