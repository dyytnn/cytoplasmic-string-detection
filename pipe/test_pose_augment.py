"""
test_pose_augment.py — CPU-only sanity test for RandomResizedCropPose,
using a synthetic `labels` dict (no dataset/GPU needed).

Run: python pipe/test_pose_augment.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from ultralytics.utils.instance import Instances

from pose_augment import RandomResizedCropPose


def _make_labels(img_hw=(800, 800), box_xywh_norm=(0.5, 0.5, 0.1, 0.4),
                  kpt_xy_norm=((0.5, 0.32), (0.5, 0.68))):
    img = np.zeros((*img_hw, 3), dtype=np.uint8)
    bboxes = np.array([box_xywh_norm], dtype=np.float32)
    kpts = np.array([[[kpt_xy_norm[0][0], kpt_xy_norm[0][1], 2.0],
                       [kpt_xy_norm[1][0], kpt_xy_norm[1][1], 2.0]]], dtype=np.float32)
    instances = Instances(bboxes=bboxes, segments=np.zeros((1, 0, 2), dtype=np.float32),
                           keypoints=kpts, bbox_format="xywh", normalized=True)
    return {"img": img, "cls": np.array([[0.0]]), "instances": instances}


def test_identity_crop_keeps_box_and_keypoints_consistent():
    """p=0 crop test surrogate: use a crop that spans the WHOLE image
    (scale~1.0, forced) and check box/keypoints map back to ~same values."""
    labels = _make_labels()
    aug = RandomResizedCropPose(size=800, scale=(0.999, 1.0), ratio=(1.0, 1.0), min_visibility=0.1, p=1.0)
    # Force a deterministic near-full crop by monkeypatching _sample_crop
    aug._sample_crop = lambda h, w: (0, 0, h, w)
    out = aug(labels)
    inst = out["instances"]
    assert len(inst) == 1
    box = inst.bboxes[0]
    assert np.allclose(box, [0.5, 0.5, 0.1, 0.4], atol=1e-4), box
    kpt = inst.keypoints[0]
    assert np.allclose(kpt[:, :2], [[0.5, 0.32], [0.5, 0.68]], atol=1e-4), kpt
    assert (kpt[:, 2] == 2.0).all()
    print("[PASS] test_identity_crop_keeps_box_and_keypoints_consistent")


def test_keypoint_cropped_out_gets_zero_visibility():
    """Crop only the TOP half of the image -- the bottom keypoint (y=0.68)
    should fall outside and get visibility zeroed, box should still
    survive if intersection/orig_area >= min_visibility."""
    labels = _make_labels(box_xywh_norm=(0.5, 0.3, 0.1, 0.2),  # box fully in top half
                          kpt_xy_norm=((0.5, 0.25), (0.5, 0.75)))  # 2nd kpt outside the box AND outside crop
    aug = RandomResizedCropPose(size=800, scale=(0.999, 1.0), ratio=(1.0, 1.0), min_visibility=0.1, p=1.0)
    aug._sample_crop = lambda h, w: (0, 0, h // 2, w)  # crop = top half only
    out = aug(labels)
    inst = out["instances"]
    assert len(inst) == 1, "box should survive (fully inside top-half crop)"
    kpt = inst.keypoints[0]
    assert kpt[0, 2] == 2.0, "first keypoint (inside crop) should stay visible"
    assert kpt[1, 2] == 0.0, "second keypoint (outside crop) should be zeroed"
    print("[PASS] test_keypoint_cropped_out_gets_zero_visibility")


def test_box_dropped_when_mostly_outside_crop():
    labels = _make_labels(box_xywh_norm=(0.9, 0.9, 0.1, 0.1))  # box near bottom-right corner
    aug = RandomResizedCropPose(size=800, scale=(0.999, 1.0), ratio=(1.0, 1.0), min_visibility=0.5, p=1.0)
    aug._sample_crop = lambda h, w: (0, 0, h // 2, w // 2)  # crop = top-left quadrant only
    out = aug(labels)
    inst = out["instances"]
    assert len(inst) == 0, "box entirely outside crop should be dropped"
    print("[PASS] test_box_dropped_when_mostly_outside_crop")


def test_p_zero_is_noop():
    labels = _make_labels()
    aug = RandomResizedCropPose(size=800, p=0.0)
    out = aug(labels)
    assert out is labels
    inst = out["instances"]
    assert np.allclose(inst.bboxes[0], [0.5, 0.5, 0.1, 0.4])
    print("[PASS] test_p_zero_is_noop")


if __name__ == "__main__":
    test_identity_crop_keeps_box_and_keypoints_consistent()
    test_keypoint_cropped_out_gets_zero_visibility()
    test_box_dropped_when_mostly_outside_crop()
    test_p_zero_is_noop()
    print("\nALL TESTS PASSED")
