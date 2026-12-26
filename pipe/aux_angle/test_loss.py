"""Synthetic auxiliary angle tests."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
from loss import AuxAngleLoss


def _make_loss_obj():
    """AuxAngleLoss.__init__ is v8DetectionLoss's (needs model.args/model[-1]/
    stride etc) -- we only test _angle_loss, which needs none of that, so
    construct the object via __new__ to skip __init__ entirely."""
    obj = AuxAngleLoss.__new__(AuxAngleLoss)
    obj.device = torch.device("cpu")
    obj.ang_weight = 1.0
    return obj


def test_angle_loss_zero_when_pred_matches_gt():
    loss_obj = _make_loss_obj()
    B, N = 2, 5
    fg_mask = torch.zeros(B, N, dtype=torch.bool)
    fg_mask[0, 1] = True
    fg_mask[1, 3] = True
    target_gt_idx = torch.zeros(B, N, dtype=torch.long)
    target_gt_idx[0, 1] = 0
    target_gt_idx[1, 3] = 0

    theta0, theta1 = 30.0, 150.0  # degrees, mod 180
    batch = {
        "batch_idx": torch.tensor([0, 1], dtype=torch.float32),
        "theta": torch.deg2rad(torch.tensor([theta0, theta1], dtype=torch.float32)),
    }

    ang_preds = torch.zeros(B, 2, N)
    for b, a, theta in [(0, 1, theta0), (1, 3, theta1)]:
        r = math.radians(theta)
        ang_preds[b, 0, a] = math.sin(2 * r) * 5.0  # scaled -- normalize() should handle it
        ang_preds[b, 1, a] = math.cos(2 * r) * 5.0

    loss = loss_obj._angle_loss(ang_preds, batch, fg_mask, target_gt_idx)
    assert loss.item() < 1e-5, f"expected ~0 loss for exact match, got {loss.item()}"
    print("[PASS] test_angle_loss_zero_when_pred_matches_gt")


def test_angle_loss_max_when_pred_orthogonal():
    """Predicted angle off by 45 deg (in the doubled-angle space, i.e. a
    genuine 90-deg physical error) -> cos_sim = 0 -> loss = 1.0."""
    loss_obj = _make_loss_obj()
    B, N = 1, 3
    fg_mask = torch.zeros(B, N, dtype=torch.bool)
    fg_mask[0, 0] = True
    target_gt_idx = torch.zeros(B, N, dtype=torch.long)

    batch = {"batch_idx": torch.tensor([0.0]), "theta": torch.tensor([0.0])}
    ang_preds = torch.zeros(B, 2, N)
    # gt theta=0 -> gt_sc = (sin0, cos0) = (0, 1). Pick pred_sc orthogonal: (1, 0).
    ang_preds[0, 0, 0] = 1.0
    ang_preds[0, 1, 0] = 0.0

    loss = loss_obj._angle_loss(ang_preds, batch, fg_mask, target_gt_idx)
    assert abs(loss.item() - 1.0) < 1e-5, f"expected ~1.0, got {loss.item()}"
    print("[PASS] test_angle_loss_max_when_pred_orthogonal")


def test_angle_loss_gradient_flows():
    loss_obj = _make_loss_obj()
    B, N = 1, 4
    fg_mask = torch.zeros(B, N, dtype=torch.bool)
    fg_mask[0, 2] = True
    target_gt_idx = torch.zeros(B, N, dtype=torch.long)
    batch = {"batch_idx": torch.tensor([0.0]), "theta": torch.tensor([math.pi / 4])}

    ang_preds = torch.randn(B, 2, N, requires_grad=True)
    loss = loss_obj._angle_loss(ang_preds, batch, fg_mask, target_gt_idx)
    loss.backward()
    assert ang_preds.grad is not None
    assert ang_preds.grad[0, :, 2].abs().sum() > 0, "no gradient at the matched anchor"
    assert ang_preds.grad[0, :, 0].abs().sum() == 0, "gradient leaked to a non-matched anchor"
    print("[PASS] test_angle_loss_gradient_flows")


def test_multi_gt_per_image_indexing():
    """2 GT instances in the same image, matched anchors must pick up the
    RIGHT theta via target_gt_idx, not always index 0."""
    loss_obj = _make_loss_obj()
    B, N = 1, 4
    fg_mask = torch.zeros(B, N, dtype=torch.bool)
    fg_mask[0, 0] = True
    fg_mask[0, 3] = True
    target_gt_idx = torch.zeros(B, N, dtype=torch.long)
    target_gt_idx[0, 0] = 0
    target_gt_idx[0, 3] = 1  # second GT instance in this image

    theta_a, theta_b = 10.0, 100.0
    batch = {"batch_idx": torch.tensor([0.0, 0.0]), "theta": torch.deg2rad(torch.tensor([theta_a, theta_b]))}

    ang_preds = torch.zeros(B, 2, N)
    for a, theta in [(0, theta_a), (3, theta_b)]:
        r = math.radians(theta)
        ang_preds[0, 0, a] = math.sin(2 * r)
        ang_preds[0, 1, a] = math.cos(2 * r)

    loss = loss_obj._angle_loss(ang_preds, batch, fg_mask, target_gt_idx)
    assert loss.item() < 1e-5, f"expected ~0, got {loss.item()} -- likely wrong gt_idx indexing"
    print("[PASS] test_multi_gt_per_image_indexing")


if __name__ == "__main__":
    test_angle_loss_zero_when_pred_matches_gt()
    test_angle_loss_max_when_pred_orthogonal()
    test_angle_loss_gradient_flows()
    test_multi_gt_per_image_indexing()
    print("\nALL TESTS PASSED")
