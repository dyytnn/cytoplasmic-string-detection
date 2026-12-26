"""Synthetic auxiliary angle tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
from types import SimpleNamespace

from trainer import HBBAuxDetectionModel, _swap_head_for_aux
from loss import AuxAngleLoss


def _build_model():
    model = HBBAuxDetectionModel("yolo11m.yaml", nc=1, ch=3, verbose=False)
    model = _swap_head_for_aux(model)
    # DetectionModel normally gets `.args` assigned by the Trainer before loss init;
    # replicate the minimal hyp fields v8DetectionLoss/AuxAngleLoss actually read.
    model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5, ang_weight=1.0)
    return model


def test_head_swap_shapes_correct():
    model = _build_model()
    head = model.model[-1]
    assert head.__class__.__name__ == "DetectAux"
    assert hasattr(head, "cv_ang")
    assert head.nc == 1
    print("[PASS] test_head_swap_shapes_correct")


def test_forward_pass_train_mode():
    model = _build_model()
    model.train()
    x = torch.randn(1, 3, 640, 640)
    preds = model(x)
    assert isinstance(preds, dict), type(preds)
    for k in ("boxes", "scores", "feats", "ang"):
        assert k in preds, f"missing {k} in preds"
    print("[PASS] test_forward_pass_train_mode  (preds keys:", list(preds.keys()), ")")


def test_criterion_is_aux_angle_loss():
    model = _build_model()
    crit = model.init_criterion()
    assert isinstance(crit, AuxAngleLoss)
    print("[PASS] test_criterion_is_aux_angle_loss")


def test_end_to_end_loss_and_backward():
    """Real model, real AuxAngleLoss, synthetic batch -- verifies the full
    preds['ang'] -> fg_mask/target_gt_idx -> theta gather -> loss ->
    backward chain actually runs without shape errors."""
    model = _build_model()
    model.train()
    crit = model.init_criterion()

    x = torch.randn(2, 3, 640, 640)
    preds = model(x)

    # Synthetic batch: 2 images, 1 GT box each, with a theta label.
    batch = {
        "batch_idx": torch.tensor([0.0, 1.0]),
        "cls": torch.tensor([[0.0], [0.0]]),
        "bboxes": torch.tensor([[0.5, 0.5, 0.2, 0.4], [0.3, 0.6, 0.15, 0.3]]),  # xywh normalized
        "theta": torch.tensor([0.3, -0.5]),  # radians, arbitrary
        "img": x,
    }
    loss, loss_items = crit(preds, batch)
    assert torch.isfinite(loss).all(), loss
    assert loss.numel() == 4, f"expected 4 loss components (box,cls,dfl,ang), got {loss.numel()}"
    loss.sum().backward()
    ang_grad = sum(p.grad.abs().sum().item() for p in model.model[-1].cv_ang.parameters() if p.grad is not None)
    assert ang_grad > 0, "no gradient reached cv_ang -- angle loss not wired into backward correctly"
    print(f"[PASS] test_end_to_end_loss_and_backward  (loss={loss.tolist()}, ang_grad_sum={ang_grad:.4f})")


if __name__ == "__main__":
    test_head_swap_shapes_correct()
    test_forward_pass_train_mode()
    test_criterion_is_aux_angle_loss()
    test_end_to_end_loss_and_backward()
    print("\nALL TESTS PASSED")
