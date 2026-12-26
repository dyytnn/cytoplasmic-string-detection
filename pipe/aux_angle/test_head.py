"""Synthetic auxiliary angle tests."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch
from head import DetectAux, build_smoke_test_input


def test_forward_shapes_and_ang_side_channel():
    ch = (64, 128, 256)
    sizes = (20, 10, 5)
    nc = 1
    head = DetectAux(nc=nc, ch=ch)
    head.train()
    x = build_smoke_test_input(ch=ch, sizes=sizes)
    preds = head(x)  # training mode -> dict {"boxes","scores","feats","ang"}
    assert isinstance(preds, dict), type(preds)
    for key in ("boxes", "scores", "feats", "ang"):
        assert key in preds, f"missing key {key}"

    n_total = sum(s * s for s in sizes)
    assert preds["boxes"].shape == (2, 4 * head.reg_max, n_total), preds["boxes"].shape
    assert preds["scores"].shape == (2, nc, n_total), preds["scores"].shape
    assert preds["ang"].shape == (2, 2, n_total), preds["ang"].shape

    ang = head._last_ang_preds
    assert ang is not None and ang.shape == (2, 2, n_total)
    print("[PASS] test_forward_shapes_and_ang_side_channel")


def test_ang_branch_receives_gradient():
    ch = (64, 128, 256)
    head = DetectAux(nc=1, ch=ch)
    head.train()
    x = build_smoke_test_input(ch=ch)
    preds = head(x)
    loss = preds["ang"].sum()
    loss.backward()
    grad_norms = [p.grad.abs().sum().item() for p in head.cv_ang.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and all(g >= 0 for g in grad_norms)
    assert sum(grad_norms) > 0, "cv_ang got zero gradient -- branch is disconnected from the graph"
    print("[PASS] test_ang_branch_receives_gradient")


def test_inference_mode_unaffected():
    """At eval(), forward() must still behave like a plain Detect (returns
    (y, preds) tuple, not the training-mode list) -- ang branch stays a
    silent side effect."""
    ch = (64, 128, 256)
    head = DetectAux(nc=1, ch=ch)
    head.stride = torch.tensor([8.0, 16.0, 32.0])
    head.eval()
    x = build_smoke_test_input(ch=ch)
    out = head(x)
    assert isinstance(out, tuple) and len(out) == 2, type(out)
    y, preds = out
    assert "ang" in preds  # injected, but Detect._inference (y) never reads it
    print("[PASS] test_inference_mode_unaffected")


if __name__ == "__main__":
    test_forward_shapes_and_ang_side_channel()
    test_ang_branch_receives_gradient()
    test_inference_mode_unaffected()
    print("\nALL TESTS PASSED")
