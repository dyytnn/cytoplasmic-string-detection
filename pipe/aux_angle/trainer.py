"""Train a horizontal detector with an auxiliary orientation objective."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from ultralytics.models.yolo.detect.train import DetectionTrainer
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import RANK

sys.path.insert(0, str(Path(__file__).parent))
from head import DetectAux  # noqa: E402
from loss import AuxAngleLoss  # noqa: E402

sys.path.insert(0, str(next(p for p in Path(__file__).resolve().parents if (p / "pipe").is_dir()) / "pipe"))
from aux_angle.dataset import build_hbb_aux_dataset  # noqa: E402


def _swap_head_for_aux(model: DetectionModel, ang_hidden_ratio: float = 0.25) -> DetectionModel:
    """Replace model.model[-1] (plain Detect) with a DetectAux carrying
    the same weights (for matching-shape tensors) and module metadata."""
    old_head = model.model[-1]
    # Infer per-layer input channel counts from the OLD head's own cv2 stems (Conv(x, c2, 3) -> in_channels = x)
    in_ch = tuple(seq[0].conv.in_channels for seq in old_head.cv2)

    new_head = DetectAux(nc=old_head.nc, reg_max=old_head.reg_max, end2end=getattr(old_head, "end2end", False),
                          ch=in_ch, ang_hidden_ratio=ang_hidden_ratio)

    old_sd = old_head.state_dict()
    new_sd = new_head.state_dict()
    matched = {k: v for k, v in old_sd.items() if k in new_sd and new_sd[k].shape == v.shape}
    missing, unexpected = new_head.load_state_dict({**new_sd, **matched}, strict=False)
    assert not missing, f"unexpected missing keys when swapping head: {missing}"

    # copy Ultralytics bookkeeping attrs set by parse_model
    new_head.i, new_head.f, new_head.type = old_head.i, old_head.f, old_head.type
    if hasattr(old_head, "stride"):
        new_head.stride = old_head.stride

    model.model[-1] = new_head
    return model


class HBBAuxDetectionModel(DetectionModel):
    """DetectionModel whose loss is AuxAngleLoss instead of v8DetectionLoss.

    `ang_weight` is read from the AUX_ANG_WEIGHT environment variable, NOT
    from `self.args` -- 2026-09-06 bug found (I-C's first real launch
    attempt crashed): Ultralytics' `model.train(**cfg)` validates every
    kwarg against its own known-argument list before construction ever
    reaches get_model()/init_criterion(), so an unrecognized key like
    `ang_weight` in the overrides dict raises
    `SyntaxError: 'ang_weight' is not a valid YOLO argument` immediately --
    self.args never even gets a chance to carry it. An env var sidesteps
    Ultralytics' arg validation entirely; train_matrix.py sets it right
    before calling model.train() for a detect_aux arm (see
    train_one_arm's overrides handling) and this class reads it back here.
    """

    def init_criterion(self):
        import os
        ang_weight = float(os.environ.get("AUX_ANG_WEIGHT", 1.0))
        return AuxAngleLoss(self, ang_weight=ang_weight)


class HBBAuxTrainer(DetectionTrainer):
    """DetectionTrainer with: (1) HBBAuxDataset (theta via OBB-source
    segments, crop-only augmentation matching hbb_base), (2) DetectAux head
    swapped in after normal model construction, (3) AuxAngleLoss."""

    def build_dataset(self, img_path, mode="train", batch=None):
        return build_hbb_aux_dataset(self, img_path, mode, batch)

    def get_validator(self):
        """2026-09-07 BUG FOUND & FIXED: base DetectionTrainer.get_validator()
        hardcodes `self.loss_names = "box_loss", "cls_loss", "dfl_loss"` (3
        names), but AuxAngleLoss.get_assigned_targets_and_loss returns a
        4-element loss tensor (box, cls, dfl, ang) -- this TODO was flagged
        in loss.py's docstring but never actually done. Without this
        override, the progress bar and results.csv silently show only 3 of
        the 4 loss components (Ultralytics zips loss_items with loss_names
        and drops anything past the shorter list), making the auxiliary
        angle loss impossible to inspect/debug even though its gradient
        still flows into backward correctly."""
        validator = super().get_validator()
        self.loss_names = "box_loss", "cls_loss", "dfl_loss", "ang_loss"
        return validator

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = HBBAuxDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        model = _swap_head_for_aux(model)
        if weights:
            model.load(weights)
        return model
