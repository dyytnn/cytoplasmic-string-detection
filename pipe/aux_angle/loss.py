"""Combine horizontal detection loss with an auxiliary angle loss."""

from __future__ import annotations

import sys

import torch
from ultralytics.utils.loss import v8DetectionLoss


class AuxAngleLoss(v8DetectionLoss):
    """v8DetectionLoss + auxiliary angle term. Use with a model whose head is
    DetectAux (head.py) and a dataset that supplies batch["theta"]."""

    def __init__(self, model, ang_weight: float = 1.0):
        super().__init__(model)
        self.ang_weight = ang_weight

    def get_assigned_targets_and_loss(self, preds: dict, batch: dict):
        aux_info, loss, loss_detach = super().get_assigned_targets_and_loss(preds, batch)
        fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor = aux_info

        ang_loss = torch.zeros((), device=self.device)
        if "ang" in preds and "theta" in batch and fg_mask.sum():
            ang_loss = self._angle_loss(preds["ang"], batch, fg_mask, target_gt_idx)

        # Extend the (box, cls, dfl) vector to (box, cls, dfl, ang) so the
        # angle term flows into backward via the SAME .sum() the trainer
        # already calls on this returned tensor. The custom trainer
        # (trainer.py, TODO) must set self.loss_names = (..., "ang_loss")
        # to match this 4th slot for progress-bar logging.
        loss_ext = torch.cat([loss, (self.ang_weight * ang_loss).reshape(1)])
        loss_detach_ext = torch.cat([loss_detach, (self.ang_weight * ang_loss).detach().reshape(1)])
        return aux_info, loss_ext, loss_detach_ext

    def _angle_loss(self, ang_preds: torch.Tensor, batch: dict, fg_mask: torch.Tensor,
                     target_gt_idx: torch.Tensor) -> torch.Tensor:
        """ang_preds: (B, 2, N) raw (sin2, cos2) predictions (not normalized).
        fg_mask: (B, N) bool. target_gt_idx: (B, N) long, index into the
        per-image instance list (0-indexed within that image)."""
        ang_preds = ang_preds.permute(0, 2, 1)  # (B, N, 2)

        # Rebuild per-image theta lists from the flattened batch["theta"],
        # using the SAME batch_idx grouping as batch["cls"]/batch["bboxes"].
        batch_idx = batch["batch_idx"].view(-1).long()
        theta_flat = batch["theta"].view(-1)
        bs = ang_preds.shape[0]
        max_instances = int((batch_idx == batch_idx.mode().values).sum().item()) if len(batch_idx) else 0
        # Build a (B, max_n) padded theta table so target_gt_idx can index it directly.
        counts = torch.bincount(batch_idx, minlength=bs)
        max_n = int(counts.max().item()) if len(counts) else 0
        theta_table = torch.zeros(bs, max(max_n, 1), device=ang_preds.device, dtype=theta_flat.dtype)
        ptr = 0
        for b in range(bs):
            n_b = int(counts[b].item())
            if n_b:
                theta_table[b, :n_b] = theta_flat[ptr:ptr + n_b]
            ptr += n_b

        b_idx, a_idx = fg_mask.nonzero(as_tuple=True)
        gt_idx = target_gt_idx[b_idx, a_idx].clamp(max=theta_table.shape[1] - 1)
        # 2026-09-07 BUG FOUND & FIXED: batch["theta"] is produced by
        # aux_angle/dataset.py::AttachThetaFromSegments via
        # ultralytics.utils.ops.xyxyxyxy2xywhr, which returns theta
        # ALREADY IN RADIANS (see its docstring: "Rotation values are in
        # radians from [-pi/4, 3pi/4)") -- NOT degrees. The old code here
        # multiplied by (pi/180) a second time as if the stored value were
        # degrees, shrinking every real angle by a factor of ~57x and
        # silently making the auxiliary angle target near-zero regardless
        # of the true orientation.
        theta_rad = theta_table[b_idx, gt_idx]
        gt_sc = torch.stack([torch.sin(2 * theta_rad), torch.cos(2 * theta_rad)], dim=1)  # (n_fg, 2)

        pred_sc = ang_preds[b_idx, a_idx]  # (n_fg, 2)
        pred_sc_n = torch.nn.functional.normalize(pred_sc, dim=1, eps=1e-6)

        cos_sim = (pred_sc_n * gt_sc).sum(dim=1)
        return (1.0 - cos_sim).mean()
