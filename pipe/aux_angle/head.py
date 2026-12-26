"""Predict horizontal boxes and auxiliary orientation vectors."""

from __future__ import annotations

import sys

import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv
from ultralytics.nn.modules.head import Detect


class DetectAux(Detect):
    """Detect head + an auxiliary (sin2theta, cos2theta) branch, training-only."""

    def __init__(self, nc: int = 80, reg_max: int = 16, end2end: bool = False, ch: tuple = (),
                 ang_hidden_ratio: float = 0.25):
        super().__init__(nc=nc, reg_max=reg_max, end2end=end2end, ch=ch)
        c_ang = max(16, int(ch[0] * ang_hidden_ratio))
        self.cv_ang = nn.ModuleList(
            nn.Sequential(Conv(x, c_ang, 3), nn.Conv2d(c_ang, 2, 1)) for x in ch
        )
        self._last_ang_preds: torch.Tensor | None = None  # (B, 2, N_total_anchors), debug/inspection only

    def forward(self, x: list[torch.Tensor]):
        """Same contract as Detect.forward; angle predictions are computed,
        flattened/concatenated like boxes/scores, and injected into the
        preds dict under key "ang" (both in training-mode dict return and
        in the eval-mode (y, preds) tuple's preds element)."""
        bs = x[0].shape[0]
        ang_cat = torch.cat([self.cv_ang[i](x[i]).view(bs, 2, -1) for i in range(self.nl)], dim=-1)
        self._last_ang_preds = ang_cat

        out = super().forward(x)
        preds = out if self.training else out[1]
        if isinstance(preds, dict):
            preds["ang"] = ang_cat
        return out


def build_smoke_test_input(ch=(64, 128, 256), sizes=(20, 10, 5), batch=2):
    """Helper used by test_head.py -- NOT used at training time."""
    return [torch.randn(batch, c, s, s) for c, s in zip(ch, sizes)]
