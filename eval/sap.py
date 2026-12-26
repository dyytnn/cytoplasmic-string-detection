"""Endpoint geometry for elongated objects."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np


SAP_THRESHOLDS_PX = (5.0, 10.0, 15.0)


# ---------------------------------------------------------------------------
# Endpoint extraction
# ---------------------------------------------------------------------------

def polygon_to_endpoints(poly: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """4x2 polygon (in corner order, as produced by YOLO OBB xyxyxyxy) ->
    (endpoint_a, endpoint_b), canonically ordered.

    Edge i connects poly[i] and poly[(i+1)%4]. The two SHORT edges are
    opposite each other (i and i+2); their midpoints are the two ends of
    the filament's long axis.
    """
    poly = np.asarray(poly, dtype=np.float64)
    edge_lens = [np.linalg.norm(poly[i] - poly[(i + 1) % 4]) for i in range(4)]
    # short-edge pair is (0,2) or (1,3), whichever has the smaller mean length
    mean_02 = (edge_lens[0] + edge_lens[2]) / 2
    mean_13 = (edge_lens[1] + edge_lens[3]) / 2
    if mean_02 <= mean_13:
        short_pair = (0, 2)
    else:
        short_pair = (1, 3)
    mids = []
    for i in short_pair:
        a, b = poly[i], poly[(i + 1) % 4]
        mids.append((a + b) / 2.0)
    e1, e2 = mids
    return _canonical_order(e1, e2)


def _canonical_order(e1: np.ndarray, e2: np.ndarray, eps_px: float = 2.0):
    if abs(e1[0] - e2[0]) < eps_px:
        return (e1, e2) if e1[1] <= e2[1] else (e2, e1)
    return (e1, e2) if e1[0] <= e2[0] else (e2, e1)


def endpoints_to_angle_deg(e1: np.ndarray, e2: np.ndarray) -> float:
    """Long-axis orientation in degrees, wrapped to [0, 180)."""
    dx, dy = (e2 - e1)
    ang = np.degrees(np.arctan2(dy, dx)) % 180.0
    return float(ang)


def angle_error_deg(a: float, b: float) -> float:
    """Wrapped difference between two [0,180) line orientations -> [0, 90]."""
    d = abs(a - b) % 180.0
    return float(min(d, 180.0 - d))


def endpoint_pair_distance(e1a, e2a, e1b, e2b) -> float:
    """Sum of squared distances between two endpoint pairs, min over the
    two possible correspondences (guards against residual canonicalisation
    disagreement near symmetric / near-vertical cases)."""
    d_direct = np.sum((e1a - e1b) ** 2) + np.sum((e2a - e2b) ** 2)
    d_swapped = np.sum((e1a - e2b) ** 2) + np.sum((e2a - e1b) ** 2)
    return float(min(d_direct, d_swapped))
