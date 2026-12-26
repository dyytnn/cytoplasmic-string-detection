"""
test_common_protocol.py — sanity unit tests for common_protocol.py / sap.py.

No GPU / model needed: synthetic GT + synthetic "predictions" that ARE the
GT (or a known deterministic transform of it), so we can assert exact
expected metric values. Run with:

    python eval/test_common_protocol.py
"""

import numpy as np

from common_protocol import (
    obb8_to_hbb_xyxy, hbb_xyxy_to_poly, xyxy_iou_matrix, polygon_iou_matrix,
    greedy_match, _ap_per_class, IOUV,
)
from sap import polygon_to_endpoints, endpoints_to_angle_deg, angle_error_deg, endpoint_pair_distance


def _rot_rect(cx, cy, w, h, theta_deg):
    """Return 4x2 corners of a rotated rectangle (center cx,cy, full width
    w along local x, full height h along local y), matching the corner
    order YOLO OBB xyxyxyxy would produce (4 consecutive corners)."""
    th = np.radians(theta_deg)
    dx, dy = w / 2, h / 2
    local = np.array([[-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy]])
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return (local @ R.T) + np.array([cx, cy])


def test_gt_vs_gt_perfect_map():
    """A prediction identical to GT must score AP = 1.0 under P1 and P2."""
    gt = _rot_rect(400, 400, 20, 120, 35.0)
    pred = gt.copy()
    iou1 = xyxy_iou_matrix(np.array([obb8_to_hbb_xyxy(gt)]), np.array([obb8_to_hbb_xyxy(pred)]))
    assert np.isclose(iou1[0, 0], 1.0), f"P1 self-IoU should be 1.0, got {iou1[0,0]}"

    iou2 = polygon_iou_matrix([gt], [pred])
    assert np.isclose(iou2[0, 0], 1.0, atol=1e-6), f"P2 self-IoU should be 1.0, got {iou2[0,0]}"

    tp = greedy_match(iou1, np.array([0.9]))
    assert tp.all(), "identical box should be a TP at every IoU threshold"

    metrics = _ap_per_class(tp, np.array([0.9]), np.array([0.0]), np.array([0.0]))
    # NOTE: ultralytics' ap_per_class uses a 101-point PR interpolation, which
    # has a small known boundary artifact for a single-sample PR curve
    # (see https://github.com/ultralytics/ultralytics metrics.py compute_ap).
    # A perfect single TP scores ~0.995, not exactly 1.0 -- this is a property
    # of the AP integration, not of our matcher, so we assert >= 0.99 here.
    assert metrics["map50"] >= 0.99, metrics
    assert metrics["map5095"] >= 0.99, metrics
    print("[PASS] test_gt_vs_gt_perfect_map")


def test_hbb_of_obb_vs_obb_under_p1():
    """Converting an OBB GT to its own min-enclosing HBB and evaluating
    THAT as a 'prediction' against the OBB GT under P1 (both reduced to
    HBB-space) must give IoU = 1.0, since P1 makes both the same box."""
    gt_obb = _rot_rect(300, 500, 15, 100, 60.0)
    pred_hbb_poly = hbb_xyxy_to_poly(obb8_to_hbb_xyxy(gt_obb))  # the derived HBB, as a polygon
    iou1 = xyxy_iou_matrix(
        np.array([obb8_to_hbb_xyxy(gt_obb)]),
        np.array([obb8_to_hbb_xyxy(pred_hbb_poly)]),
    )
    assert np.isclose(iou1[0, 0], 1.0), f"expected 1.0, got {iou1[0,0]}"
    print("[PASS] test_hbb_of_obb_vs_obb_under_p1")


def test_no_gt_no_pred_gives_zero_not_crash():
    iou1 = xyxy_iou_matrix(np.zeros((0, 4)), np.zeros((0, 4)))
    tp = greedy_match(iou1, np.zeros((0,)))
    assert tp.shape == (0, len(IOUV))
    print("[PASS] test_no_gt_no_pred_gives_zero_not_crash")


def test_endpoint_extraction_axis_aligned():
    """A thin rectangle along x-axis: endpoints should be its left/right
    short-edge midpoints, angle ~ 0 deg."""
    poly = _rot_rect(cx=100, cy=100, w=80, h=10, theta_deg=0.0)  # long along x
    e1, e2 = polygon_to_endpoints(poly)
    length = np.linalg.norm(e2 - e1)
    assert np.isclose(length, 80.0, atol=1e-6), length
    ang = endpoints_to_angle_deg(e1, e2)
    assert angle_error_deg(ang, 0.0) < 1e-6, ang
    print("[PASS] test_endpoint_extraction_axis_aligned")


def test_endpoint_extraction_rotated_matches_theta():
    theta = 37.0
    poly = _rot_rect(cx=200, cy=150, w=90, h=8, theta_deg=theta)
    e1, e2 = polygon_to_endpoints(poly)
    ang = endpoints_to_angle_deg(e1, e2)
    assert angle_error_deg(ang, theta) < 1e-3, (ang, theta)
    print("[PASS] test_endpoint_extraction_rotated_matches_theta")


def test_angle_error_wraps_at_180():
    assert np.isclose(angle_error_deg(1.0, 179.0), 2.0)
    assert np.isclose(angle_error_deg(0.0, 90.0), 90.0)
    assert np.isclose(angle_error_deg(10.0, 10.0), 0.0)
    print("[PASS] test_angle_error_wraps_at_180")


def test_endpoint_pair_distance_order_invariant():
    e1a, e2a = np.array([0.0, 0.0]), np.array([10.0, 0.0])
    e1b, e2b = np.array([10.0, 0.0]), np.array([0.0, 0.0])  # swapped order
    d = endpoint_pair_distance(e1a, e2a, e1b, e2b)
    assert np.isclose(d, 0.0), d
    print("[PASS] test_endpoint_pair_distance_order_invariant")


if __name__ == "__main__":
    test_gt_vs_gt_perfect_map()
    test_hbb_of_obb_vs_obb_under_p1()
    test_no_gt_no_pred_gives_zero_not_crash()
    test_endpoint_extraction_axis_aligned()
    test_endpoint_extraction_rotated_matches_theta()
    test_angle_error_wraps_at_180()
    test_endpoint_pair_distance_order_invariant()
    print("\nALL TESTS PASSED")
