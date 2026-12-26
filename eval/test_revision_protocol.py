import csv
import json
from pathlib import Path

import numpy as np
import pytest

from revision_manifest import Frame, audit_manifest, load_manifest
from revision_augmentation import area, transform_box_pair
from revision_protocol import (
    confidence_match, load_cache, match_frame, match_predictions, paired_bootstrap, pooled_metrics,
)


GT = np.array([[[0.1, 0.1], [0.2, 0.1], [0.2, 0.2], [0.1, 0.2]]])


def frame(stem, polygons, patient="p1", video="v1"):
    return Frame(stem, video, patient, 0, "test", Path(stem), "test", polygons, False)


def prediction(conf):
    return {"poly": (GT[0] * [200, 100]).tolist(), "conf": conf}


def test_full_cohort_counts_negative_detections_as_fp():
    positive = match_frame(frame("a", GT), [prediction(0.8)], 100, 200)
    negative = match_frame(frame("b", GT[:0]), [prediction(0.95)], 100, 200)
    empty_negative = match_frame(frame("c", GT[:0]), [], 100, 200)
    assert positive.true_positives.all()
    assert not negative.true_positives.any()
    assert pooled_metrics([positive])["P1"]["map5095"] > 0.99
    full = pooled_metrics([positive, negative, empty_negative])
    assert full["P1"]["map5095"] < 0.51
    assert full["fp_per_negative_frame"]["0.5"] == 0.5
    missed = match_frame(frame("d", GT), [], 100, 200)
    assert pooled_metrics([missed])["P1"]["map5095"] == 0
    assert pooled_metrics([negative])["P1"]["map5095"] is None


def test_matching_uses_next_available_gt_and_stable_ties():
    matrix = np.array([[0.9, 0.8, 0.0], [0.0, 0.6, 0.6]])
    hits = confidence_match(matrix, np.array([0.9, 0.8, 0.8]))
    assert hits.shape == (3, 10)
    assert hits[:, 0].tolist() == [True, True, False]
    assert not hits[:, -1].any()


def test_cache_rejects_missing_frames_and_wrong_cohort(tmp_path):
    with pytest.raises(ValueError, match="coverage mismatch"):
        match_predictions([frame("a", GT)], {})
    path = tmp_path / "cache.json"
    path.write_text(json.dumps({"metadata": {"frames_sha256": "aaa"}, "frames": {}}))
    with pytest.raises(ValueError, match="disagrees"):
        load_cache(path, {"frames_sha256": "bbb"})


def test_bootstrap_pairs_whole_clusters():
    a = frame("a", GT)
    b = frame("b", GT[:0])
    c = frame("c", GT[:0], "p2", "v2")
    reference = [match_frame(a, [prediction(0.8)], 100, 200),
                 match_frame(b, [prediction(0.95)], 100, 200),
                 match_frame(c, [prediction(0.95)], 100, 200)]
    candidate = [match_frame(a, [prediction(0.8)], 100, 200),
                 match_frame(b, [], 100, 200), match_frame(c, [], 100, 200)]
    report = paired_bootstrap([reference], [candidate], "patient", 30, 67455)
    assert report["n_clusters"] == 2 and 0 < report["valid_replicates"] < 30
    assert report["delta_map5095"] > 0 and report["ci95"][0] > 0
    identity = paired_bootstrap([reference], [reference], "patient", 30, 67455)
    assert identity["ci95"] == [0, 0]


def test_manifest_checks_overlap_boxes_and_review(tmp_path):
    groups = tmp_path / "split.json"
    csv_path = tmp_path / "frames.csv"
    groups_payload = {"videos": {"train": [], "val": [], "test": ["v1"]},
                      "patients": {"train": [], "val": [], "test": ["p1"]}}
    groups.write_text(json.dumps(groups_payload))
    (tmp_path / "a.jpg").touch()
    (tmp_path / "b.jpg").touch()
    label = tmp_path / "a.txt"
    label.write_text("0 .1 .1 .2 .1 .2 .2 .1 .2\n")
    rows = [
        {"video": "v1", "patient": "p1", "split": "test", "frame": 1, "image": "a.jpg",
         "label": 1, "n_boxes": 1, "source": "positive", "label_file": "a.txt", "review_status": ""},
        {"video": "v1", "patient": "p1", "split": "test", "frame": 2, "image": "b.jpg",
         "label": 0, "n_boxes": 0, "source": "negative", "label_file": "", "review_status": "confirmed_negative"},
    ]
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = audit_manifest(load_manifest(csv_path, groups))
    assert result["test"]["positive_frames"] == result["test"]["negative_frames"] == 1
    assert not result["test"]["pending_review_in_manifest_by_source"]
    label.write_text("")
    with pytest.raises(ValueError, match="file and manifest box count"):
        load_manifest(csv_path, groups)
    groups_payload["patients"]["train"].append("p1")
    groups.write_text(json.dumps(groups_payload))
    with pytest.raises(ValueError, match="duplicate patients"):
        load_manifest(csv_path, groups)


def test_augmentation_projects_same_polygon_after_transform():
    import cv2

    polygon = cv2.boxPoints(((50, 50), (70, 8), 30))
    rotation = cv2.getRotationMatrix2D((50, 50), 10, 1)
    hbb_first, polygon_first, _, visibility = transform_box_pair(polygon, rotation, 100)
    assert np.isclose(visibility, 1)
    assert area(hbb_first) > area(polygon_first)
    cropped = cv2.getRotationMatrix2D((50, 50), 10, 1)
    cropped[0, 2] += 30
    hbb_first, polygon_first, visible, visibility = transform_box_pair(polygon, cropped, 100)
    assert 0 < visibility < 1
    assert np.all(visible <= 100.00001)
    assert area(hbb_first) >= area(polygon_first)
