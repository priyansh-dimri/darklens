"""Unit tests for the line-merging counting layer and (t, g) calibration."""
from __future__ import annotations

import pandas as pd
import pytest

from darklens.counting import calibrate_t_g, count_per_screenshot, merge_flagged_lines


def _line(
    line_id: int,
    x: int,
    y: int,
    w: int,
    h: int,
    score: float,
    text: str = "sample",
) -> dict:
    return {
        "line_id": line_id,
        "text": text,
        "score": score,
        "bbox": [x, y, w, h],
    }


def test_vertical_multiline_merge_and_split_boundary() -> None:
    """Vertical multiline lines merge when v_gap <= g * max(h1, h2) and split when >."""
    lines = [
        _line(1, 100, 100, 200, 20, 0.95, "Hurry!"),
        _line(2, 100, 130, 200, 20, 0.90, "Offer ends in 02:00"),
    ]
    # Vertical gap = 130 - (100 + 20) = 10; max(h1, h2) = 20 -> gap = 0.5 * h
    merged_at_05 = merge_flagged_lines(lines, t=0.80, g=0.5)
    assert len(merged_at_05) == 1
    inst = merged_at_05[0]
    assert inst["instance_id"] == 0
    assert inst["line_ids"] == [1, 2]
    assert inst["bbox"] == [100, 100, 200, 50]
    assert inst["score"] == pytest.approx(0.95)
    assert inst["text"] == "Hurry! Offer ends in 02:00"

    # At g = 0.4, 10 > 0.4 * 20 = 8 -> split into 2 instances
    split_at_04 = merge_flagged_lines(lines, t=0.80, g=0.4)
    assert len(split_at_04) == 2
    assert [inst["line_ids"] for inst in split_at_04] == [[1], [2]]


def test_horizontally_far_lines_not_merged_on_same_row() -> None:
    """Two lines on the same row stay separate when horizontal gap > 1.0 * max(h1, h2)."""
    lines = [
        _line(10, 50, 200, 100, 20, 0.92, "Only 2 left"),
        _line(11, 200, 200, 100, 20, 0.88, "12 viewing"),
    ]
    # Vertical gap = 0, horizontal gap = 200 - (50 + 100) = 50 > 1.0 * 20
    instances = merge_flagged_lines(lines, t=0.80, g=1.0)
    assert len(instances) == 2
    assert [inst["line_ids"] for inst in instances] == [[10], [11]]

    # When horizontal gap == 20 == 1.0 * max(h1, h2), they merge
    close_lines = [
        _line(10, 50, 200, 100, 20, 0.92, "Only 2 left"),
        _line(11, 170, 200, 100, 20, 0.88, "today"),
    ]
    merged = merge_flagged_lines(close_lines, t=0.80, g=1.0)
    assert len(merged) == 1
    assert merged[0]["bbox"] == [50, 200, 220, 20]


def test_overlapping_horizontal_ranges_within_vertical_gap_merge() -> None:
    """Stacked lines with overlapping x-ranges and v_gap <= g * max(h1, h2) merge."""
    lines = [
        _line(3, 120, 300, 160, 24, 0.91, "TIME REMAINING"),
        _line(4, 100, 340, 220, 40, 0.96, "00:15:42"),
    ]
    # Vertical gap = 340 - 324 = 16; max(h1, h2) = 40 -> 16 <= 0.5 * 40 = 20; x overlaps [120, 280]
    instances = merge_flagged_lines(lines, t=0.90, g=0.5)
    assert len(instances) == 1
    assert instances[0]["line_ids"] == [3, 4]
    assert instances[0]["bbox"] == [100, 300, 220, 80]
    assert instances[0]["score"] == pytest.approx(0.96)


def test_count_zero_when_no_lines_meet_threshold() -> None:
    """Screenshots with no lines >= t produce empty instance list and count == 0."""
    lines = [
        _line(1, 10, 10, 100, 20, 0.45, "Free shipping"),
        _line(2, 10, 40, 100, 20, 0.79, "Popular item"),
    ]
    assert merge_flagged_lines(lines, t=0.80, g=1.0) == []

    df = pd.DataFrame(
        [
            {"image_id": "img_empty", "line_id": 1, "text": "Free shipping", "bbox_x": 10, "bbox_y": 10, "bbox_w": 100, "bbox_h": 20, "score": 0.45},
            {"image_id": "img_empty", "line_id": 2, "text": "Popular item", "bbox_x": 10, "bbox_y": 40, "bbox_w": 100, "bbox_h": 20, "score": 0.79},
            {"image_id": "img_hit", "line_id": 1, "text": "Only 1 left", "bbox_x": 10, "bbox_y": 10, "bbox_w": 100, "bbox_h": 20, "score": 0.92},
        ]
    )
    counts = count_per_screenshot(df, t=0.80, g=1.0, image_ids=["img_empty", "img_hit", "img_no_ocr"])
    assert counts == {"img_empty": 0, "img_hit": 1, "img_no_ocr": 0}


def test_calibrate_picks_expected_optimal_t_and_g() -> None:
    """Calibration on a synthetic layout selects exact (t, g) minimizing count MAE."""
    # img_a (true=1): two stacked true dark-pattern lines with v_gap = 20 = 1.0 * h, plus one decoy at score=0.60
    #   - If t <= 0.60, decoy triggers FP count.
    #   - If t > 0.85, a true line is missed.
    #   - If g < 1.0 (e.g. 0.5), the 2 stacked lines do NOT merge -> count=2 instead of 1.
    # img_b (true=2): two separate dark patterns vertically separated by 60px = 3.0 * h (scores 0.90, 0.92),
    #   plus one decoy at score=0.70.
    #   - If g >= 2.0 (Wait: 60 > 2.0 * 20 = 40, so let's place them 35px = 1.75 * h apart so g=2.0 wrongly merges them!).
    # img_c (true=0): one benign line at score=0.40.
    rows = [
        # img_a: true_count = 1
        {"image_id": "img_a", "line_id": 1, "text": "Limited offer", "bbox_x": 50, "bbox_y": 100, "bbox_w": 150, "bbox_h": 20, "y_true": 1, "score": 0.88},
        {"image_id": "img_a", "line_id": 2, "text": "Ends tonight", "bbox_x": 50, "bbox_y": 140, "bbox_w": 150, "bbox_h": 20, "y_true": 1, "score": 0.85},
        {"image_id": "img_a", "line_id": 3, "text": "Decoy A", "bbox_x": 50, "bbox_y": 500, "bbox_w": 150, "bbox_h": 20, "y_true": 0, "score": 0.60},
        # img_b: true_count = 2 (v_gap = 135 - 100 = 35 = 1.75 * h)
        {"image_id": "img_b", "line_id": 1, "text": "Only 2 left", "bbox_x": 50, "bbox_y": 80, "bbox_w": 140, "bbox_h": 20, "y_true": 1, "score": 0.90},
        {"image_id": "img_b", "line_id": 2, "text": "18 people viewing", "bbox_x": 50, "bbox_y": 135, "bbox_w": 160, "bbox_h": 20, "y_true": 1, "score": 0.92},
        {"image_id": "img_b", "line_id": 3, "text": "Decoy B", "bbox_x": 50, "bbox_y": 500, "bbox_w": 140, "bbox_h": 20, "y_true": 0, "score": 0.70},
        # img_c: true_count = 0
        {"image_id": "img_c", "line_id": 1, "text": "Add to bag", "bbox_x": 50, "bbox_y": 80, "bbox_w": 100, "bbox_h": 20, "y_true": 0, "score": 0.40},
    ]
    df = pd.DataFrame(rows)
    true_counts = {"img_a": 1, "img_b": 2, "img_c": 0}

    res = calibrate_t_g(
        df,
        true_counts,
        t_grid=[0.50, 0.75, 0.85, 0.95],
        g_grid=[0.5, 1.0, 2.0],
    )
    # Only t=0.75 or t=0.85 with g=1.0 gives exact count MAE=0.0 and F1=1.0; tie-break picks larger t=0.85.
    assert res["best_t"] == pytest.approx(0.85)
    assert res["best_g"] == pytest.approx(1.0)
    assert res["best_mae"] == pytest.approx(0.0)
    assert res["best_f1"] == pytest.approx(1.0)
    assert res["zero_baseline_mae"] == pytest.approx(1.0)
    assert res["no_merge_mae"] == pytest.approx(1.0 / 3.0)
    assert len(res["grid_results"]) == 12


def test_calibrate_extends_grid_when_best_t_hits_0999() -> None:
    """When default grid selects t=0.999, calibrate_t_g extends upward past 0.999."""
    rows = [
        {"image_id": "img_1", "line_id": 1, "text": "True urgent", "bbox_x": 10, "bbox_y": 10, "bbox_w": 100, "bbox_h": 20, "y_true": 1, "score": 0.999999},
        {"image_id": "img_1", "line_id": 2, "text": "False positive", "bbox_x": 10, "bbox_y": 200, "bbox_w": 100, "bbox_h": 20, "y_true": 0, "score": 0.9992},
        {"image_id": "img_2", "line_id": 1, "text": "False positive 2", "bbox_x": 10, "bbox_y": 10, "bbox_w": 100, "bbox_h": 20, "y_true": 0, "score": 0.9994},
    ]
    df = pd.DataFrame(rows)
    true_counts = {"img_1": 1, "img_2": 0}
    res = calibrate_t_g(df, true_counts)
    assert res["extended_grid_used"] is True
    assert res["best_t"] > 0.999
    assert res["best_mae"] == pytest.approx(0.0)
    assert res["best_f1"] == pytest.approx(1.0)
