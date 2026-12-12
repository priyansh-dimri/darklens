"""Unit tests for darklens.metrics and darklens.plots."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from PIL import Image
from scipy import stats
from sklearn import metrics as skm

from darklens.metrics import (
    bootstrap_ci,
    calibration_metrics,
    count_metrics,
    curve_metrics,
    line_metrics,
    paired_bootstrap,
    pick_operating_points,
    presence_metrics,
    threshold_sweep,
)
from darklens.plots import (
    plot_calibration_curve,
    plot_category_bars,
    plot_confusion_matrix,
    plot_count_scatter_and_error,
    plot_error_gallery,
    plot_forest_ablation,
    plot_learning_curves,
    plot_roc_pr_curves,
    plot_runtime_bar,
    plot_score_distribution,
    plot_threshold_sweep,
)


def _worked_line_arrays() -> tuple[np.ndarray, np.ndarray]:
    # TP=40, FP=10, FN=20, TN=130 (total=200)
    y_true = np.array([1] * 40 + [0] * 10 + [1] * 20 + [0] * 130, dtype=int)
    score = np.array([0.8] * 40 + [0.8] * 10 + [0.2] * 20 + [0.2] * 130, dtype=float)
    return y_true, score


def test_line_metrics_glossary_worked_example_and_sklearn():
    y_true, score = _worked_line_arrays()
    res = line_metrics(y_true, score, threshold=0.5)

    assert res["tp"] == 40
    assert res["fp"] == 10
    assert res["fn"] == 20
    assert res["tn"] == 130
    assert res["accuracy"] == pytest.approx(0.85, abs=1e-4)
    assert res["precision"] == pytest.approx(0.80, abs=1e-4)
    assert res["recall"] == pytest.approx(0.6667, abs=1e-4)
    assert res["specificity"] == pytest.approx(0.9286, abs=1e-4)
    assert res["f1"] == pytest.approx(0.7273, abs=1e-4)
    assert res["f2"] == pytest.approx(0.6897, abs=1e-4)
    assert res["fpr"] == pytest.approx(0.0714, abs=1e-4)
    assert res["fnr"] == pytest.approx(0.3333, abs=1e-4)
    assert res["fdr"] == pytest.approx(0.20, abs=1e-4)
    assert res["npv"] == pytest.approx(0.8667, abs=1e-4)
    assert res["balanced_accuracy"] == pytest.approx(0.7976, abs=1e-4)
    assert res["mcc"] == pytest.approx(0.6299, abs=1e-4)
    assert res["kappa"] == pytest.approx(0.625, abs=1e-4)
    assert res["prevalence"] == pytest.approx(0.30, abs=1e-4)

    # Cross-check against scikit-learn
    y_pred = (score >= 0.5).astype(int)
    assert res["accuracy"] == pytest.approx(skm.accuracy_score(y_true, y_pred), abs=1e-12)
    assert res["precision"] == pytest.approx(skm.precision_score(y_true, y_pred), abs=1e-12)
    assert res["recall"] == pytest.approx(skm.recall_score(y_true, y_pred), abs=1e-12)
    assert res["f1"] == pytest.approx(skm.f1_score(y_true, y_pred), abs=1e-12)
    assert res["f2"] == pytest.approx(skm.fbeta_score(y_true, y_pred, beta=2), abs=1e-12)
    assert res["balanced_accuracy"] == pytest.approx(skm.balanced_accuracy_score(y_true, y_pred), abs=1e-12)
    assert res["mcc"] == pytest.approx(skm.matthews_corrcoef(y_true, y_pred), abs=1e-12)
    assert res["kappa"] == pytest.approx(skm.cohen_kappa_score(y_true, y_pred), abs=1e-12)


def test_line_metrics_edge_cases():
    with pytest.raises(ValueError):
        line_metrics([], [], 0.5)
    with pytest.raises(ValueError):
        line_metrics([0, 1], [0.5], 0.5)

    # All negative predictions
    res = line_metrics([0, 0, 1], [0.1, 0.2, 0.3], threshold=0.9)
    assert res["tp"] == 0
    assert res["precision"] == 0.0
    assert res["f1"] == 0.0


def test_curve_metrics_and_sklearn_crosscheck():
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 70 + [1] * 30)
    score = np.concatenate([rng.uniform(0.0, 0.6, 70), rng.uniform(0.3, 1.0, 30)])

    res = curve_metrics(y_true, score)
    assert res["roc_auc"] == pytest.approx(skm.roc_auc_score(y_true, score), abs=1e-12)
    assert res["pr_auc"] == pytest.approx(skm.average_precision_score(y_true, score), abs=1e-12)
    assert res["prevalence"] == pytest.approx(0.30, abs=1e-12)
    assert set(res["roc_curve"].keys()) == {"fpr", "tpr", "thresholds"}
    assert set(res["pr_curve"].keys()) == {"precision", "recall", "thresholds"}
    assert len(res["roc_curve"]["fpr"]) == len(res["roc_curve"]["tpr"])
    assert len(res["pr_curve"]["precision"]) == len(res["pr_curve"]["recall"])

    # Single-class edge case returns NaN gracefully
    single = curve_metrics([0, 0, 0], [0.1, 0.4, 0.9])
    assert math.isnan(single["roc_auc"])
    assert math.isnan(single["pr_auc"])


def test_calibration_metrics_known_answer_and_sklearn():
    y_true = np.array([0, 0, 1, 1, 0, 1])
    score = np.array([0.1, 0.2, 0.8, 0.9, 0.4, 0.7])
    res = calibration_metrics(y_true, score, n_bins=2)

    assert res["brier"] == pytest.approx(skm.brier_score_loss(y_true, score), abs=1e-12)
    assert res["log_loss"] == pytest.approx(skm.log_loss(y_true, score), abs=1e-12)
    # Bin 0 (<0.5): scores [0.1, 0.2, 0.4], y=[0,0,0] -> mean_conf=7/30, frac=0, gap=7/30
    # Bin 1 (>=0.5): scores [0.8, 0.9, 0.7], y=[1,1,1] -> mean_conf=0.8, frac=1, gap=0.2
    expected_ece = 0.5 * (7.0 / 30.0) + 0.5 * 0.2
    assert res["ece"] == pytest.approx(expected_ece, abs=1e-12)
    assert sum(b["count"] for b in res["bin_stats"]) == len(y_true)


def test_count_and_presence_metrics_worked_example():
    true_counts = [0, 1, 2, 0, 3]
    pred_counts = [0, 2, 2, 1, 1]

    cm = count_metrics(true_counts, pred_counts)
    assert cm["mae"] == pytest.approx(0.8, abs=1e-4)
    assert cm["rmse"] == pytest.approx(1.0954, abs=1e-4)
    assert cm["bias"] == pytest.approx(0.0, abs=1e-4)
    assert cm["exact_accuracy"] == pytest.approx(0.4, abs=1e-4)
    assert cm["within_one_accuracy"] == pytest.approx(0.8, abs=1e-4)
    assert cm["zero_baseline_mae"] == pytest.approx(1.2, abs=1e-4)
    assert cm["skill_score"] == pytest.approx(0.3333, abs=1e-4)
    assert cm["pearson_r"] == pytest.approx(stats.pearsonr(true_counts, pred_counts).statistic, abs=1e-12)
    assert cm["spearman_r"] == pytest.approx(stats.spearmanr(true_counts, pred_counts).statistic, abs=1e-12)

    # Presence: true_bin=[0,1,1,0,1], pred_bin=[0,1,1,1,1] -> TP=3, FP=1, FN=0, TN=1
    pm = presence_metrics(true_counts, pred_counts)
    assert pm["precision"] == pytest.approx(0.75, abs=1e-12)
    assert pm["recall"] == pytest.approx(1.0, abs=1e-12)
    assert pm["f1"] == pytest.approx(2 * 0.75 * 1.0 / 1.75, abs=1e-12)
    assert pm["accuracy"] == pytest.approx(0.80, abs=1e-12)
    assert pm["prevalence"] == pytest.approx(0.60, abs=1e-12)

    # All-zero edge case
    zero_cm = count_metrics([0, 0, 0], [0, 0, 0])
    assert zero_cm["zero_baseline_mae"] == 0.0
    assert zero_cm["skill_score"] == 0.0
    assert math.isnan(zero_cm["pearson_r"])


def test_bootstrap_ci_and_paired_bootstrap():
    # 20 screenshot clusters, 5 lines each
    rng = np.random.default_rng(7)
    groups = np.repeat(np.arange(20), 5)
    y_true = rng.integers(0, 2, size=100)
    score_a = np.where(y_true == 1, rng.uniform(0.65, 0.99, 100), rng.uniform(0.01, 0.45, 100))
    score_b = np.where(y_true == 1, rng.uniform(0.35, 0.75, 100), rng.uniform(0.25, 0.70, 100))

    df_a = pd.DataFrame({"image_id": groups, "y_true": y_true, "score": score_a})
    df_b = pd.DataFrame({"image_id": groups, "y_true": y_true, "score": score_b})

    f1_fn = lambda d: float(line_metrics(d["y_true"], d["score"], threshold=0.5)["f1"])
    ci1 = bootstrap_ci(f1_fn, df_a, group="image_id", n=300, seed=0)
    ci2 = bootstrap_ci(f1_fn, df_a, group="image_id", n=300, seed=0)
    assert ci1 == ci2
    assert ci1["n_boot"] == 300
    assert ci1["ci_low"] <= ci1["point_estimate"] <= ci1["ci_high"]

    # Identical comparison gives diff=0 and p_value=1.0
    same = paired_bootstrap(f1_fn, df_a, df_a, group="image_id", n=200, seed=0)
    assert same["diff"] == pytest.approx(0.0, abs=1e-12)
    assert same["p_value"] == pytest.approx(1.0, abs=1e-12)

    # Strongly better A vs B
    paired = paired_bootstrap(f1_fn, df_a, df_b, group="image_id", n=300, seed=0)
    assert paired["diff"] > 0.0
    assert paired["ci_low"] > 0.0
    assert paired["p_value"] < 0.05


def test_threshold_sweep_and_operating_points():
    y_true = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    score = np.array([0.1, 0.2, 0.3, 0.4, 0.55, 0.50, 0.70, 0.80, 0.90, 0.95])

    sweep = threshold_sweep(y_true, score, thresholds=[0.2, 0.5, 0.8])
    assert list(sweep["threshold"]) == [0.2, 0.5, 0.8]
    assert {"precision", "recall", "f1", "mcc"}.issubset(set(sweep.columns))

    ops = pick_operating_points(y_true, score)
    assert ops["max_f1"]["f1"] >= 0.88
    assert ops["high_precision"]["precision"] >= 0.90
    assert ops["high_recall"]["recall"] >= 0.90

    # Unreachable high precision (>=0.90) when highest-scoring item is a negative
    y_unreach = np.array([0, 0, 0, 1, 1])
    s_unreach = np.array([0.99, 0.2, 0.1, 0.8, 0.7])
    ops2 = pick_operating_points(y_unreach, s_unreach)
    assert ops2["high_precision"] == "not reachable"
    assert ops2["high_recall"] != "not reachable"


def test_plots_save_png_200dpi_and_csv(tmp_path):
    y_true = np.array([0, 0, 0, 1, 0, 1, 1, 0, 1, 0])
    score = np.array([0.1, 0.2, 0.35, 0.85, 0.6, 0.75, 0.92, 0.15, 0.45, 0.3])

    outputs = []
    outputs.append(plot_confusion_matrix(y_true, score, tmp_path / "cm.png"))
    outputs.append(plot_roc_pr_curves({"LR": (y_true, score)}, tmp_path / "roc_pr.png"))

    sweep = threshold_sweep(y_true, score)
    ops = pick_operating_points(y_true, score)
    outputs.append(plot_threshold_sweep(sweep, tmp_path / "sweep.png", operating_points=ops))
    outputs.append(plot_score_distribution(y_true, score, tmp_path / "scores.png", threshold=0.5, bins=10))
    outputs.append(plot_calibration_curve({"LR": calibration_metrics(y_true, score, n_bins=5)}, tmp_path / "cal.png"))

    cat_df = pd.DataFrame(
        {
            "category": ["Urgency", "Scarcity", "Social Proof"],
            "precision": [0.8, 0.7, 0.9],
            "recall": [0.75, 0.65, 0.85],
            "f1": [0.77, 0.67, 0.87],
        }
    )
    outputs.append(plot_category_bars(cat_df, tmp_path / "cat.png"))
    outputs.append(plot_count_scatter_and_error([0, 1, 2, 0, 3], [0, 2, 2, 1, 1], tmp_path / "counts.png"))

    forest_df = pd.DataFrame(
        {"label": ["A", "B"], "estimate": [0.72, 0.81], "ci_low": [0.65, 0.75], "ci_high": [0.79, 0.87]}
    )
    outputs.append(plot_forest_ablation(forest_df, tmp_path / "forest.png", baseline=0.70))
    outputs.append(plot_runtime_bar(pd.DataFrame({"model": ["LR", "CNN"], "runtime_sec": [1.2, 12.4]}), tmp_path / "rt.png"))
    outputs.append(plot_learning_curves(pd.DataFrame({"epoch": [1, 2, 3], "train_loss": [0.6, 0.4, 0.3], "val_loss": [0.65, 0.45, 0.38]}), tmp_path / "lc.png"))

    synthetic_img = np.full((64, 128, 3), 240, dtype=np.uint8)
    gallery_items = [
        {"image": synthetic_img, "bbox": [10, 10, 80, 20], "kind": "TP", "text": "Only 2 left!", "score": 0.91, "image_id": "img1"},
        {"image": synthetic_img, "bbox": [15, 20, 70, 18], "kind": "FP", "text": "Free shipping", "score": 0.62, "image_id": "img2"},
        {"image": synthetic_img, "bbox": [5, 12, 90, 22], "kind": "FN", "text": "Offer ends soon", "score": 0.31, "image_id": "img3"},
    ]
    outputs.append(plot_error_gallery(gallery_items, tmp_path / "gallery.png"))

    for png_path, csv_path in outputs:
        assert png_path.exists()
        assert csv_path.exists()
        assert png_path.stat().st_size > 1000
        with Image.open(png_path) as im:
            dpi = im.info.get("dpi", (0, 0))
            assert dpi[0] >= 199.0 and dpi[1] >= 199.0
        loaded = pd.read_csv(csv_path)
        assert len(loaded) > 0
