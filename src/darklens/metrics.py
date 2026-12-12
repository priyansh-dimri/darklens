"""Evaluation metrics, confidence intervals, and operating-point selection for DarkLens."""
from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss as sk_log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def _to_binary_and_scores(
    y_true: Sequence[int] | np.ndarray,
    score: Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y_true)
    s_arr = np.asarray(score, dtype=float)
    if y_arr.ndim != 1 or s_arr.ndim != 1:
        y_arr = y_arr.ravel()
        s_arr = s_arr.ravel()
    if len(y_arr) == 0:
        raise ValueError("y_true and score must be non-empty.")
    if len(y_arr) != len(s_arr):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_arr)} != len(score)={len(s_arr)}.")
    if not np.all(np.isin(y_arr, [0, 1])):
        raise ValueError("y_true must contain only binary values 0 and 1.")
    return y_arr.astype(int), s_arr


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den != 0.0 else 0.0


def line_metrics(
    y_true: Sequence[int] | np.ndarray,
    score: Sequence[float] | np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float | int]:
    """Compute binary classification metrics at a given score threshold."""
    y_arr, s_arr = _to_binary_and_scores(y_true, score)
    y_pred = (s_arr >= threshold).astype(int)

    tp = int(np.sum((y_arr == 1) & (y_pred == 1)))
    fp = int(np.sum((y_arr == 0) & (y_pred == 1)))
    fn = int(np.sum((y_arr == 1) & (y_pred == 0)))
    tn = int(np.sum((y_arr == 0) & (y_pred == 0)))

    total = float(tp + fp + fn + tn)
    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    f1 = _safe_div(2.0 * precision * recall, precision + recall)
    f2 = _safe_div(5.0 * precision * recall, 4.0 * precision + recall)
    fpr = _safe_div(fp, fp + tn)
    fnr = _safe_div(fn, fn + tp)
    fdr = _safe_div(fp, tp + fp)
    npv = _safe_div(tn, tn + fn)
    balanced_accuracy = 0.5 * (recall + specificity)

    mcc_denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = _safe_div(float(tp * tn - fp * fn), mcc_denom)

    po = _safe_div(tp + tn, total)
    pe = _safe_div(float(tp + fp) * float(tp + fn) + float(fn + tn) * float(fp + tn), total * total)
    kappa = _safe_div(po - pe, 1.0 - pe)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "accuracy": _safe_div(tp + tn, total),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "f2": f2,
        "fpr": fpr,
        "fnr": fnr,
        "fdr": fdr,
        "npv": npv,
        "balanced_accuracy": balanced_accuracy,
        "mcc": mcc,
        "kappa": kappa,
        "prevalence": _safe_div(tp + fn, total),
    }


def curve_metrics(
    y_true: Sequence[int] | np.ndarray,
    score: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Compute threshold-free ROC and Precision-Recall curves and AUCs."""
    y_arr, s_arr = _to_binary_and_scores(y_true, score)
    n_pos = int(np.sum(y_arr == 1))
    prevalence = float(n_pos / len(y_arr))

    if n_pos == 0 or n_pos == len(y_arr):
        roc_auc = float("nan")
        fpr = np.array([0.0, 1.0], dtype=float)
        tpr = np.array([0.0, 1.0], dtype=float)
        roc_t = np.array([np.inf, -np.inf], dtype=float)
        pr_auc = float("nan") if n_pos == 0 else 1.0
        prec = np.array([prevalence, 1.0], dtype=float)
        rec = np.array([1.0 if n_pos > 0 else 0.0, 0.0], dtype=float)
        pr_t = np.array([float(np.min(s_arr))], dtype=float)
    else:
        roc_auc = float(roc_auc_score(y_arr, s_arr))
        fpr, tpr, roc_t = roc_curve(y_arr, s_arr)
        pr_auc = float(average_precision_score(y_arr, s_arr))
        prec, rec, pr_t = precision_recall_curve(y_arr, s_arr)

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "roc_curve": {"fpr": fpr, "tpr": tpr, "thresholds": roc_t},
        "pr_curve": {"precision": prec, "recall": rec, "thresholds": pr_t},
        "prevalence": prevalence,
    }


def calibration_metrics(
    y_true: Sequence[int] | np.ndarray,
    score: Sequence[float] | np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Brier score, log loss, expected calibration error (ECE), and bin stats."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}.")
    y_arr, s_arr = _to_binary_and_scores(y_true, score)
    s_clipped = np.clip(s_arr, 0.0, 1.0)

    brier = float(brier_score_loss(y_arr, s_clipped))
    ll = float(sk_log_loss(y_arr, np.clip(s_clipped, 1e-15, 1.0 - 1e-15), labels=[0, 1]))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n_total = len(y_arr)
    ece = 0.0
    bin_stats: list[dict[str, float | int]] = []

    for i in range(n_bins):
        low = float(edges[i])
        high = float(edges[i + 1])
        if i < n_bins - 1:
            mask = (s_clipped >= low) & (s_clipped < high)
        else:
            mask = (s_clipped >= low) & (s_clipped <= high)

        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(s_clipped[mask]))
            frac_pos = float(np.mean(y_arr[mask]))
            gap = abs(frac_pos - mean_conf)
            ece += (count / n_total) * gap
        else:
            mean_conf = float("nan")
            frac_pos = float("nan")
            gap = float("nan")

        bin_stats.append(
            {
                "bin_index": i,
                "bin_lower": low,
                "bin_upper": high,
                "count": count,
                "mean_confidence": mean_conf,
                "fraction_positives": frac_pos,
                "abs_gap": gap,
            }
        )

    return {
        "brier": brier,
        "log_loss": ll,
        "ece": float(ece),
        "bin_stats": bin_stats,
    }


def count_metrics(
    true_counts: Sequence[float] | np.ndarray,
    pred_counts: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Compute screenshot-level dark-pattern counting metrics."""
    t_arr = np.asarray(true_counts, dtype=float).ravel()
    p_arr = np.asarray(pred_counts, dtype=float).ravel()
    if len(t_arr) == 0:
        raise ValueError("true_counts and pred_counts must be non-empty.")
    if len(t_arr) != len(p_arr):
        raise ValueError(f"Length mismatch: {len(t_arr)} != {len(p_arr)}.")

    diff = p_arr - t_arr
    abs_err = np.abs(diff)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    bias = float(np.mean(diff))
    exact_accuracy = float(np.mean(abs_err <= 1e-9))
    within_one_accuracy = float(np.mean(abs_err <= 1.0 + 1e-9))
    zero_baseline_mae = float(np.mean(np.abs(t_arr)))

    if zero_baseline_mae > 0.0:
        skill_score = float(1.0 - mae / zero_baseline_mae)
    else:
        skill_score = 0.0 if mae == 0.0 else float("nan")

    if len(t_arr) >= 2 and np.std(t_arr) > 0.0 and np.std(p_arr) > 0.0:
        pearson_r = float(stats.pearsonr(t_arr, p_arr).statistic)
        spearman_r = float(stats.spearmanr(t_arr, p_arr).statistic)
    else:
        pearson_r = float("nan")
        spearman_r = float("nan")

    return {
        "mae": mae,
        "rmse": rmse,
        "bias": bias,
        "exact_accuracy": exact_accuracy,
        "within_one_accuracy": within_one_accuracy,
        "zero_baseline_mae": zero_baseline_mae,
        "skill_score": skill_score,
        "pearson_r": pearson_r,
        "spearman_r": spearman_r,
    }


def presence_metrics(
    true_counts: Sequence[float] | np.ndarray,
    pred_counts: Sequence[float] | np.ndarray,
) -> dict[str, float]:
    """Treat 'at least one dark pattern on screen' as binary presence detection."""
    t_arr = np.asarray(true_counts, dtype=float).ravel()
    p_arr = np.asarray(pred_counts, dtype=float).ravel()
    if len(t_arr) == 0:
        raise ValueError("true_counts and pred_counts must be non-empty.")
    if len(t_arr) != len(p_arr):
        raise ValueError(f"Length mismatch: {len(t_arr)} != {len(p_arr)}.")

    y_true = (t_arr > 0).astype(int)
    y_pred = (p_arr > 0).astype(int)
    lm = line_metrics(y_true, y_pred, threshold=0.5)
    return {
        "precision": float(lm["precision"]),
        "recall": float(lm["recall"]),
        "f1": float(lm["f1"]),
        "accuracy": float(lm["accuracy"]),
        "prevalence": float(lm["prevalence"]),
    }


def _infer_length(data: Any) -> int:
    if isinstance(data, pd.DataFrame):
        return len(data)
    if isinstance(data, dict):
        for v in data.values():
            return len(v)
        raise ValueError("data dict must not be empty.")
    if isinstance(data, tuple):
        if len(data) == 0:
            raise ValueError("data tuple must not be empty.")
        return len(data[0])
    return len(data)


def _slice_data(data: Any, idx: np.ndarray, n_rows: int) -> Any:
    if isinstance(data, pd.DataFrame):
        return data.iloc[idx]
    if isinstance(data, dict):
        return {
            k: (np.asarray(v)[idx] if hasattr(v, "__len__") and len(v) == n_rows else v)
            for k, v in data.items()
        }
    if isinstance(data, tuple):
        return tuple(
            np.asarray(x)[idx] if hasattr(x, "__len__") and len(x) == n_rows else x
            for x in data
        )
    return np.asarray(data)[idx]


def _resolve_groups(data: Any, group: Any, n_rows: int) -> list[np.ndarray]:
    if group is None:
        g_arr = np.arange(n_rows)
    elif isinstance(group, str) and isinstance(data, pd.DataFrame):
        g_arr = data[group].to_numpy()
    elif isinstance(group, str) and isinstance(data, dict):
        g_arr = np.asarray(data[group])
    else:
        g_arr = np.asarray(group)

    if len(g_arr) != n_rows:
        raise ValueError(f"group length ({len(g_arr)}) != data length ({n_rows}).")

    _, inv = np.unique(g_arr, return_inverse=True)
    n_groups = int(np.max(inv)) + 1
    return [np.flatnonzero(inv == k) for k in range(n_groups)]


def bootstrap_ci(
    fn: Callable[[Any], float],
    data: Any,
    group: Any = None,
    n: int = 2000,
    seed: int = 0,
) -> dict[str, float | int]:
    """Cluster-bootstrap 95% confidence interval by group (e.g. screenshot/image_id)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    n_rows = _infer_length(data)
    if n_rows == 0:
        raise ValueError("data must be non-empty.")

    group_indices = _resolve_groups(data, group, n_rows)
    n_groups = len(group_indices)
    point_estimate = float(fn(data))

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n, dtype=float)
    for i in range(n):
        chosen = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_indices[c] for c in chosen])
        boot_vals[i] = float(fn(_slice_data(data, idx, n_rows)))

    valid = boot_vals[np.isfinite(boot_vals)]
    if len(valid) > 0:
        ci_low, ci_high = np.percentile(valid, [2.5, 97.5])
    else:
        ci_low, ci_high = float("nan"), float("nan")

    return {
        "point_estimate": point_estimate,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "n_boot": int(n),
    }


def paired_bootstrap(
    fn: Callable[[Any], float],
    data_a: Any,
    data_b: Any,
    group: Any = None,
    n: int = 2000,
    seed: int = 0,
) -> dict[str, float]:
    """Paired cluster-bootstrap test comparing fn(data_a) - fn(data_b)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    n_a = _infer_length(data_a)
    n_b = _infer_length(data_b)
    if n_a == 0 or n_a != n_b:
        raise ValueError(f"data_a ({n_a}) and data_b ({n_b}) must be non-empty and equal length.")

    group_indices = _resolve_groups(data_a, group, n_a)
    n_groups = len(group_indices)
    diff = float(fn(data_a) - fn(data_b))

    rng = np.random.default_rng(seed)
    diffs = np.empty(n, dtype=float)
    for i in range(n):
        chosen = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([group_indices[c] for c in chosen])
        val_a = float(fn(_slice_data(data_a, idx, n_a)))
        val_b = float(fn(_slice_data(data_b, idx, n_b)))
        diffs[i] = val_a - val_b

    valid = diffs[np.isfinite(diffs)]
    if len(valid) > 0:
        ci_low, ci_high = np.percentile(valid, [2.5, 97.5])
        n_pos = int(np.sum(valid >= 0.0))
        n_neg = int(np.sum(valid <= 0.0))
        p_value = float(min(1.0, 2.0 * (min(n_pos, n_neg) + 1) / (len(valid) + 1)))
    else:
        ci_low, ci_high, p_value = float("nan"), float("nan"), float("nan")

    return {
        "diff": diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
    }


def threshold_sweep(
    y_true: Sequence[int] | np.ndarray,
    score: Sequence[float] | np.ndarray,
    thresholds: Sequence[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute line_metrics across a grid of decision thresholds."""
    y_arr, s_arr = _to_binary_and_scores(y_true, score)
    if thresholds is None:
        thresh_grid = np.round(np.linspace(0.01, 0.99, 99), 4)
    else:
        thresh_grid = np.asarray(thresholds, dtype=float)

    rows = []
    for t in thresh_grid:
        row = {"threshold": float(t)}
        row.update(line_metrics(y_arr, s_arr, threshold=float(t)))
        rows.append(row)
    return pd.DataFrame(rows)


def pick_operating_points(
    y_true: Sequence[int] | np.ndarray,
    score: Sequence[float] | np.ndarray,
) -> dict[str, dict[str, float | int] | str]:
    """Select max-F1, high-precision (>=0.90), and high-recall (>=0.90) operating points."""
    y_arr, s_arr = _to_binary_and_scores(y_true, score)
    n_pos = int(np.sum(y_arr == 1))
    if n_pos == 0:
        return {
            "max_f1": "not reachable",
            "high_precision": "not reachable",
            "high_recall": "not reachable",
        }

    prec, rec, thresh = precision_recall_curve(y_arr, s_arr)
    # precision_recall_curve returns N+1 P/R values and N thresholds; entry i corresponds to score >= thresh[i]
    p_t = prec[:-1]
    r_t = rec[:-1]
    denom = p_t + r_t
    f1_t = np.divide(2.0 * p_t * r_t, denom, out=np.zeros_like(denom, dtype=float), where=denom > 0)

    def _op_dict(t_val: float) -> dict[str, float | int]:
        out: dict[str, float | int] = {"threshold": float(t_val)}
        out.update(line_metrics(y_arr, s_arr, threshold=float(t_val)))
        return out

    # max_f1: highest F1, tie-break by larger threshold
    best_f1_val = float(np.max(f1_t))
    max_f1_candidates = np.flatnonzero(np.isclose(f1_t, best_f1_val, atol=1e-12))
    idx_f1 = int(max_f1_candidates[-1])  # thresholds from precision_recall_curve are ascending
    max_f1_res = _op_dict(float(thresh[idx_f1]))

    # high_precision: precision >= 0.90 and recall > 0 (at least 1 TP), maximize recall then F1 then threshold
    hp_mask = (p_t >= 0.90 - 1e-12) & (r_t > 0.0)
    if np.any(hp_mask):
        hp_indices = np.flatnonzero(hp_mask)
        best_hp_idx = int(
            max(hp_indices, key=lambda i: (round(float(r_t[i]), 12), round(float(f1_t[i]), 12), float(thresh[i])))
        )
        high_prec_res: dict[str, float | int] | str = _op_dict(float(thresh[best_hp_idx]))
    else:
        high_prec_res = "not reachable"

    # high_recall: recall >= 0.90, maximize precision then F1 then threshold
    hr_mask = r_t >= 0.90 - 1e-12
    if np.any(hr_mask):
        hr_indices = np.flatnonzero(hr_mask)
        best_hr_idx = int(
            max(hr_indices, key=lambda i: (round(float(p_t[i]), 12), round(float(f1_t[i]), 12), float(thresh[i])))
        )
        high_rec_res: dict[str, float | int] | str = _op_dict(float(thresh[best_hr_idx]))
    else:
        high_rec_res = "not reachable"

    return {
        "max_f1": max_f1_res,
        "high_precision": high_prec_res,
        "high_recall": high_rec_res,
    }
