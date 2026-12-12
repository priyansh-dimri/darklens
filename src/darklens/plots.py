"""Publication-quality plotting helpers for DarkLens (PNG >=200 dpi + CSV beside each)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from darklens.metrics import calibration_metrics, count_metrics, curve_metrics, line_metrics

_MIN_DPI = 200


def _save_fig_and_csv(
    fig: plt.Figure,
    df: pd.DataFrame,
    out_path: str | Path,
    dpi: int = _MIN_DPI,
) -> tuple[Path, Path]:
    """Save figure as PNG (>=200 dpi) and its plotted data as CSV with identical stem."""
    target = Path(out_path)
    png_path = target.with_suffix(".png")
    csv_path = target.with_suffix(".csv")
    png_path.parent.mkdir(parents=True, exist_ok=True)

    effective_dpi = max(int(dpi), _MIN_DPI)
    tmp_png = png_path.with_name(f".{png_path.name}.tmp")
    tmp_csv = csv_path.with_name(f".{csv_path.name}.tmp")

    fig.savefig(tmp_png, format="png", dpi=effective_dpi, bbox_inches="tight")
    plt.close(fig)
    tmp_png.replace(png_path)

    df.to_csv(tmp_csv, index=False, encoding="utf-8")
    tmp_csv.replace(csv_path)
    return png_path, csv_path


def plot_confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    score_or_pred: Sequence[float] | np.ndarray,
    out_path: str | Path,
    threshold: float = 0.5,
    labels: tuple[str, str] = ("Not Dark", "Dark"),
    title: str = "Confusion Matrix",
    dpi: int = _MIN_DPI,
) -> tuple[Path, Path]:
    """Plot counts and row-normalized confusion matrix side by side."""
    m = line_metrics(y_true, score_or_pred, threshold=threshold)
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    panels = [
        (axes[0], cm, "Counts", "{:.0f}"),
        (axes[1], cm_norm, "Row-Normalised", "{:.3f}"),
    ]
    for ax, mat, sub_title, fmt in panels:
        im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=(np.max(cm) if fmt == "{:.0f}" else 1.0))
        ax.set_xticks([0, 1], labels=labels)
        ax.set_yticks([0, 1], labels=labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(sub_title)
        thresh_color = (np.max(mat) * 0.55) if np.max(mat) > 0 else 0.5
        for i in range(2):
            for j in range(2):
                val = mat[i, j]
                color = "white" if val > thresh_color else "black"
                ax.text(j, i, fmt.format(val), ha="center", va="center", color=color, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()

    rows = []
    for i, t_lbl in enumerate(labels):
        for j, p_lbl in enumerate(labels):
            rows.append(
                {
                    "true_label": t_lbl,
                    "pred_label": p_lbl,
                    "count": int(cm[i, j]),
                    "row_norm": float(cm_norm[i, j]),
                }
            )
    return _save_fig_and_csv(fig, pd.DataFrame(rows), out_path, dpi=dpi)


def plot_roc_pr_curves(
    curves_by_model: Mapping[str, Mapping[str, Any] | tuple[Sequence[int], Sequence[float]]],
    out_path: str | Path,
    title: str = "ROC and Precision-Recall Curves",
    dpi: int = _MIN_DPI,
) -> tuple[Path, Path]:
    """Plot ROC and PR curves (with prevalence baseline) for one or more models."""
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(10.5, 4.5))
    csv_rows: list[dict[str, Any]] = []
    prevalences: list[float] = []

    for model_name, item in curves_by_model.items():
        if isinstance(item, tuple) and len(item) == 2:
            cm = curve_metrics(item[0], item[1])
        else:
            cm = dict(item)

        roc = cm["roc_curve"]
        pr = cm["pr_curve"]
        roc_auc = float(cm["roc_auc"])
        pr_auc = float(cm["pr_auc"])
        prev = float(cm["prevalence"])
        prevalences.append(prev)

        fpr = np.asarray(roc["fpr"], dtype=float)
        tpr = np.asarray(roc["tpr"], dtype=float)
        rec = np.asarray(pr["recall"], dtype=float)
        prec = np.asarray(pr["precision"], dtype=float)

        ax_roc.plot(fpr, tpr, label=f"{model_name} (AUC={roc_auc:.3f})", linewidth=1.8)
        ax_pr.step(rec, prec, where="post", label=f"{model_name} (AP={pr_auc:.3f})", linewidth=1.8)

        for x, y in zip(fpr, tpr):
            csv_rows.append(
                {"model": model_name, "curve": "roc", "x": float(x), "y": float(y), "auc": roc_auc, "prevalence": prev}
            )
        for x, y in zip(rec, prec):
            csv_rows.append(
                {"model": model_name, "curve": "pr", "x": float(x), "y": float(y), "auc": pr_auc, "prevalence": prev}
            )

    ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.0, label="Chance (0.500)")
    ax_roc.set_xlabel("False Positive Rate")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title("ROC Curve")
    ax_roc.set_xlim(0.0, 1.0)
    ax_roc.set_ylim(0.0, 1.02)
    ax_roc.legend(loc="lower right", fontsize=8)
    ax_roc.grid(alpha=0.25)

    if prevalences:
        base_prev = float(np.mean(prevalences))
        ax_pr.axhline(base_prev, linestyle="--", color="gray", linewidth=1.0, label=f"No-skill ({base_prev:.3f})")
    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.set_title("Precision-Recall Curve")
    ax_pr.set_xlim(0.0, 1.0)
    ax_pr.set_ylim(0.0, 1.02)
    ax_pr.legend(loc="best", fontsize=8)
    ax_pr.grid(alpha=0.25)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return _save_fig_and_csv(fig, pd.DataFrame(csv_rows), out_path, dpi=dpi)


def plot_threshold_sweep(
    sweep_df: pd.DataFrame,
    out_path: str | Path,
    operating_points: Mapping[str, Any] | None = None,
    title: str = "Threshold Sweep",
    dpi: int = _MIN_DPI,
) -> tuple[Path, Path]:
    """Plot precision, recall, and F1 vs decision threshold with optional operating points."""
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    t = sweep_df["threshold"].to_numpy(dtype=float)
    ax.plot(t, sweep_df["precision"], label="Precision", linewidth=1.8)
    ax.plot(t, sweep_df["recall"], label="Recall", linewidth=1.8)
    ax.plot(t, sweep_df["f1"], label="F1", linewidth=2.0)

    df_out = sweep_df.copy()
    if operating_points:
        op_styles = {
            "max_f1": ("#2ca02c", "-", "max-F1"),
            "high_precision": ("#d62728", "--", "high-P (>=0.90)"),
            "high_recall": ("#9467bd", ":", "high-R (>=0.90)"),
        }
        for key, (color, ls, label) in op_styles.items():
            op = operating_points.get(key)
            if isinstance(op, Mapping) and "threshold" in op:
                op_t = float(op["threshold"])
                ax.axvline(op_t, color=color, linestyle=ls, linewidth=1.4, label=f"{label} @ {op_t:.3f}")

    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _save_fig_and_csv(fig, df_out, out_path, dpi=dpi)


def plot_score_distribution(
    y_true: Sequence[int] | np.ndarray,
    score: Sequence[float] | np.ndarray,
    out_path: str | Path,
    threshold: float | None = None,
    bins: int = 25,
    title: str = "Score Distribution by Class",
    dpi: int = _MIN_DPI,
) -> tuple[Path, Path]:
    """Plot predicted score histograms for negative and positive examples."""
    y_arr = np.asarray(y_true, dtype=int).ravel()
    s_arr = np.asarray(score, dtype=float).ravel()
    edges = np.linspace(0.0, 1.0, bins + 1)

    neg_scores = s_arr[y_arr == 0]
    pos_scores = s_arr[y_arr == 1]
    neg_counts, _ = np.histogram(neg_scores, bins=edges)
    pos_counts, _ = np.histogram(pos_scores, bins=edges)
    neg_dens, _ = np.histogram(neg_scores, bins=edges, density=True) if len(neg_scores) else (np.zeros(bins), edges)
    pos_dens, _ = np.histogram(pos_scores, bins=edges, density=True) if len(pos_scores) else (np.zeros(bins), edges)

    centers = 0.5 * (edges[:-1] + edges[1:])
    width = (edges[1] - edges[0]) * 0.9

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.bar(centers, neg_dens, width=width, alpha=0.5, label=f"Negative (n={len(neg_scores)})", color="#4c78a8")
    ax.bar(centers, pos_dens, width=width, alpha=0.55, label=f"Positive (n={len(pos_scores)})", color="#e45756")
    if threshold is not None:
        ax.axvline(float(threshold), color="black", linestyle="--", linewidth=1.4, label=f"Threshold={threshold:.3f}")
    ax.set_xlabel("Predicted Score")
    ax.set_ylabel("Density")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()

    df = pd.DataFrame(
        {
            "bin_lower": edges[:-1],
            "bin_upper": edges[1:],
            "bin_center": centers,
            "neg_count": neg_counts,
            "pos_count": pos_counts,
            "neg_density": neg_dens,
            "pos_density": pos_dens,
        }
    )
    return _save_fig_and_csv(fig, df, out_path, dpi=dpi)


def plot_calibration_curve(
    cal_or_models: Mapping[str, Any],
    out_path: str | Path,
    title: str = "Calibration Curve",
    dpi: int = _MIN_DPI,
) -> tuple[Path, Path]:
    """Plot empirical positive fraction vs mean predicted probability."""
    if "bin_stats" in cal_or_models:
        models: Mapping[str, Mapping[str, Any]] = {"model": cal_or_models}
    else:
        models = cal_or_models  # type: ignore[assignment]

    fig, ax = plt.subplots(figsize=(6.2, 5.5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.2, label="Perfect calibration")
    rows: list[dict[str, Any]] = []

    for name, item in models.items():
        if isinstance(item, tuple) and len(item) == 2:
            cal = calibration_metrics(item[0], item[1])
        else:
            cal = dict(item)
        brier = float(cal["brier"])
        ece = float(cal["ece"])
        bstats = pd.DataFrame(cal["bin_stats"])
        valid = bstats[bstats["count"] > 0]
        ax.plot(
            valid["mean_confidence"],
            valid["fraction_positives"],
            marker="o",
            linewidth=1.8,
            label=f"{name} (Brier={brier:.3f}, ECE={ece:.3f})",
        )
        for row in cal["bin_stats"]:
            rows.append({"model": name, "brier": brier, "ece": ece, **row})

    ax.set_xlabel("Mean Predicted Score")
    ax.set_ylabel("Empirical Positive Fraction")
    ax.set_title(title)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _save_fig_and_csv(fig, pd.DataFrame(rows), out_path, dpi=dpi)


def plot_category_bars(
    df: pd.DataFrame,
    out_path: str | Path,
    category_col: str = "category",
    metrics: Sequence[str] = ("precision", "recall", "f1"),
    ci_cols: tuple[str, str] | None = None,
    title: str = "Per-Category Performance",
    dpi: int = _MIN_DPI,
) -> tuple[Path, Path]:
    """Plot grouped bars for per-category or per-app metrics with optional 95% CI error bars."""
    plot_df = df.copy()
    cats = plot_df[category_col].astype(str).tolist()
    n_cats = len(cats)
    n_metrics = len(metrics)
    x = np.arange(n_cats, dtype=float)
    width = 0.8 / max(n_metrics, 1)

    fig, ax = plt.subplots(figsize=(max(7.0, 1.15 * n_cats), 4.6))
    for i, col in enumerate(metrics):
        vals = plot_df[col].to_numpy(dtype=float)
        offset = (i - 0.5 * (n_metrics - 1)) * width
        yerr = None
        if ci_cols is not None and n_metrics == 1 and ci_cols[0] in plot_df and ci_cols[1] in plot_df:
            low = np.maximum(0.0, vals - plot_df[ci_cols[0]].to_numpy(dtype=float))
            high = np.maximum(0.0, plot_df[ci_cols[1]].to_numpy(dtype=float) - vals)
            yerr = np.vstack([low, high])
        ax.bar(x + offset, vals, width=width * 0.92, label=col, yerr=yerr, capsize=3 if yerr is not None else 0)

    ax.set_xticks(x, labels=cats, rotation=25, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0.0, 1.05)
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return _save_fig_and_csv(fig, plot_df, out_path, dpi=dpi)


def plot_count_scatter_and_error(
    true_counts: Sequence[float] | np.ndarray,
    pred_counts: Sequence[float] | np.ndarray,
    out_path: str | Path,
    title: str = "Screenshot Count Accuracy",
    dpi: int = _MIN_DPI,
) -> tuple[Path, Path]:
    """Plot predicted vs true count scatter and count-error histogram side by side."""
    t_arr = np.asarray(true_counts, dtype=float).ravel()
    p_arr = np.asarray(pred_counts, dtype=float).ravel()
    err = p_arr - t_arr
    cm = count_metrics(t_arr, p_arr)

    rng = np.random.default_rng(0)
    jitter_t = t_arr + rng.uniform(-0.08, 0.08, size=len(t_arr))
    jitter_p = p_arr + rng.uniform(-0.08, 0.08, size=len(p_arr))
    lim = max(1.0, float(max(np.max(t_arr), np.max(p_arr))) + 0.5)

    fig, (ax_sc, ax_hist) = plt.subplots(1, 2, figsize=(10.0, 4.4))
    ax_sc.scatter(jitter_t, jitter_p, alpha=0.65, edgecolors="white", linewidth=0.5)
    ax_sc.plot([0, lim], [0, lim], linestyle="--", color="gray", label="y = x")
    ax_sc.set_xlim(-0.3, lim)
    ax_sc.set_ylim(-0.3, lim)
    ax_sc.set_xlabel("True Count")
    ax_sc.set_ylabel("Predicted Count")
    ax_sc.set_title(f"Scatter (MAE={cm['mae']:.2f}, r={cm['spearman_r']:.2f})")
    ax_sc.legend(loc="upper left", fontsize=8)
    ax_sc.grid(alpha=0.25)

    min_e = int(math.floor(np.min(err)))
    max_e = int(math.ceil(np.max(err)))
    bins = np.arange(min_e - 0.5, max_e + 1.5, 1.0)
    ax_hist.hist(err, bins=bins, color="#4c78a8", edgecolor="white", alpha=0.85)
    ax_hist.axvline(0.0, color="black", linestyle="--", linewidth=1.2)
    ax_hist.set_xlabel("Prediction Error (pred - true)")
    ax_hist.set_ylabel("Screenshots")
    ax_hist.set_title(f"Error Histogram (Bias={cm['bias']:.2f}, Exact={cm['exact_accuracy']:.2f})")
    ax_hist.grid(axis="y", alpha=0.25)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()

    df = pd.DataFrame(
        {
            "true_count": t_arr,
            "pred_count": p_arr,
            "error": err,
            "abs_error": np.abs(err),
        }
    )
    return _save_fig_and_csv(fig, df, out_path, dpi=dpi)


def plot_forest_ablation(
    df: pd.DataFrame,
    out_path: str | Path,
    label_col: str = "label",
    estimate_col: str = "estimate",
    ci_low_col: str = "ci_low",
    ci_high_col: str = "ci_high",
    baseline: float | None = None,
    xlabel: str = "Metric",
    title: str = "Model / Ablation Forest Plot",
    dpi: int = _MIN_DPI,
) -> tuple[Path, Path]:
    """Plot horizontal point estimates with 95% CI error bars."""
    plot_df = df.copy().reset_index(drop=True)
    y = np.arange(len(plot_df), dtype=float)
    est = plot_df[estimate_col].to_numpy(dtype=float)

    xerr = None
    if ci_low_col in plot_df.columns and ci_high_col in plot_df.columns:
        low = np.maximum(0.0, est - plot_df[ci_low_col].to_numpy(dtype=float))
        high = np.maximum(0.0, plot_df[ci_high_col].to_numpy(dtype=float) - est)
        xerr = np.vstack([low, high])

    fig, ax = plt.subplots(figsize=(7.5, max(3.2, 0.55 * len(plot_df) + 1.5)))
    ax.errorbar(est, y, xerr=xerr, fmt="o", color="#1f77b4", ecolor="#4c78a8", elinewidth=1.8, capsize=4)
    if baseline is not None:
        ax.axvline(float(baseline), color="gray", linestyle="--", linewidth=1.2, label=f"Baseline={baseline:.3f}")
        ax.legend(loc="best", fontsize=8)
    ax.set_yticks(y, labels=plot_df[label_col].astype(str).tolist())
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    return _save_fig_and_csv(fig, plot_df, out_path, dpi=dpi)


def plot_runtime_bar(
    df: pd.DataFrame,
    out_path: str | Path,
    label_col: str = "model",
    value_col: str = "runtime_sec",
    ylabel: str = "Runtime (s)",
    title: str = "Runtime Comparison",
    dpi: int = _MIN_DPI,
) -> tuple[Path, Path]:
    """Plot a bar chart of model training/inference runtimes or memory."""
    plot_df = df.copy().reset_index(drop=True)
    labels = plot_df[label_col].astype(str).tolist()
    vals = plot_df[value_col].to_numpy(dtype=float)
    x = np.arange(len(labels), dtype=float)

    fig, ax = plt.subplots(figsize=(max(6.5, 1.1 * len(labels)), 4.2))
    bars = ax.bar(x, vals, color="#4c78a8", width=0.6)
    for bar, val in zip(bars, vals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax.set_xticks(x, labels=labels, rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return _save_fig_and_csv(fig, plot_df, out_path, dpi=dpi)


def plot_learning_curves(
    history_df: pd.DataFrame,
    out_path: str | Path,
    epoch_col: str = "epoch",
    train_col: str = "train_loss",
    val_col: str = "val_loss",
    title: str = "Learning Curve",
    dpi: int = _MIN_DPI,
) -> tuple[Path, Path]:
    """Plot training and validation learning curves by epoch."""
    plot_df = history_df.copy()
    epochs = plot_df[epoch_col].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    if train_col in plot_df.columns:
        ax.plot(epochs, plot_df[train_col], marker="o", markersize=3, label=train_col)
    if val_col in plot_df.columns:
        ax.plot(epochs, plot_df[val_col], marker="s", markersize=3, label=val_col)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss / Metric")
    ax.set_title(title)
    ax.legend(loc="best", fontsize=8)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return _save_fig_and_csv(fig, plot_df, out_path, dpi=dpi)


def plot_error_gallery(
    items: Sequence[Mapping[str, Any]],
    out_path: str | Path,
    ncols: int = 4,
    title: str = "Annotated Error Gallery (TP green, FP red, FN blue)",
    dpi: int = _MIN_DPI,
) -> tuple[Path, Path]:
    """Render a grid gallery of annotated TP/FP/FN detections and save metadata CSV."""
    kind_colors = {"TP": "#2ca02c", "FP": "#d62728", "FN": "#1f77b4"}
    n_items = len(items)
    if n_items == 0:
        fig, ax = plt.subplots(figsize=(6.0, 3.0))
        ax.text(0.5, 0.5, "No items to display", ha="center", va="center")
        ax.axis("off")
        empty_df = pd.DataFrame(
            columns=["index", "kind", "image_id", "text", "score", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "image_path"]
        )
        return _save_fig_and_csv(fig, empty_df, out_path, dpi=dpi)

    cols = max(1, min(int(ncols), n_items))
    rows = int(math.ceil(n_items / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.0 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    csv_rows: list[dict[str, Any]] = []
    for idx, ax in enumerate(axes_flat):
        if idx >= n_items:
            ax.axis("off")
            continue
        item = items[idx]
        kind = str(item.get("kind", "TP")).upper()
        color = kind_colors.get(kind, "#333333")
        text = str(item.get("text", ""))
        score = item.get("score")
        image_id = str(item.get("image_id", ""))
        img_path = item.get("image_path")
        bbox = item.get("bbox")

        img_arr: np.ndarray | None = None
        if "image" in item and item["image"] is not None:
            img_arr = np.asarray(item["image"])
        elif img_path and Path(str(img_path)).exists():
            with Image.open(str(img_path)) as im:
                img_arr = np.asarray(im.convert("RGB"))

        if img_arr is not None:
            ax.imshow(img_arr)
            if bbox is not None and len(bbox) == 4:
                bx, by, bw, bh = [float(v) for v in bbox]
                rect = patches.Rectangle((bx, by), bw, bh, linewidth=2.0, edgecolor=color, facecolor="none")
                ax.add_patch(rect)
        else:
            ax.set_facecolor("#f5f5f5")
            ax.text(0.5, 0.5, text[:80], ha="center", va="center", wrap=True, fontsize=8)

        for spine in ax.spines.values():
            spine.set_edgecolor(color)
            spine.set_linewidth(2.2)
        ax.set_xticks([])
        ax.set_yticks([])

        score_str = f" ({float(score):.2f})" if score is not None and not pd.isna(score) else ""
        short_txt = (text[:36] + "...") if len(text) > 39 else text
        ax.set_title(f"[{kind}]{score_str} {short_txt}", fontsize=8, color=color)

        bx, by, bw, bh = (list(bbox) + [None, None, None, None])[:4] if bbox is not None else (None, None, None, None)
        csv_rows.append(
            {
                "index": idx,
                "kind": kind,
                "image_id": image_id,
                "text": text,
                "score": float(score) if score is not None and not pd.isna(score) else float("nan"),
                "bbox_x": bx,
                "bbox_y": by,
                "bbox_w": bw,
                "bbox_h": bh,
                "image_path": str(img_path) if img_path is not None else "",
            }
        )

    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return _save_fig_and_csv(fig, pd.DataFrame(csv_rows), out_path, dpi=dpi)
