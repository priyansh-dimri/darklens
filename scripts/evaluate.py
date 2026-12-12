#!/usr/bin/env python3
"""Reusable evaluation, statistical CI, plotting, LaTeX table, and kappa helpers for DarkLens."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from darklens.counting import count_per_screenshot, merge_flagged_lines  # noqa: E402
from darklens.data import box_overlap_ios  # noqa: E402
from darklens.metrics import (  # noqa: E402
    bootstrap_ci,
    calibration_metrics,
    count_metrics,
    curve_metrics,
    line_metrics,
    pick_operating_points,
    presence_metrics,
    threshold_sweep,
)
from darklens.plots import (  # noqa: E402
    _save_fig_and_csv,
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_count_scatter_and_error,
    plot_roc_pr_curves,
    plot_score_distribution,
    plot_threshold_sweep,
)


def to_json_safe(obj: Any) -> Any:
    """Convert numpy/pandas/Path types recursively into JSON-serializable Python types."""
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [to_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if math.isnan(val) or math.isinf(val):
            return None
        return val
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    return obj


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write text to disk using a temporary sibling file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically write JSON to disk."""
    atomic_write_text(path, json.dumps(to_json_safe(data), indent=2) + "\n")


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    """Atomically write DataFrame to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


def _latex_escape(text: str) -> str:
    replacements = (
        ("\\", "\\textbackslash{}"),
        ("&", "\\&"),
        ("%", "\\%"),
        ("$", "\\$"),
        ("#", "\\#"),
        ("_", "\\_"),
        ("{", "\\{"),
        ("}", "\\}"),
    )
    out = text
    for old, new in replacements:
        out = out.replace(old, new)
    return out


def _format_cell(val: Any, float_digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "--"
    if pd.isna(val):
        return "--"
    if isinstance(val, (bool, np.bool_)):
        return "True" if bool(val) else "False"
    if isinstance(val, (int, np.integer)):
        return f"{int(val)}"
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        if abs(fval) >= 100.0:
            return f"{fval:.2f}"
        return f"{fval:.{float_digits}f}"
    return _latex_escape(str(val))


def df_to_latex(
    df: pd.DataFrame,
    caption: str,
    label: str,
    float_digits: int = 4,
    col_rename: Mapping[str, str] | None = None,
) -> str:
    """Render a DataFrame as a clean booktabs LaTeX table."""
    work = df.copy()
    if col_rename:
        work = work.rename(columns=dict(col_rename))

    aligns = []
    for col in work.columns:
        if pd.api.types.is_numeric_dtype(work[col]):
            aligns.append("r")
        else:
            aligns.append("l")
    col_spec = "".join(aligns)

    headers = " & ".join(_latex_escape(str(c)) for c in work.columns) + " \\\\"
    lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        headers,
        "\\midrule",
    ]
    for _, row in work.iterrows():
        cells = " & ".join(_format_cell(row[c], float_digits=float_digits) for c in work.columns)
        lines.append(f"{cells} \\\\")
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\end{table}",
            "",
        ]
    )
    return "\n".join(lines)


def write_table_csv_and_tex(
    df: pd.DataFrame,
    csv_path: Path,
    tex_path: Path,
    caption: str,
    label: str,
    float_digits: int = 4,
    col_rename: Mapping[str, str] | None = None,
) -> tuple[Path, Path]:
    """Write both CSV and LaTeX (.tex) representations of a table."""
    atomic_write_csv(df, csv_path)
    tex = df_to_latex(df, caption=caption, label=label, float_digits=float_digits, col_rename=col_rename)
    atomic_write_text(tex_path, tex)
    return csv_path, tex_path


def _pr_auc_fn(sub: pd.DataFrame) -> float:
    if sub["y_true"].nunique() < 2:
        return float("nan")
    return float(curve_metrics(sub["y_true"].to_numpy(), sub["score"].to_numpy())["pr_auc"])


def _roc_auc_fn(sub: pd.DataFrame) -> float:
    if sub["y_true"].nunique() < 2:
        return float("nan")
    return float(curve_metrics(sub["y_true"].to_numpy(), sub["score"].to_numpy())["roc_auc"])


def evaluate_line_predictions(
    df: pd.DataFrame,
    threshold: float = 0.5,
    bootstrap_group: str | None = None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Compute complete line-level metrics, calibration, operating points, and 95% CIs."""
    y_true = df["y_true"].to_numpy(dtype=int)
    scores = df["score"].to_numpy(dtype=float)

    curves = curve_metrics(y_true, scores)
    line_t = line_metrics(y_true, scores, threshold=float(threshold))
    line_05 = line_metrics(y_true, scores, threshold=0.5)
    cal = calibration_metrics(y_true, scores, n_bins=10)
    ops = pick_operating_points(y_true, scores)

    def _f1_t_fn(sub: pd.DataFrame) -> float:
        return float(line_metrics(sub["y_true"].to_numpy(), sub["score"].to_numpy(), threshold=float(threshold))["f1"])

    def _f1_05_fn(sub: pd.DataFrame) -> float:
        return float(line_metrics(sub["y_true"].to_numpy(), sub["score"].to_numpy(), threshold=0.5)["f1"])

    group_arg = bootstrap_group if (bootstrap_group and bootstrap_group in df.columns) else None
    pr_ci = bootstrap_ci(_pr_auc_fn, df, group=group_arg, n=n_boot, seed=seed)
    roc_ci = bootstrap_ci(_roc_auc_fn, df, group=group_arg, n=n_boot, seed=seed)
    f1_t_ci = bootstrap_ci(_f1_t_fn, df, group=group_arg, n=n_boot, seed=seed)
    f1_05_ci = bootstrap_ci(_f1_05_fn, df, group=group_arg, n=n_boot, seed=seed)

    return {
        "n_samples": int(len(df)),
        "n_pos": int(np.sum(y_true == 1)),
        "prevalence": float(np.mean(y_true)),
        "threshold": float(threshold),
        "pr_auc": float(curves["pr_auc"]),
        "roc_auc": float(curves["roc_auc"]),
        "line_at_t": line_t,
        "line_at_0_5": line_05,
        "calibration": cal,
        "operating_points": ops,
        "ci_95": {
            "pr_auc": pr_ci,
            "roc_auc": roc_ci,
            "f1_at_t": f1_t_ci,
            "f1_at_0_5": f1_05_ci,
        },
    }


def evaluate_screenshot_counting(
    lines_df: pd.DataFrame,
    true_counts: Mapping[str, int],
    t: float,
    g: float | None,
    n_boot: int = 2000,
    seed: int = 0,
) -> dict[str, Any]:
    """Evaluate screenshot-level counting and presence detection with 95% bootstrap CIs."""
    image_ids = sorted(true_counts.keys())
    if g is None:
        pred_map = {
            img_id: int(sum(1 for s in lines_df.loc[lines_df["image_id"] == img_id, "score"] if float(s) >= float(t)))
            for img_id in image_ids
        }
    else:
        pred_map = count_per_screenshot(lines_df, t=float(t), g=float(g), image_ids=image_ids)

    no_merge_map = {
        img_id: int(sum(1 for s in lines_df.loc[lines_df["image_id"] == img_id, "score"] if float(s) >= float(t)))
        for img_id in image_ids
    }

    per_img_df = pd.DataFrame(
        {
            "image_id": image_ids,
            "true_count": [int(true_counts[k]) for k in image_ids],
            "pred_count": [int(pred_map.get(k, 0)) for k in image_ids],
            "no_merge_count": [int(no_merge_map.get(k, 0)) for k in image_ids],
        }
    )
    per_img_df["error"] = per_img_df["pred_count"] - per_img_df["true_count"]
    per_img_df["abs_error"] = per_img_df["error"].abs()

    y_tc = per_img_df["true_count"].to_numpy(dtype=float)
    y_pc = per_img_df["pred_count"].to_numpy(dtype=float)
    y_nm = per_img_df["no_merge_count"].to_numpy(dtype=float)

    cm = count_metrics(y_tc, y_pc)
    nm_cm = count_metrics(y_tc, y_nm)
    pm = presence_metrics(y_tc, y_pc)

    def _mae_fn(sub: pd.DataFrame) -> float:
        return float(count_metrics(sub["true_count"].to_numpy(), sub["pred_count"].to_numpy())["mae"])

    def _pres_f1_fn(sub: pd.DataFrame) -> float:
        if (sub["true_count"] > 0).nunique() < 1:
            return float("nan")
        return float(presence_metrics(sub["true_count"].to_numpy(), sub["pred_count"].to_numpy())["f1"])

    mae_ci = bootstrap_ci(_mae_fn, per_img_df, group=None, n=n_boot, seed=seed)
    pres_f1_ci = bootstrap_ci(_pres_f1_fn, per_img_df, group=None, n=n_boot, seed=seed)

    return {
        "n_screenshots": int(len(image_ids)),
        "t": float(t),
        "g": None if g is None else float(g),
        "count": cm,
        "no_merge_count": nm_cm,
        "presence": pm,
        "ci_95": {
            "count_mae": mae_ci,
            "presence_f1": pres_f1_ci,
        },
        "per_image": per_img_df.to_dict(orient="records"),
    }


def evaluate_per_category_contextdp(
    lines_df: pd.DataFrame,
    coco_anns_by_img: Mapping[int, list[dict[str, Any]]],
    cat_map: Mapping[int, str],
    split_df: pd.DataFrame,
    target_categories: Sequence[str],
    t: float,
    tier_name: str,
) -> pd.DataFrame:
    """Compute per-category line recall, box recall, OCR box coverage, and 1-vs-neg PR-AUC."""
    neg_lines = lines_df[lines_df["y_true"] == 0]
    img_id_to_coco = {str(r["image_id"]): int(r["coco_image_id"]) for _, r in split_df.iterrows()}

    lines_by_img: dict[str, list[dict[str, Any]]] = {}
    for row in lines_df.to_dict(orient="records"):
        lines_by_img.setdefault(str(row["image_id"]), []).append(row)

    rows: list[dict[str, Any]] = []
    for cat in sorted(target_categories):
        cat_lines = lines_df[(lines_df["y_true"] == 1) & (lines_df["category"] == cat)]
        n_lines = int(len(cat_lines))
        tp = int((cat_lines["score"] >= float(t)).sum()) if n_lines > 0 else 0
        fn = n_lines - tp
        line_recall = float(tp / n_lines) if n_lines > 0 else float("nan")
        mean_score = float(cat_lines["score"].mean()) if n_lines > 0 else float("nan")

        if n_lines > 0 and len(neg_lines) > 0:
            sub = pd.concat([cat_lines, neg_lines], ignore_index=True)
            one_vs_neg_ap = float(curve_metrics(sub["y_true"].to_numpy(), sub["score"].to_numpy())["pr_auc"])
        else:
            one_vs_neg_ap = float("nan")

        n_boxes = 0
        n_boxes_ocr = 0
        n_boxes_detected = 0
        for img_id, coco_id in img_id_to_coco.items():
            anns = [a for a in coco_anns_by_img.get(coco_id, []) if cat_map.get(int(a["category_id"])) == cat]
            if not anns:
                continue
            img_lines = lines_by_img.get(img_id, [])
            for a in anns:
                n_boxes += 1
                abox = a["bbox"]
                gx, gy, gw, gh = abox
                overlapping = []
                for ln in img_lines:
                    lbox = [float(ln["bbox_x"]), float(ln["bbox_y"]), float(ln["bbox_w"]), float(ln["bbox_h"])]
                    cx, cy = lbox[0] + lbox[2] / 2.0, lbox[1] + lbox[3] / 2.0
                    in_center = (gx <= cx <= gx + gw) and (gy <= cy <= gy + gh)
                    if in_center or box_overlap_ios(lbox, abox) >= 0.3:
                        overlapping.append(ln)
                if overlapping:
                    n_boxes_ocr += 1
                    if any(float(ln["score"]) >= float(t) for ln in overlapping):
                        n_boxes_detected += 1

        ocr_cov = float(n_boxes_ocr / n_boxes) if n_boxes > 0 else float("nan")
        box_recall = float(n_boxes_detected / n_boxes) if n_boxes > 0 else float("nan")
        rows.append(
            {
                "tier": tier_name,
                "category": cat,
                "n_boxes": n_boxes,
                "n_boxes_ocr_covered": n_boxes_ocr,
                "ocr_box_coverage": ocr_cov,
                "n_boxes_detected": n_boxes_detected,
                "box_recall": box_recall,
                "n_lines": n_lines,
                "tp": tp,
                "fn": fn,
                "line_recall": line_recall,
                "one_vs_neg_pr_auc": one_vs_neg_ap,
                "mean_score": mean_score,
            }
        )
    return pd.DataFrame(rows)


def evaluate_per_category_d1(
    lines_df: pd.DataFrame,
    d1_sub_df: pd.DataFrame,
    threshold: float,
    tier_name: str,
) -> pd.DataFrame:
    """Compute per-category line recall and 1-vs-neg PR-AUC on D1 split."""
    merged = lines_df.merge(
        d1_sub_df[["row_id", "category_merged"]].assign(row_id=d1_sub_df["row_id"].astype(int)),
        left_on="line_id",
        right_on="row_id",
        how="left",
    )
    neg = merged[merged["y_true"] == 0]
    cats = sorted(c for c in merged.loc[merged["y_true"] == 1, "category_merged"].dropna().unique())
    rows: list[dict[str, Any]] = []
    for cat in cats:
        pos = merged[(merged["y_true"] == 1) & (merged["category_merged"] == cat)]
        n_lines = int(len(pos))
        tp = int((pos["score"] >= float(threshold)).sum()) if n_lines > 0 else 0
        fn = n_lines - tp
        sub = pd.concat([pos, neg], ignore_index=True)
        ap = float(curve_metrics(sub["y_true"].to_numpy(), sub["score"].to_numpy())["pr_auc"]) if n_lines > 0 else float("nan")
        rows.append(
            {
                "tier": tier_name,
                "category": cat,
                "n_lines": n_lines,
                "tp": tp,
                "fn": fn,
                "recall": float(tp / n_lines) if n_lines > 0 else float("nan"),
                "one_vs_neg_pr_auc": ap,
                "mean_score": float(pos["score"].mean()) if n_lines > 0 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def cohen_kappa_binary(y_a: Sequence[int], y_b: Sequence[int]) -> float:
    """Compute Cohen's kappa between two binary label sequences."""
    a = np.asarray(y_a, dtype=int)
    b = np.asarray(y_b, dtype=int)
    if len(a) == 0 or len(a) != len(b):
        raise ValueError("Label sequences must be non-empty and equal length.")
    n = float(len(a))
    po = float(np.sum(a == b)) / n
    pa1 = float(np.sum(a == 1)) / n
    pb1 = float(np.sum(b == 1)) / n
    pe = pa1 * pb1 + (1.0 - pa1) * (1.0 - pb1)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return float((po - pe) / (1.0 - pe))


def compute_labeller_kappa(
    labels_dir_a: Path,
    labels_dir_b: Path,
    ocr_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute double-labeller Cohen's kappa at screenshot-presence and OCR-line levels."""
    files_a = {p.relative_to(labels_dir_a).as_posix(): p for p in labels_dir_a.rglob("*.json")}
    files_b = {p.relative_to(labels_dir_b).as_posix(): p for p in labels_dir_b.rglob("*.json")}
    shared = sorted(set(files_a.keys()) & set(files_b.keys()))
    if not shared:
        raise FileNotFoundError(f"No shared label JSONs between {labels_dir_a} and {labels_dir_b}")

    pres_a: list[int] = []
    pres_b: list[int] = []
    line_a: list[int] = []
    line_b: list[int] = []
    count_diffs: list[int] = []

    for rel in shared:
        da = json.loads(files_a[rel].read_text(encoding="utf-8"))
        db = json.loads(files_b[rel].read_text(encoding="utf-8"))
        ia = da.get("instances", [])
        ib = db.get("instances", [])
        pres_a.append(1 if len(ia) > 0 else 0)
        pres_b.append(1 if len(ib) > 0 else 0)
        count_diffs.append(abs(len(ia) - len(ib)))

        if ocr_dir is not None and (ocr_dir / rel).exists():
            ocr_data = json.loads((ocr_dir / rel).read_text(encoding="utf-8"))
            lids_a = {int(lid) for inst in ia for lid in inst.get("line_ids", [])}
            lids_b = {int(lid) for inst in ib for lid in inst.get("line_ids", [])}
            for ln in ocr_data.get("lines", []):
                lid = int(ln["line_id"])
                line_a.append(1 if lid in lids_a else 0)
                line_b.append(1 if lid in lids_b else 0)

    out: dict[str, Any] = {
        "n_shared_screens": len(shared),
        "screen_presence_kappa": cohen_kappa_binary(pres_a, pres_b),
        "screen_presence_agreement": float(np.mean(np.asarray(pres_a) == np.asarray(pres_b))),
        "mean_abs_count_diff": float(np.mean(count_diffs)),
    }
    if line_a:
        out["n_shared_ocr_lines"] = len(line_a)
        out["line_kappa"] = cohen_kappa_binary(line_a, line_b)
        out["line_agreement"] = float(np.mean(np.asarray(line_a) == np.asarray(line_b)))
    return out


def plot_run_figures(
    run_dir: Path,
    lines_df: pd.DataFrame,
    threshold: float,
    model_label: str,
    true_counts: Mapping[str, int] | None = None,
    pred_counts: Mapping[str, int] | None = None,
    operating_points: Mapping[str, Any] | None = None,
    title_prefix: str = "",
) -> list[tuple[Path, Path]]:
    """Generate standard per-run PNG (>=200 dpi) + CSV figures inside run_dir/figures/."""
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    y_true = lines_df["y_true"].to_numpy(dtype=int)
    scores = lines_df["score"].to_numpy(dtype=float)

    outputs: list[tuple[Path, Path]] = []
    outputs.append(
        plot_confusion_matrix(
            y_true,
            scores,
            fig_dir / "confusion_matrix",
            threshold=float(threshold),
            title=f"{title_prefix} Confusion Matrix (t={threshold:g})".strip(),
        )
    )
    outputs.append(
        plot_roc_pr_curves(
            {model_label: (y_true, scores)},
            fig_dir / "roc_pr_curves",
            title=f"{title_prefix} ROC & PR Curves".strip(),
        )
    )
    outputs.append(
        plot_score_distribution(
            y_true,
            scores,
            fig_dir / "score_dist",
            threshold=float(threshold),
            title=f"{title_prefix} Score Distribution".strip(),
        )
    )
    sweep_df = threshold_sweep(y_true, scores)
    outputs.append(
        plot_threshold_sweep(
            sweep_df,
            fig_dir / "threshold_sweep",
            operating_points=operating_points,
            title=f"{title_prefix} Threshold Sweep".strip(),
        )
    )
    outputs.append(
        plot_calibration_curve(
            {model_label: (y_true, scores)},
            fig_dir / "calibration_curve",
            title=f"{title_prefix} Calibration Curve".strip(),
        )
    )
    if true_counts is not None and pred_counts is not None:
        ids = sorted(true_counts.keys())
        tc = [int(true_counts[k]) for k in ids]
        pc = [int(pred_counts.get(k, 0)) for k in ids]
        outputs.append(
            plot_count_scatter_and_error(
                tc,
                pc,
                fig_dir / "count_scatter",
                title=f"{title_prefix} Screenshot Count Accuracy".strip(),
            )
        )
    return outputs


def plot_contextdp_per_category_bars(
    per_cat_df: pd.DataFrame,
    out_path: Path,
    dpi: int = 200,
) -> tuple[Path, Path]:
    """Plot per-category line recall and box recall across frozen tiers (fig_09)."""
    cats = sorted(per_cat_df["category"].unique().tolist())
    tiers = [t for t in ("classical", "charcnn", "transformer") if t in set(per_cat_df["tier"])]
    tier_labels = {"classical": "Tier A (Classical)", "charcnn": "Tier B (CharCNN)", "transformer": "Tier C (DistilBERT)"}
    colors = {"classical": "#1f77b4", "charcnn": "#ff7f0e", "transformer": "#2ca02c"}

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6), sharey=True)
    x = np.arange(len(cats), dtype=float)
    width = 0.8 / max(len(tiers), 1)

    for panel_ax, metric_col, subtitle in [
        (axes[0], "line_recall", "OCR-Line Recall per Category (at frozen t)"),
        (axes[1], "box_recall", "GT-Box Recall per Category (at frozen t)"),
    ]:
        for i, tier in enumerate(tiers):
            sub = per_cat_df[per_cat_df["tier"] == tier].set_index("category")
            vals = [float(sub.loc[c, metric_col]) if c in sub.index and pd.notna(sub.loc[c, metric_col]) else 0.0 for c in cats]
            offset = (i - 0.5 * (len(tiers) - 1)) * width
            bars = panel_ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=tier_labels.get(tier, tier),
                color=colors.get(tier),
            )
            for bar, v in zip(bars, vals):
                panel_ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    bar.get_height() + 0.015,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
        panel_ax.set_xticks(x, labels=[c.replace(" MESSAGE", "") for c in cats], rotation=22, ha="right")
        panel_ax.set_ylim(0.0, 1.12)
        panel_ax.set_title(subtitle)
        panel_ax.grid(axis="y", alpha=0.25)
        panel_ax.legend(loc="upper right", fontsize=8)

    axes[0].set_ylabel("Recall")
    fig.suptitle("ContextDP-test Per-Category Detection Recall", fontsize=12)
    fig.tight_layout()
    return _save_fig_and_csv(fig, per_cat_df, out_path, dpi=dpi)


def plot_learning_curves_summary(
    tier_b_csv: Path,
    tier_c_csv: Path,
    out_path: Path,
    dpi: int = 200,
) -> tuple[Path, Path]:
    """Plot Tier B & Tier C validation/training learning curves side by side (fig_03)."""
    df_b = pd.read_csv(tier_b_csv, encoding="utf-8").assign(tier="Tier B (CharCNN)")
    df_c = pd.read_csv(tier_c_csv, encoding="utf-8").assign(tier="Tier C (DistilBERT)")
    combined = pd.concat([df_b, df_c], ignore_index=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    for ax, sub, title in [
        (axes[0], df_b, "Tier B: CharCNN (best seed=1)"),
        (axes[1], df_c, "Tier C: DistilBERT (seed=0)"),
    ]:
        ep = sub["epoch"].to_numpy(dtype=float)
        ax.plot(ep, sub["train_loss"], marker="o", markersize=4, label="Train Loss")
        ax.plot(ep, sub["val_loss"], marker="s", markersize=4, label="D1-val Loss")
        ax2 = ax.twinx()
        ax2.plot(ep, sub["contextdp_val_pr_auc"], marker="^", linestyle="--", color="#2ca02c", label="ContextDP-val PR-AUC")
        ax2.set_ylabel("ContextDP-val PR-AUC", color="#2ca02c")
        ax2.set_ylim(0.0, 1.0)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3, fontsize=8)

    fig.suptitle("Training & Validation Learning Curves (Selected Neural Tiers)", fontsize=12)
    fig.tight_layout(rect=[0, 0.06, 1, 0.94])
    return _save_fig_and_csv(fig, combined, out_path, dpi=dpi)


def plot_runtime_latency_summary(
    df: pd.DataFrame,
    out_path: Path,
    dpi: int = 200,
) -> tuple[Path, Path]:
    """Plot inference latency (mean, p50, p95 ms/screenshot) and peak RSS memory (MB) (fig_15)."""
    plot_df = df.copy().reset_index(drop=True)
    labels = plot_df["component"].astype(str).tolist()
    x = np.arange(len(labels), dtype=float)
    width = 0.26

    fig, (ax_lat, ax_mem) = plt.subplots(1, 2, figsize=(12.0, 4.6))

    b_mean = ax_lat.bar(x - width, plot_df["mean_ms"], width=width, label="Mean", color="#4c78a8")
    b_p50 = ax_lat.bar(x, plot_df["p50_ms"], width=width, label="p50", color="#72b7b2")
    b_p95 = ax_lat.bar(x + width, plot_df["p95_ms"], width=width, label="p95", color="#e45756")

    for bars in (b_mean, b_p50, b_p95):
        for bar in bars:
            h = bar.get_height()
            ax_lat.text(
                bar.get_x() + bar.get_width() / 2.0,
                h * 1.12,
                f"{h:.1f}" if h < 100 else f"{h:.0f}",
                ha="center",
                va="bottom",
                fontsize=6.5,
                rotation=90,
            )

    ax_lat.set_xticks(x, labels=labels, rotation=22, ha="right")
    ax_lat.set_ylabel("Latency (ms / screenshot)")
    ax_lat.set_title("Per-Screenshot Inference Latency (ContextDP-test, CPU)")
    ax_lat.set_yscale("log")
    ax_lat.set_ylim(1.0, max(float(plot_df["p95_ms"].max()) * 5.5, 5000.0))
    ax_lat.legend(loc="upper left", fontsize=8)
    ax_lat.grid(axis="y", alpha=0.25)

    mem_vals = plot_df["peak_rss_mb"].to_numpy(dtype=float)
    b_mem = ax_mem.bar(x, mem_vals, width=0.55, color="#54a24b")
    for bar, val in zip(b_mem, mem_vals):
        ax_mem.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height(),
            f"{val:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax_mem.set_xticks(x, labels=labels, rotation=22, ha="right")
    ax_mem.set_ylabel("Peak RSS Memory (MB)")
    ax_mem.set_title("Isolated Component Peak RSS Memory")
    ax_mem.grid(axis="y", alpha=0.25)

    fig.suptitle("Runtime Latency & Peak Memory Footprint", fontsize=12)
    fig.tight_layout()
    return _save_fig_and_csv(fig, plot_df, out_path, dpi=dpi)


def main() -> int:
    parser = argparse.ArgumentParser(description="DarkLens reusable evaluation & kappa utility.")
    parser.add_argument("--kappa-a", type=str, default=None, help="First labeller directory for Cohen's kappa.")
    parser.add_argument("--kappa-b", type=str, default=None, help="Second labeller directory for Cohen's kappa.")
    parser.add_argument("--ocr-dir", type=str, default=None, help="Optional OCR JSON directory for line-level kappa.")
    args = parser.parse_args()

    if args.kappa_a and args.kappa_b:
        res = compute_labeller_kappa(
            Path(args.kappa_a),
            Path(args.kappa_b),
            ocr_dir=Path(args.ocr_dir) if args.ocr_dir else None,
        )
        print(json.dumps(res, indent=2))
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
