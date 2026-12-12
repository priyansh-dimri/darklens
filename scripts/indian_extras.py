#!/usr/bin/env python3
"""Generate Phase 5D Indian extra figures (fig_11, fig_13, fig_14) and tables from saved eval artifacts."""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from darklens.counting import merge_flagged_lines  # noqa: E402
from darklens.metrics import bootstrap_ci, line_metrics  # noqa: E402
from darklens.plots import _save_fig_and_csv  # noqa: E402
from evaluate import write_table_csv_and_tex  # noqa: E402

FIG_DIR = REPO_ROOT / "results" / "figures"
TAB_DIR = REPO_ROOT / "results" / "tables"


def _find_image(app: str, stem: str) -> Path | None:
    for base in (REPO_ROOT / "indian_screens", REPO_ROOT / "indian_screens_web"):
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            p = base / app / f"{stem}{ext}"
            if p.exists():
                return p
    return None


def main() -> int:
    labels_dir = REPO_ROOT / "labeling" / "labels_web_public"
    ocr_dir = REPO_ROOT / "data" / "interim" / "ocr" / "indian"
    frozen_cfg = json.loads((REPO_ROOT / "config" / "frozen_pipeline.json").read_text(encoding="utf-8"))
    headline_tier = frozen_cfg["headline_tier"]
    t_head = float(frozen_cfg["tiers"][headline_tier]["t"])
    g_head = float(frozen_cfg["tiers"][headline_tier]["g"])

    # 1. Prevalence & per-category descriptive table from human labels
    cat_counts = Counter()
    app_stats: list[dict[str, Any]] = []
    line_cat_map: dict[tuple[str, int], str] = {}
    for lpath in sorted(labels_dir.rglob("*.json")):
        rec = json.loads(lpath.read_text(encoding="utf-8"))
        rel = lpath.relative_to(labels_dir)
        app = rel.parts[0]
        stem = rel.stem
        img_id = f"{app}/{stem}"
        ocr_d = json.loads((ocr_dir / rel).read_text(encoding="utf-8"))
        n_lines = len(ocr_d.get("lines", []))
        insts = rec.get("instances", [])
        pos_lids = set()
        for inst in insts:
            cat = str(inst["category"])
            cat_counts[cat] += 1
            for lid in inst.get("line_ids", []):
                pos_lids.add(int(lid))
                line_cat_map[(img_id, int(lid))] = cat
        app_stats.append({
            "app": app,
            "image_id": img_id,
            "n_lines": n_lines,
            "n_pos_lines": len(pos_lids),
            "n_instances": len(insts),
            "has_dp": int(len(insts) > 0),
        })
    app_df_raw = pd.DataFrame(app_stats)
    prev_rows = []
    for app, grp in app_df_raw.groupby("app"):
        prev_rows.append({
            "app": app,
            "group": "web_public",
            "n_screens": len(grp),
            "screens_with_dp": int(grp["has_dp"].sum()),
            "total_instances": int(grp["n_instances"].sum()),
            "total_ocr_lines": int(grp["n_lines"].sum()),
            "pos_ocr_lines": int(grp["n_pos_lines"].sum()),
            "line_prevalence": round(float(grp["n_pos_lines"].sum() / max(1, grp["n_lines"].sum())), 4),
        })
    prev_df = pd.DataFrame(prev_rows)
    write_table_csv_and_tex(
        prev_df,
        TAB_DIR / "indian_prevalence.csv",
        TAB_DIR / "indian_prevalence.tex",
        caption="Prevalence of dark-pattern instances and OCR lines across Indian mobile-web services (web\\_public).",
        label="tab:indian_prevalence",
        float_digits=4,
    )

    # Per-category recall/descriptive table across frozen tiers
    cat_rows = []
    for tier in ("classical", "charcnn", "transformer"):
        pred_df = pd.read_csv(REPO_ROOT / "results" / "runs" / f"final_indian_{tier}" / "predictions.csv")
        t_val = float(frozen_cfg["tiers"][tier]["t"])
        pred_df["category"] = [line_cat_map.get((r["image_id"], int(r["line_id"])), "NONE") for _, r in pred_df.iterrows()]
        for cat, n_inst in sorted(cat_counts.items()):
            sub = pred_df[pred_df["category"] == cat]
            n_pos_lines = len(sub)
            tp = int((sub["score"] >= t_val).sum()) if n_pos_lines else 0
            cat_rows.append({
                "tier": tier,
                "category": cat,
                "n_gt_instances": n_inst,
                "n_ocr_lines": n_pos_lines,
                "tp_at_t": tp,
                "line_recall_at_t": round(tp / n_pos_lines, 4) if n_pos_lines else float("nan"),
                "mean_score": round(float(sub["score"].mean()), 4) if n_pos_lines else float("nan"),
            })
    cat_df = pd.DataFrame(cat_rows)
    write_table_csv_and_tex(
        cat_df,
        TAB_DIR / "indian_per_category.csv",
        TAB_DIR / "indian_per_category.tex",
        caption="Descriptive per-category recall on Indian web\\_public screenshots across frozen tiers.",
        label="tab:indian_per_category",
        float_digits=4,
    )

    # Operating-point precision/recall table on Indian data
    op_rows = []
    for tier in ("classical", "charcnn", "transformer"):
        pred_df = pd.read_csv(REPO_ROOT / "results" / "runs" / f"final_indian_{tier}" / "predictions.csv")
        ops = frozen_cfg["tiers"][tier]["operating_points"]
        for op_name in ("max_f1", "high_precision", "high_recall"):
            op_info = ops.get(op_name, {})
            thr = op_info.get("threshold")
            if thr is None or not op_info.get("reachable", True):
                op_rows.append({"tier": tier, "operating_point": op_name, "threshold": "not reachable", "precision": float("nan"), "recall": float("nan"), "f1": float("nan")})
            else:
                lm = line_metrics(pred_df["y_true"].to_numpy(), pred_df["score"].to_numpy(), float(thr))
                op_rows.append({
                    "tier": tier,
                    "operating_point": op_name,
                    "threshold": round(float(thr), 6),
                    "precision": round(float(lm["precision"]), 4),
                    "recall": round(float(lm["recall"]), 4),
                    "f1": round(float(lm["f1"]), 4),
                })
    op_df = pd.DataFrame(op_rows)
    write_table_csv_and_tex(
        op_df,
        TAB_DIR / "indian_operating_points.csv",
        TAB_DIR / "indian_operating_points.tex",
        caption="Indian web\\_public line-level precision, recall, and F1 at frozen ContextDP-val operating points.",
        label="tab:indian_operating_points",
        float_digits=4,
    )

    # fig_11_indian_per_app (headline tier + all tiers per-app count MAE & PR-AUC)
    per_app_df = pd.read_csv(TAB_DIR / "indian_per_app.csv")
    head_app = per_app_df[per_app_df["tier"] == headline_tier].sort_values("app").reset_index(drop=True)
    # Add line F1 per app for headline
    h_pred = pd.read_csv(REPO_ROOT / "results" / "runs" / f"final_indian_{headline_tier}" / "predictions.csv")
    h_pred["app"] = h_pred["image_id"].astype(str).str.split("/").str[0]
    app_f1s = []
    for app in head_app["app"]:
        sub = h_pred[h_pred["app"] == app]
        lm = line_metrics(sub["y_true"].to_numpy(), sub["score"].to_numpy(), t_head)
        app_f1s.append(round(float(lm["f1"]), 4))
    head_app["line_f1"] = app_f1s

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    x = np.arange(len(head_app))
    ax1.bar(x, head_app["count_mae"], color="#2563eb")
    ax1.set_xticks(x, head_app["app"], rotation=25, ha="right")
    ax1.set_ylabel("Count MAE (lower is better)")
    ax1.set_title(f"Per-App Count MAE ({headline_tier}, web_public)")
    for i, v in enumerate(head_app["count_mae"]):
        ax1.text(i, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax2.bar(x, head_app["line_f1"], color="#0d9488")
    ax2.set_xticks(x, head_app["app"], rotation=25, ha="right")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Line F1 (higher is better)")
    ax2.set_title(f"Per-App Line F1 ({headline_tier}, web_public)")
    for i, v in enumerate(head_app["line_f1"]):
        ax2.text(i, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    _save_fig_and_csv(fig, head_app, FIG_DIR / "fig_11_indian_per_app.png", dpi=220)

    # fig_13_indian_ocr_ceiling
    ceil = json.loads((TAB_DIR / "indian_ocr_ceiling.json").read_text(encoding="utf-8"))
    ceil_df = pd.DataFrame([
        {"status": "Covered by OCR", "count": int(ceil["ocr_covered_instances"]), "share": float(ceil["ocr_ceiling_recall"])},
        {"status": "Missed by OCR", "count": int(ceil["ocr_missed_instances"]), "share": 1.0 - float(ceil["ocr_ceiling_recall"])},
    ])
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    bars = ax.bar(ceil_df["status"], ceil_df["count"], color=["#16a34a", "#dc2626"], width=0.5)
    ax.set_ylim(0, max(1, int(ceil_df["count"].max())) * 1.18)
    ax.set_ylabel("Human-Labelled Instances")
    ax.set_title(f"Indian OCR Ceiling Analysis (Recall Bound = {ceil['ocr_ceiling_recall']:.1%}, n={ceil['total_gt_instances']})")
    for b, c in zip(bars, ceil_df["count"]):
        ax.text(b.get_x() + b.get_width() / 2, c + 0.2, str(c), ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    _save_fig_and_csv(fig, ceil_df, FIG_DIR / "fig_13_indian_ocr_ceiling.png", dpi=220)

    # fig_14_indian_error_gallery (annotated TP green, FP red, FN blue screenshots)
    # Build up to 6 annotated Indian screenshots showing TP (green), FP (red), FN (blue)
    h_pred["pred"] = (h_pred["score"] >= t_head).astype(int)
    gal_rows = []
    panels: list[tuple[str, Image.Image]] = []
    for img_id, grp in h_pred.groupby("image_id"):
        tp_n = int(((grp["pred"] == 1) & (grp["y_true"] == 1)).sum())
        fp_n = int(((grp["pred"] == 1) & (grp["y_true"] == 0)).sum())
        fn_n = int(((grp["pred"] == 0) & (grp["y_true"] == 1)).sum())
        if tp_n + fp_n + fn_n == 0:
            continue
        app, stem = img_id.split("/", 1)
        ip = _find_image(app, stem)
        if ip is None:
            continue
        im = Image.open(ip).convert("RGB")
        draw = ImageDraw.Draw(im)
        for _, r in grp.iterrows():
            x, y, w, h = int(r["bbox_x"]), int(r["bbox_y"]), int(r["bbox_w"]), int(r["bbox_h"])
            if r["pred"] == 1 and r["y_true"] == 1:
                col, tag = "#16a34a", "TP"
            elif r["pred"] == 1 and r["y_true"] == 0:
                col, tag = "#dc2626", "FP"
            elif r["pred"] == 0 and r["y_true"] == 1:
                col, tag = "#2563eb", "FN"
            else:
                continue
            draw.rectangle([x, y, x + w, y + h], outline=col, width=4)
            gal_rows.append({"image_id": img_id, "tag": tag, "text": r["text"], "score": round(float(r["score"]), 4)})
        panels.append((f"{img_id} (TP={tp_n}, FP={fp_n}, FN={fn_n})", im))

    if panels:
        panels = panels[:6]
        cols = min(3, len(panels))
        rows_n = int(np.ceil(len(panels) / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(4.5 * cols, 6.0 * rows_n))
        axes_arr = np.atleast_1d(axes).ravel()
        for ax, (title, im) in zip(axes_arr, panels):
            ax.imshow(im)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
        for ax in axes_arr[len(panels):]:
            ax.axis("off")
        fig.suptitle("Indian web_public Error Gallery (Green=TP, Red=FP, Blue=FN)", fontsize=11)
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        _save_fig_and_csv(fig, pd.DataFrame(gal_rows), FIG_DIR / "fig_14_indian_error_gallery.png", dpi=220)

    print("Indian extra tables and figures written successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
