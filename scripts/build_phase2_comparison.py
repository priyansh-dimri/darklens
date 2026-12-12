#!/usr/bin/env python3
"""Build Phase 2 model_comparison.csv with 95% cluster bootstrap CIs, architecture diagrams, and ablation chart."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from darklens.metrics import bootstrap_ci, curve_metrics, line_metrics  # noqa: E402
from darklens.plots import plot_forest_ablation  # noqa: E402


def _pr_auc_fn(sub: pd.DataFrame) -> float:
    if sub["y_true"].nunique() < 2:
        return float("nan")
    return float(curve_metrics(sub["y_true"].to_numpy(), sub["score"].to_numpy())["pr_auc"])


def _roc_auc_fn(sub: pd.DataFrame) -> float:
    if sub["y_true"].nunique() < 2:
        return float("nan")
    return float(curve_metrics(sub["y_true"].to_numpy(), sub["score"].to_numpy())["roc_auc"])


def draw_architecture_diagrams(fig_dir: Path) -> None:
    """Draw DTU-style pipeline architecture (fig_00_architecture) and 3-tier overview (fig_00_configs)."""
    # 1. Pipeline architecture diagram
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 36)
    ax.text(50, 33, "DarkLens End-to-End Detection & Counting Architecture", ha="center", va="center", fontsize=12, fontweight="bold")

    boxes = [
        (3, 13, 16, 12, "#f1f5f9", "1. Screenshot Input\n(Web / Phone PNG)\nScale <1200px -> 2x\nDark mode -> Invert"),
        (23, 13, 17, 12, "#eff6ff", "2. Tesseract OCR\n(-l eng, PSM 12)\nWord conf >= 30\nLine len >= 4, Rs norm"),
        (44, 13, 18, 12, "#eef2ff", "3. Trained Classifier\nTier A / B / C\nPer-line dark-pattern\nprobability score s"),
        (66, 13, 16, 12, "#fefce8", "4. Counting Layer\nFilter s >= t\nMerge lines if gap <= g*h\n& horiz overlap/close"),
        (85, 13, 12, 12, "#ecfdf5", "5. Output\nFlagged lines,\nBoxes, JSON,\nInteger Count"),
    ]
    for x, y, w, h, fc, txt in boxes:
        rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", facecolor=fc, edgecolor="#334155", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.3)
    for x1, x2 in [(19.7, 22.3), (40.7, 43.3), (62.7, 65.3), (82.7, 84.3)]:
        ax.annotate("", xy=(x2, 19), xytext=(x1, 19), arrowprops=dict(arrowstyle="->", lw=1.6, color="#1e293b"))

    ax.text(50, 4.5, "Calibration & Selection Discipline: All thresholds (t, g) & hyperparameters tuned ONLY on D1-val / ContextDP-val prior to FROZEN.lock.", ha="center", va="center", fontsize=8.5, style="italic", color="#475569")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig_00_architecture.png", dpi=220)
    plt.close(fig)
    pd.DataFrame([{"stage": i + 1, "label": b[5].splitlines()[0]} for i, b in enumerate(boxes)]).to_csv(
        fig_dir / "fig_00_architecture.csv", index=False
    )

    # 2. Three-tier & ablation matrix overview diagram
    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.axis("off")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 40)
    ax.text(50, 37, "DarkLens Experimental Tiers & Training Ablations", ha="center", va="center", fontsize=12, fontweight="bold")
    rows = [
        ("Tier A (Classical)", "TF-IDF word(1-2)+char_wb(2-5), digits->0 | LogReg / LinearSVC / ComplementNB | 8 switch combos", "#f8fafc"),
        ("Tier B (CharCNN)", "Char Emb(32) + Conv1d(3,4,5)x128 + BCE(pos_weight) | 4 switch configs x 3 seeds (0,1,2)", "#f0f9ff"),
        ("Tier C (DistilBERT)", "distilbert-base-uncased (max_len=48, bs=32, lr=3e-5, 4 ep) | 4 switch configs (seed 0)", "#eef2ff"),
        ("Ablation Switches", "base (D1 only) -> +ocr_noise (9 edits, p=0.3) -> +ctx_neg (hard UI negs) -> +ctx_pos (real pos)", "#fefce8"),
    ]
    for idx, (title, desc, fc) in enumerate(rows):
        y = 27 - idx * 7.5
        r1 = mpatches.FancyBboxPatch((3, y), 24, 5.5, boxstyle="round,pad=0.4", facecolor=fc, edgecolor="#334155", linewidth=1.1)
        r2 = mpatches.FancyBboxPatch((30, y), 67, 5.5, boxstyle="round,pad=0.4", facecolor="#ffffff", edgecolor="#64748b", linewidth=1.0)
        ax.add_patch(r1)
        ax.add_patch(r2)
        ax.text(15, y + 2.75, title, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(32, y + 2.75, desc, ha="left", va="center", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig_00_configs.png", dpi=220)
    plt.close(fig)
    pd.DataFrame([{"tier": r[0], "description": r[1]} for r in rows]).to_csv(
        fig_dir / "fig_00_configs.csv", index=False
    )


def main() -> int:
    index_df = pd.read_csv(REPO_ROOT / "results" / "INDEX.csv", encoding="utf-8")
    # Keep only Phase 2 runs (tierA_, tierB_, tierC_)
    p2 = index_df[index_df["run_id"].astype(str).str.startswith(("tierA_", "tierB_", "tierC_"))].copy()

    rows = []
    for _, r in p2.iterrows():
        run_id = str(r["run_id"])
        run_dir = REPO_ROOT / "results" / "runs" / run_id
        pred_df = pd.read_csv(run_dir / "predictions.csv", encoding="utf-8")
        ctx_val = pred_df[(pred_df["dataset"] == "contextdp") & (pred_df["split"] == "val")].copy()
        d1_val = pred_df[(pred_df["dataset"] == "d1") & (pred_df["split"] == "val")].copy()

        pr_boot = bootstrap_ci(_pr_auc_fn, ctx_val, group="image_id", n=2000, seed=0)
        roc_boot = bootstrap_ci(_roc_auc_fn, ctx_val, group="image_id", n=2000, seed=0)

        d1_curves = curve_metrics(d1_val["y_true"].to_numpy(), d1_val["score"].to_numpy())
        d1_line = line_metrics(d1_val["y_true"].to_numpy(), d1_val["score"].to_numpy(), 0.5)

        rows.append(
            {
                "run_id": run_id,
                "tier": r["tier"],
                "model": r["model"],
                "config_id": r["config_id"],
                "seed": int(r["seed"]),
                "ocr_noise": bool(r["ocr_noise"]),
                "ctx_neg": bool(r["ctx_neg"]),
                "ctx_pos": bool(r["ctx_pos"]),
                "d1_val_pr_auc": round(float(d1_curves["pr_auc"]), 4),
                "d1_val_f1_05": round(float(d1_line["f1"]), 4),
                "ctx_val_pr_auc": round(float(pr_boot["point_estimate"]), 4),
                "ctx_val_pr_auc_ci_low": round(float(pr_boot["ci_low"]), 4),
                "ctx_val_pr_auc_ci_high": round(float(pr_boot["ci_high"]), 4),
                "ctx_val_roc_auc": round(float(roc_boot["point_estimate"]), 4),
                "ctx_val_roc_auc_ci_low": round(float(roc_boot["ci_low"]), 4),
                "ctx_val_roc_auc_ci_high": round(float(roc_boot["ci_high"]), 4),
                "ctx_val_f1_05": round(float(r["contextdp_val_f1"]), 4),
                "ctx_val_max_f1": round(float(r["contextdp_val_max_f1"]), 4),
                "train_time_sec": round(float(r["train_time_sec"]), 2),
            }
        )

    comp = pd.DataFrame(rows).sort_values(["tier", "ctx_val_pr_auc", "d1_val_f1_05"], ascending=[True, False, False])
    tables_dir = REPO_ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    comp.to_csv(tables_dir / "model_comparison.csv", index=False)

    # Best per tier summary + forest/ablation chart
    fig_dir = REPO_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    draw_architecture_diagrams(fig_dir)

    # Build forest plot across key configs (4 main ablation settings per tier)
    key_rows = []
    for tier, sub in comp.groupby("tier"):
        # Pick best seed per config_id
        for cfg_id, csub in sub.groupby("config_id"):
            top = csub.sort_values(["ctx_val_pr_auc", "d1_val_f1_05"], ascending=False).iloc[0]
            key_rows.append(
                {
                    "label": f"Tier {tier}: {cfg_id}",
                    "estimate": float(top["ctx_val_pr_auc"]),
                    "ci_low": float(top["ctx_val_pr_auc_ci_low"]),
                    "ci_high": float(top["ctx_val_pr_auc_ci_high"]),
                    "tier": tier,
                    "config_id": cfg_id,
                    "d1_val_f1": float(top["d1_val_f1_05"]),
                }
            )
    key_df = pd.DataFrame(key_rows)
    plot_forest_ablation(
        key_df,
        fig_dir / "fig_12_val_ablation_comparison.png",
        xlabel="ContextDP-val Line PR-AUC (95% Cluster Bootstrap CI)",
        title="Validation Ablation & Tier Comparison (ContextDP-val PR-AUC)",
    )
    print(comp[["run_id", "tier", "model", "config_id", "d1_val_f1_05", "ctx_val_pr_auc", "ctx_val_pr_auc_ci_low", "ctx_val_pr_auc_ci_high", "ctx_val_max_f1"]].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
