#!/usr/bin/env python3
"""Generate leakage-safe D1 and ContextDP splits and Phase 1A EDA figures."""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from darklens.data import (
    DEFAULT_CTX_WEB,
    DEFAULT_D1_RAW,
    DEFAULT_SPLITS_CONFIG,
    build_contextdp_splits,
    build_d1_splits,
    load_splits_config,
)

ROOT = Path(__file__).resolve().parent.parent
SPLITS_DIR = ROOT / "data" / "splits"
FIG_DIR = ROOT / "results" / "figures"
DPI = 220


def atomic_write_csv(df: pd.DataFrame, dest: Path) -> None:
    """Write DataFrame to CSV atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".csv.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, dest)


def save_figure_with_csv(fig: plt.Figure, df: pd.DataFrame, png_path: Path) -> None:
    """Save figure as >=200 dpi PNG and save its plotted data as matching CSV."""
    png_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path = png_path.with_suffix(".csv")
    tmp_png = png_path.with_name(png_path.stem + ".tmp.png")
    fig.savefig(tmp_png, dpi=DPI, bbox_inches="tight")
    os.replace(tmp_png, png_path)
    plt.close(fig)
    atomic_write_csv(df, csv_path)


def generate_eda_figures(d1_df: pd.DataFrame, ctx_df: pd.DataFrame, cfg: dict) -> list[Path]:
    """Generate fig_01_*.png (>=200 dpi) and matching .csv files."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    split_order = ["train", "val", "test"]

    # 1. Class balance per split (D1 rows & ContextDP screenshots)
    d1_bal = (
        d1_df.groupby(["split", "label"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    d1_bal["dataset"] = "D1_ec_darkpattern"
    d1_bal["class_name"] = d1_bal["label"].map({0: "negative", 1: "positive"})

    ctx_bal = (
        ctx_df.groupby(["split", "has_target"], as_index=False)
        .size()
        .rename(columns={"has_target": "label", "size": "count"})
    )
    ctx_bal["dataset"] = "ContextDP_web"
    ctx_bal["class_name"] = ctx_bal["label"].map({0: "no_target", 1: "has_target"})

    bal_df = pd.concat([d1_bal, ctx_bal], ignore_index=True)[
        ["dataset", "split", "label", "class_name", "count"]
    ]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (ds_name, sub_df, title) in zip(
        axes,
        [
            ("D1_ec_darkpattern", d1_bal, "D1 Text Rows by Split & Class"),
            ("ContextDP_web", ctx_bal, "ContextDP Web Screens by Split & Target"),
        ],
    ):
        piv = (
            sub_df.pivot(index="split", columns="class_name", values="count")
            .reindex(split_order)
            .fillna(0)
        )
        x = np.arange(len(split_order))
        cols = list(piv.columns)
        width = 0.35
        for i, col in enumerate(cols):
            offset = (i - 0.5) * width
            bars = ax.bar(x + offset, piv[col].values, width=width, label=col)
            for b in bars:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + max(piv.values.max() * 0.015, 0.5),
                    f"{int(b.get_height())}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(split_order)
        ax.set_title(title)
        ax.set_ylabel("Count")
        ax.legend(frameon=False, fontsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    p1 = FIG_DIR / "fig_01_class_balance.png"
    save_figure_with_csv(fig, bal_df, p1)
    saved.append(p1)

    # 2. Category counts (D1 raw & merged + ContextDP COCO annotation boxes)
    d1_cats = (
        d1_df.groupby(["pattern_category", "category_merged"], as_index=False)
        .size()
        .rename(columns={"pattern_category": "category", "size": "count"})
        .sort_values("count", ascending=True)
    )
    d1_cats["dataset"] = "D1_ec_darkpattern"
    d1_cats["role"] = np.where(d1_cats["category"] == "Not Dark Pattern", "negative", "positive")

    coco = json.loads((DEFAULT_CTX_WEB / "bounding-boxes.json").read_text(encoding="utf-8"))
    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    target_cats = set(cfg["contextdp"]["target_categories"])
    ignore_cats = set(cfg["contextdp"]["ignore_categories"])
    ctx_cat_series = pd.Series([cat_map[a["category_id"]] for a in coco["annotations"]])
    ctx_cats = (
        ctx_cat_series.value_counts()
        .rename_axis("category")
        .reset_index(name="count")
        .sort_values("count", ascending=True)
    )
    ctx_cats["dataset"] = "ContextDP_web"
    ctx_cats["category_merged"] = ctx_cats["category"]
    ctx_cats["role"] = ctx_cats["category"].apply(
        lambda c: "target" if c in target_cats else ("ignore" if c in ignore_cats else "no_dp")
    )

    cat_df = pd.concat([d1_cats, ctx_cats], ignore_index=True)[
        ["dataset", "category", "category_merged", "role", "count"]
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    d1_colors = ["#888888" if r == "negative" else "#2b6cb0" for r in d1_cats["role"]]
    axes[0].barh(d1_cats["category"], d1_cats["count"], color=d1_colors)
    for idx, val in enumerate(d1_cats["count"]):
        axes[0].text(val + 12, idx, str(int(val)), va="center", fontsize=8)
    axes[0].set_title("D1 Pattern Category Counts (n=2,356)")
    axes[0].set_xlabel("Rows")
    axes[0].set_xlim(0, d1_cats["count"].max() * 1.15)

    role_colors = {"target": "#c53030", "ignore": "#d69e2e", "no_dp": "#718096"}
    c_colors = [role_colors[r] for r in ctx_cats["role"]]
    axes[1].barh(ctx_cats["category"], ctx_cats["count"], color=c_colors)
    for idx, val in enumerate(ctx_cats["count"]):
        axes[1].text(val + 1.0, idx, str(int(val)), va="center", fontsize=8)
    axes[1].set_title("ContextDP Web Annotation Counts (n=185)")
    axes[1].set_xlabel("Annotations")
    axes[1].set_xlim(0, ctx_cats["count"].max() * 1.15)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    p2 = FIG_DIR / "fig_01_category_counts.png"
    save_figure_with_csv(fig, cat_df, p2)
    saved.append(p2)

    # 3. Text length by class in D1 (word count & char length)
    d1_len = d1_df[["label", "split", "text"]].copy()
    d1_len["word_count"] = d1_len["text"].astype(str).str.split().str.len()
    d1_len["char_count"] = d1_len["text"].astype(str).str.len()
    d1_len["class_name"] = d1_len["label"].map({0: "Negative (0)", 1: "Positive (1)"})

    len_summary = (
        d1_len.groupby(["label", "class_name"], as_index=False)
        .agg(
            n=("word_count", "size"),
            word_median=("word_count", "median"),
            word_mean=("word_count", "mean"),
            word_p90=("word_count", lambda s: float(np.percentile(s, 90))),
            char_median=("char_count", "median"),
            char_mean=("char_count", "mean"),
            char_p90=("char_count", lambda s: float(np.percentile(s, 90))),
        )
    )

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    neg_w = d1_len.loc[d1_len["label"] == 0, "word_count"].clip(upper=30)
    pos_w = d1_len.loc[d1_len["label"] == 1, "word_count"].clip(upper=30)
    bins_w = np.arange(0.5, 31.5, 1.0)
    axes[0].hist(neg_w, bins=bins_w, alpha=0.6, label=f"Neg (med={len_summary.loc[0, 'word_median']:.0f})")
    axes[0].hist(pos_w, bins=bins_w, alpha=0.6, label=f"Pos (med={len_summary.loc[1, 'word_median']:.0f})")
    axes[0].set_title("D1 Word Count Distribution (clipped at 30)")
    axes[0].set_xlabel("Words per text")
    axes[0].set_ylabel("Rows")
    axes[0].legend(frameon=False, fontsize=8)

    neg_c = d1_len.loc[d1_len["label"] == 0, "char_count"].clip(upper=160)
    pos_c = d1_len.loc[d1_len["label"] == 1, "char_count"].clip(upper=160)
    bins_c = np.linspace(0, 160, 25)
    axes[1].hist(neg_c, bins=bins_c, alpha=0.6, label=f"Neg (med={len_summary.loc[0, 'char_median']:.0f})")
    axes[1].hist(pos_c, bins=bins_c, alpha=0.6, label=f"Pos (med={len_summary.loc[1, 'char_median']:.0f})")
    axes[1].set_title("D1 Character Length Distribution (clipped at 160)")
    axes[1].set_xlabel("Characters per text")
    axes[1].set_ylabel("Rows")
    axes[1].legend(frameon=False, fontsize=8)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    p3 = FIG_DIR / "fig_01_text_length_by_class.png"
    save_figure_with_csv(fig, len_summary, p3)
    saved.append(p3)

    # 4. Split sizes summary
    d1_sizes = (
        d1_df.groupby("split", as_index=False)
        .agg(units=("row_id", "size"), groups=("group_id", "nunique"), positives=("label", "sum"))
    )
    d1_sizes["dataset"] = "D1_ec_darkpattern"
    d1_sizes["unit_type"] = "text_rows"

    ctx_sizes = (
        ctx_df.groupby("split", as_index=False)
        .agg(units=("image_id", "size"), groups=("site", "nunique"), positives=("has_target", "sum"))
    )
    ctx_sizes["dataset"] = "ContextDP_web"
    ctx_sizes["unit_type"] = "screenshots"

    split_df = pd.concat([d1_sizes, ctx_sizes], ignore_index=True)
    split_df["split"] = pd.Categorical(split_df["split"], categories=split_order, ordered=True)
    split_df = split_df.sort_values(["dataset", "split"]).reset_index(drop=True)
    split_df["split"] = split_df["split"].astype(str)
    split_df["share"] = split_df.groupby("dataset")["units"].transform(lambda s: s / s.sum())

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for ax, (ds_name, title) in zip(
        axes,
        [("D1_ec_darkpattern", "D1 Split Sizes (rows)"), ("ContextDP_web", "ContextDP Web Split Sizes (screens)")],
    ):
        sub = split_df[split_df["dataset"] == ds_name].set_index("split").reindex(split_order)
        bars = ax.bar(split_order, sub["units"].values, color=["#2b6cb0", "#38a169", "#805ad5"])
        for b, sh in zip(bars, sub["share"].values):
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + max(sub["units"].max() * 0.02, 0.5),
                f"{int(b.get_height())}\n({sh:.1%})",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_title(title)
        ax.set_ylabel("Count")
        ax.set_ylim(0, sub["units"].max() * 1.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.tight_layout()
    p4 = FIG_DIR / "fig_01_split_sizes.png"
    save_figure_with_csv(fig, split_df, p4)
    saved.append(p4)

    return saved


def main() -> int:
    cfg = load_splits_config(DEFAULT_SPLITS_CONFIG)
    d1_df = build_d1_splits(DEFAULT_D1_RAW, cfg)
    ctx_df = build_contextdp_splits(DEFAULT_CTX_WEB, cfg)

    d1_out = SPLITS_DIR / "d1_split.csv"
    ctx_out = SPLITS_DIR / "contextdp_split.csv"
    atomic_write_csv(d1_df, d1_out)
    atomic_write_csv(ctx_df, ctx_out)

    print(f"[splits] wrote {d1_out.relative_to(ROOT)}: {len(d1_df)} rows, {d1_df['group_id'].nunique()} groups")
    print(d1_df.groupby(["split", "label"]).size().unstack(fill_value=0))
    print(f"[splits] wrote {ctx_out.relative_to(ROOT)}: {len(ctx_df)} screenshots")
    print(ctx_df.groupby(["split", "has_target"]).size().unstack(fill_value=0))

    figs = generate_eda_figures(d1_df, ctx_df, cfg)
    for fig_path in figs:
        print(f"[figure] wrote {fig_path.relative_to(ROOT)} (+ .csv)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
