#!/usr/bin/env python3
"""Tune OCR (preprocess x PSM) on ContextDP train+val only, freeze config, cache all 162, and plot fig_02_*."""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from darklens.ocr import compute_box_coverage, load_ocr_config, ocr_image  # noqa: E402


def _eval_one(args: tuple[str, dict, list[list[float]]]) -> tuple[int, int, list[float], int, float]:
    img_path, cfg, gt_boxes = args
    t0 = time.perf_counter()
    res = ocr_image(img_path, cfg)
    dt = time.perf_counter() - t0
    covered, total = compute_box_coverage(res["lines"], gt_boxes)
    confs = [float(l["conf"]) for l in res["lines"]]
    return covered, total, confs, len(res["lines"]), dt


def main() -> int:
    splits_cfg = json.loads((REPO_ROOT / "config" / "splits.json").read_text(encoding="utf-8"))
    ocr_rules = json.loads((REPO_ROOT / "config" / "ocr_rules.json").read_text(encoding="utf-8"))
    target_cats = set(splits_cfg["contextdp"]["target_categories"])

    ctx_split = pd.read_csv(REPO_ROOT / "data" / "splits" / "contextdp_split.csv", encoding="utf-8")
    trainval = ctx_split[ctx_split["split"].isin(["train", "val"])].copy()

    coco = json.loads((REPO_ROOT / "data" / "raw" / "contextdp" / "web" / "bounding-boxes.json").read_text(encoding="utf-8"))
    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    anns_by_img: dict[int, list[list[float]]] = {}
    for ann in coco["annotations"]:
        if cat_map.get(ann["category_id"]) in target_cats:
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann["bbox"])

    items: list[tuple[str, list[list[float]]]] = []
    for _, row in trainval.iterrows():
        img_path = REPO_ROOT / "data" / "raw" / "contextdp" / "web" / str(row["file_name"])
        gt_boxes = anns_by_img.get(int(row["coco_image_id"]), [])
        items.append((str(img_path), gt_boxes))

    evidence = []
    for preprocess in ocr_rules["candidate_preprocess"]:
        for psm in ocr_rules["candidate_psm"]:
            cfg = load_ocr_config({"preprocess": preprocess, "psm": int(psm)})
            tasks = [(p, cfg, boxes) for p, boxes in items]
            t_wall0 = time.perf_counter()
            with ProcessPoolExecutor(max_workers=4) as ex:
                results = list(ex.map(_eval_one, tasks, chunksize=8))
            wall_s = time.perf_counter() - t_wall0

            cov_num = sum(r[0] for r in results)
            cov_den = sum(r[1] for r in results)
            all_confs = [c for r in results for c in r[2]]
            total_lines = sum(r[3] for r in results)
            cpu_s = sum(r[4] for r in results)
            box_cov = (cov_num / cov_den) if cov_den else 0.0
            mean_conf = float(np.mean(all_confs)) if all_confs else 0.0
            sec_per_img = cpu_s / len(items)
            row_ev = {
                "preprocess": preprocess,
                "psm": int(psm),
                "n_images": len(items),
                "boxes_covered": cov_num,
                "boxes_total": cov_den,
                "box_coverage": round(box_cov, 4),
                "mean_line_conf": round(mean_conf, 2),
                "total_lines": total_lines,
                "sec_per_image": round(sec_per_img, 4),
                "wall_s": round(wall_s, 2),
            }
            evidence.append(row_ev)
            print(f"[tune_ocr] {row_ev}", flush=True)

    # Pick best: max box_coverage, tie-break mean_line_conf, then lowest sec_per_image
    best = max(
        evidence,
        key=lambda r: (r["box_coverage"], r["mean_line_conf"], -r["sec_per_image"]),
    )

    frozen = dict(ocr_rules)
    frozen["preprocess"] = best["preprocess"]
    frozen["psm"] = best["psm"]
    frozen["tuning_split"] = "contextdp_train_plus_val"
    frozen["n_tuning_images"] = len(items)
    frozen["selected"] = best
    frozen["evidence"] = evidence

    out_cfg = REPO_ROOT / "config" / "ocr_frozen.json"
    out_cfg.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    print(f"[tune_ocr] Froze config: preprocess={best['preprocess']}, psm={best['psm']} (box_coverage={best['box_coverage']})")

    # Run full cache on all 162 ContextDP images
    from scripts.ocr_cache import run_cache
    cache_summary = run_cache("contextdp", out_cfg)

    # Build fig_02_* figures (PNG >=200 dpi + CSV sidecar)
    fig_dir = REPO_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Box coverage comparison across (preprocess, psm)
    ev_df = pd.DataFrame(evidence)
    ev_df["label"] = ev_df["preprocess"] + "_psm" + ev_df["psm"].astype(str)
    ev_df.to_csv(fig_dir / "fig_02_ocr_tuning_coverage.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    colors = ["#2563eb" if (r["preprocess"] == best["preprocess"] and r["psm"] == best["psm"]) else "#94a3b8" for _, r in ev_df.iterrows()]
    bars = ax.bar(ev_df["label"], ev_df["box_coverage"], color=colors)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Box Coverage (ContextDP train+val)")
    ax.set_xlabel("Preprocessing & Tesseract PSM")
    ax.set_title("OCR Tuning: Target Box Coverage by Preprocessing and PSM")
    for b, v in zip(bars, ev_df["box_coverage"]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    plt.xticks(rotation=20)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig_02_ocr_tuning_coverage.png", dpi=220)
    plt.close(fig)

    # 2 & 3. Line confidence distribution & lines per screenshot across cached ContextDP JSONs
    ocr_dir = REPO_ROOT / "data" / "interim" / "ocr" / "contextdp"
    line_confs = []
    lines_per_img = []
    for jp in sorted(ocr_dir.glob("*.json")):
        d = json.loads(jp.read_text(encoding="utf-8"))
        ls = d.get("lines", [])
        lines_per_img.append({"image_id": jp.stem, "n_lines": len(ls), "dropped_non_ascii": d.get("dropped_non_ascii", 0)})
        for l in ls:
            line_confs.append({"image_id": jp.stem, "line_id": l["line_id"], "conf": float(l["conf"])})

    conf_df = pd.DataFrame(line_confs)
    lpi_df = pd.DataFrame(lines_per_img)
    conf_df.to_csv(fig_dir / "fig_02_ocr_word_conf.csv", index=False)
    lpi_df.to_csv(fig_dir / "fig_02_ocr_lines_per_screen.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(conf_df["conf"], bins=20, color="#0d9488", edgecolor="white")
    ax.axvline(conf_df["conf"].mean(), color="#dc2626", linestyle="--", label=f"Mean = {conf_df['conf'].mean():.1f}")
    ax.set_xlabel("OCR Line Mean Word Confidence")
    ax.set_ylabel("Number of Lines")
    ax.set_title("ContextDP OCR Line Confidence Distribution (n=162 screens)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / "fig_02_ocr_word_conf.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.hist(lpi_df["n_lines"], bins=20, color="#4f46e5", edgecolor="white")
    ax.axvline(lpi_df["n_lines"].median(), color="#f59e0b", linestyle="--", label=f"Median = {lpi_df['n_lines'].median():.1f}")
    ax.set_xlabel("OCR Lines per Screenshot")
    ax.set_ylabel("Number of Screenshots")
    ax.set_title("ContextDP OCR Lines per Screenshot (n=162 screens)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(fig_dir / "fig_02_ocr_lines_per_screen.png", dpi=220)
    plt.close(fig)

    # Write handoff/ocr-engineer.md
    handoff = [
        "# Handoff: ocr-engineer (M10-M11)",
        "",
        "## Built",
        "- `src/darklens/ocr.py`: OCR pipeline (`ocr_image`, preprocessing, bbox scaling, rupee normalization, non-ASCII filter).",
        "- `scripts/ocr_cache.py`: Restartable OCR caching CLI (`--dataset contextdp|indian`).",
        "- `scripts/tune_ocr.py`: ContextDP train+val (n=129) PSM/preprocessing tuner & `fig_02_*` generator.",
        "- `config/ocr_frozen.json`: Frozen OCR config.",
        "",
        "## Selection Evidence (ContextDP train+val only, n=129)",
        f"- Selected: `preprocess={best['preprocess']}`, `psm={best['psm']}`",
        f"- Box coverage: {best['boxes_covered']}/{best['boxes_total']} ({best['box_coverage']:.4f}), mean conf={best['mean_line_conf']:.2f}, speed={best['sec_per_image']:.3f}s/img",
        f"- Full ContextDP cache: {cache_summary['total']} images, {cache_summary['processed']} newly cached, {cache_summary['sec_per_image']:.3f}s/img",
        f"- Mean lines/screen: {lpi_df['n_lines'].mean():.1f}, total dropped non-ASCII lines: {int(lpi_df['dropped_non_ascii'].sum())}",
    ]
    (REPO_ROOT / "handoff" / "ocr-engineer.md").write_text("\n".join(handoff) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    raise SystemExit(main())
