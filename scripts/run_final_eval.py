#!/usr/bin/env python3
"""Final locked-pipeline evaluation runner for DarkLens (ContextDP-test, D1-test, Indian-app)."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import resource
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from darklens.classical import DigitMasker, append_index_row  # noqa: E402
from darklens.counting import count_per_screenshot, merge_flagged_lines  # noqa: E402
from darklens.data import (  # noqa: E402
    DEFAULT_CTX_OCR_DIR,
    DEFAULT_CTX_SPLIT,
    DEFAULT_CTX_WEB,
    DEFAULT_D1_SPLIT,
    load_contextdp_eval_lines,
    load_splits_config,
)
from darklens.detect import load_detector_model  # noqa: E402
from darklens.metrics import curve_metrics  # noqa: E402
from darklens.ocr import load_ocr_config, ocr_image  # noqa: E402
from darklens.plots import plot_calibration_curve, plot_error_gallery, plot_roc_pr_curves  # noqa: E402
from evaluate import (  # noqa: E402
    atomic_write_csv,
    atomic_write_json,
    atomic_write_text,
    compute_labeller_kappa,
    evaluate_line_predictions,
    evaluate_per_category_contextdp,
    evaluate_per_category_d1,
    evaluate_screenshot_counting,
    plot_contextdp_per_category_bars,
    plot_learning_curves_summary,
    plot_run_figures,
    plot_runtime_latency_summary,
    write_table_csv_and_tex,
)

FROZEN_LOCK_PATH = REPO_ROOT / "FROZEN.lock"
FROZEN_PIPELINE_PATH = REPO_ROOT / "config" / "frozen_pipeline.json"
TEST_ACCESS_LOG_PATH = REPO_ROOT / "results" / "test_access_log.csv"
INDEX_PATH = REPO_ROOT / "results" / "INDEX.csv"
RUNS_DIR = REPO_ROOT / "results" / "runs"
TABLES_DIR = REPO_ROOT / "results" / "tables"
FIGURES_DIR = REPO_ROOT / "results" / "figures"

PREDICTION_COLUMNS = [
    "unit_id",
    "dataset",
    "split",
    "image_id",
    "line_id",
    "text",
    "bbox_x",
    "bbox_y",
    "bbox_w",
    "bbox_h",
    "y_true",
    "score",
    "model",
    "run_id",
]

TIER_ORDER = ("classical", "charcnn", "transformer")


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_lock_strict(
    lock_path: Path = FROZEN_LOCK_PATH,
    pipeline_path: Path = FROZEN_PIPELINE_PATH,
) -> dict[str, Any]:
    """Verify FROZEN.lock exists and every locked file matches its SHA-256."""
    if not lock_path.exists():
        raise RuntimeError(f"FROZEN.lock not found at {lock_path}. Refusing to touch test data.")
    if not pipeline_path.exists():
        raise RuntimeError(f"Frozen pipeline config missing: {pipeline_path}")

    lock_data = json.loads(lock_path.read_text(encoding="utf-8"))
    locked_files = lock_data.get("files")
    if not isinstance(locked_files, dict) or not locked_files:
        raise RuntimeError("FROZEN.lock has no 'files' mapping.")

    errors: list[str] = []
    for rel, expected_sha in locked_files.items():
        fp = REPO_ROOT / rel
        if not fp.exists():
            errors.append(f"MISSING frozen file: {rel}")
        else:
            actual = sha256_file(fp)
            if actual != expected_sha:
                errors.append(
                    f"TAMPERED/CHANGED frozen file: {rel} (expected {expected_sha[:12]}, got {actual[:12]})"
                )

    pipeline_cfg = json.loads(pipeline_path.read_text(encoding="utf-8"))
    for tier, block in pipeline_cfg.get("tiers", {}).items():
        for rel, expected_sha in block.get("files", {}).items():
            if rel not in locked_files:
                errors.append(f"Frozen tier '{tier}' artifact not covered in FROZEN.lock: {rel}")
            elif locked_files[rel] != expected_sha:
                errors.append(f"Hash mismatch between frozen_pipeline.json and FROZEN.lock for {rel}")

    if errors:
        raise RuntimeError("FROZEN.lock verification FAILED:\n  " + "\n  ".join(errors))
    return pipeline_cfg


def log_test_access(dataset: str, pipeline_id: str, command_line: str) -> None:
    """Append one row to results/test_access_log.csv under a file lock."""
    TEST_ACCESS_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    lock_path = TEST_ACCESS_LOG_PATH.with_name(".test_access_log.lock")
    with open(lock_path, "w", encoding="utf-8") as lfh:
        fcntl.flock(lfh, fcntl.LOCK_EX)
        try:
            needs_header = not TEST_ACCESS_LOG_PATH.exists() or TEST_ACCESS_LOG_PATH.stat().st_size == 0
            with open(TEST_ACCESS_LOG_PATH, "a", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                if needs_header:
                    writer.writerow(["timestamp", "dataset", "pipeline_id", "command_line"])
                writer.writerow([_now_iso(), dataset, pipeline_id, command_line])
        finally:
            fcntl.flock(lfh, fcntl.LOCK_UN)


def _format_predictions_df(
    base_df: pd.DataFrame,
    scores: np.ndarray,
    dataset: str,
    split: str,
    model_name: str,
    run_id: str,
) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "unit_id": [
                f"{dataset}_{split}_{img_id}_{lid}"
                for img_id, lid in zip(base_df["image_id"], base_df["line_id"])
            ],
            "dataset": dataset,
            "split": split,
            "image_id": base_df["image_id"].tolist(),
            "line_id": base_df["line_id"].astype(int).tolist(),
            "text": base_df["text"].astype(str).tolist(),
            "bbox_x": base_df["bbox_x"].tolist() if "bbox_x" in base_df.columns else [""] * len(base_df),
            "bbox_y": base_df["bbox_y"].tolist() if "bbox_y" in base_df.columns else [""] * len(base_df),
            "bbox_w": base_df["bbox_w"].tolist() if "bbox_w" in base_df.columns else [""] * len(base_df),
            "bbox_h": base_df["bbox_h"].tolist() if "bbox_h" in base_df.columns else [""] * len(base_df),
            "y_true": base_df["y_true"].astype(int).tolist(),
            "score": np.clip(np.asarray(scores, dtype=float), 0.0, 1.0).tolist(),
            "model": model_name,
            "run_id": run_id,
        }
    )
    return out[PREDICTION_COLUMNS]


def _upsert_final_index_row(
    run_id: str,
    tier: str,
    model_name: str,
    config_id: str,
    seed: int | str,
    dataset: str,
    split: str,
    line_res: dict[str, Any],
    count_res: dict[str, Any] | None,
    runtime_sec: float,
    run_dir: Path,
) -> None:
    row: dict[str, Any] = {
        "run_id": run_id,
        "tier": tier,
        "model": model_name,
        "config_id": config_id,
        "cfg_id": config_id,
        "seed": seed,
        "ocr_noise": "",
        "ctx_neg": "",
        "ctx_pos": "",
        "n_train": "",
        "d1_val_pr_auc": "",
        "d1_val_roc_auc": "",
        "d1_val_f1": "",
        "contextdp_val_pr_auc": "",
        "contextdp_val_roc_auc": "",
        "contextdp_val_f1": "",
        "contextdp_val_max_f1": "",
        "contextdp_val_precision": "",
        "contextdp_val_recall": "",
        "ctx_val_pr_auc": "",
        "ctx_val_roc_auc": "",
        "ctx_val_f1_05": "",
        "ctx_val_max_f1": "",
        "ctx_val_brier": "",
        "ctx_val_ece": "",
        "train_time_sec": "",
        "runtime_sec": round(float(runtime_sec), 4),
        "run_dir": str(run_dir.relative_to(REPO_ROOT)),
        "timestamp": _now_iso(),
        "eval_dataset": dataset,
        "eval_split": split,
        "eval_pr_auc": round(float(line_res["pr_auc"]), 6) if line_res.get("pr_auc") is not None else "",
        "eval_roc_auc": round(float(line_res["roc_auc"]), 6) if line_res.get("roc_auc") is not None else "",
        "eval_f1_at_t": round(float(line_res["line_at_t"]["f1"]), 6),
        "eval_count_mae": round(float(count_res["count"]["mae"]), 6) if count_res else "",
        "eval_presence_f1": round(float(count_res["presence"]["f1"]), 6) if count_res else "",
    }
    append_index_row(INDEX_PATH, row)


def _train_pilot_tfidf_lr(seed: int = 42) -> tuple[str, Pipeline]:
    """Train pilot TF-IDF (word 1-2 + char_wb 2-5) + LogisticRegression(balanced) on D1-train only."""
    d1_df = pd.read_csv(DEFAULT_D1_SPLIT, encoding="utf-8")
    d1_train = d1_df[d1_df["split"] == "train"].copy()
    texts = d1_train["text"].astype(str).str.strip().tolist()
    labels = d1_train["label"].astype(int).to_numpy()

    vec = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)),
        ]
    )
    pipe = Pipeline(
        [
            ("mask", DigitMasker("0")),
            ("tfidf", vec),
            ("clf", LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed)),
        ]
    )
    pipe.fit(texts, labels)
    return "pilot_tfidf_lr_09", pipe


def _save_run_bundle(
    run_id: str,
    tier_label: str,
    model_name: str,
    config_payload: dict[str, Any],
    pred_df: pd.DataFrame,
    line_res: dict[str, Any],
    count_res: dict[str, Any] | None,
    per_cat_df: pd.DataFrame | None,
    true_counts: dict[str, int] | None,
    t: float,
    g: float | None,
    runtime_sec: float,
    dataset: str,
    split: str,
    log_lines: list[str],
    extra_metrics: dict[str, Any] | None = None,
) -> Path:
    run_dir = RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(run_dir / "config.json", config_payload)
    atomic_write_csv(pred_df, run_dir / "predictions.csv")

    metrics_payload: dict[str, Any] = {
        "run_id": run_id,
        "dataset": dataset,
        "split": split,
        "tier": tier_label,
        "model": model_name,
        "t": float(t),
        "g": None if g is None else float(g),
        "runtime_sec": float(runtime_sec),
        "line": line_res,
    }
    if count_res is not None:
        metrics_payload["counting"] = count_res
    if per_cat_df is not None and not per_cat_df.empty:
        metrics_payload["per_category"] = per_cat_df.to_dict(orient="records")
    if extra_metrics:
        metrics_payload.update(extra_metrics)
    atomic_write_json(run_dir / "metrics.json", metrics_payload)

    pred_counts = None
    if count_res is not None:
        pred_counts = {r["image_id"]: int(r["pred_count"]) for r in count_res["per_image"]}

    plot_run_figures(
        run_dir=run_dir,
        lines_df=pred_df,
        threshold=float(t),
        model_label=f"{tier_label}: {model_name}",
        true_counts=true_counts,
        pred_counts=pred_counts,
        operating_points=line_res.get("operating_points"),
        title_prefix=f"{run_id}",
    )

    atomic_write_text(run_dir / "log.txt", "\n".join(log_lines) + "\n")
    atomic_write_text(run_dir / "DONE", f"{_now_iso()}\n")
    _upsert_final_index_row(
        run_id=run_id,
        tier=tier_label,
        model_name=model_name,
        config_id=config_payload.get("config_id", run_id),
        seed=config_payload.get("seed", 42),
        dataset=dataset,
        split=split,
        line_res=line_res,
        count_res=count_res,
        runtime_sec=runtime_sec,
        run_dir=run_dir,
    )
    return run_dir


def _build_contextdp_error_gallery(
    pred_df: pd.DataFrame,
    ctx_split_df: pd.DataFrame,
    t: float,
    out_path: Path,
    n_each: int = 12,
) -> Path:
    """Create 12 highest-conf FP, 12 FN, 12 TP cropped gallery from headline ContextDP-test."""
    file_map = {str(r["image_id"]): DEFAULT_CTX_WEB / str(r["file_name"]) for _, r in ctx_split_df.iterrows()}

    fp_df = (
        pred_df[(pred_df["y_true"] == 0) & (pred_df["score"] >= float(t))]
        .sort_values(by=["score", "image_id", "line_id"], ascending=[False, True, True])
        .head(n_each)
    )
    fn_df = (
        pred_df[(pred_df["y_true"] == 1) & (pred_df["score"] < float(t))]
        .sort_values(by=["score", "image_id", "line_id"], ascending=[True, True, True])
        .head(n_each)
    )
    tp_df = (
        pred_df[(pred_df["y_true"] == 1) & (pred_df["score"] >= float(t))]
        .sort_values(by=["score", "image_id", "line_id"], ascending=[False, True, True])
        .head(n_each)
    )

    items: list[dict[str, Any]] = []
    img_cache: dict[str, Image.Image] = {}
    try:
        for kind, sub in [("FP", fp_df), ("FN", fn_df), ("TP", tp_df)]:
            for _, row in sub.iterrows():
                img_id = str(row["image_id"])
                img_path = file_map.get(img_id)
                bx, by, bw, bh = int(row["bbox_x"]), int(row["bbox_y"]), int(row["bbox_w"]), int(row["bbox_h"])
                crop_arr = None
                crop_bbox = [bx, by, bw, bh]
                if img_path and img_path.exists():
                    if img_id not in img_cache:
                        img_cache[img_id] = Image.open(img_path).convert("RGB")
                    im = img_cache[img_id]
                    iw, ih = im.size
                    pad_x = max(60, int(0.45 * max(bw, 20)))
                    pad_y = max(40, int(1.8 * max(bh, 16)))
                    x1 = max(0, bx - pad_x)
                    y1 = max(0, by - pad_y)
                    x2 = min(iw, bx + bw + pad_x)
                    y2 = min(ih, by + bh + pad_y)
                    crop_arr = np.asarray(im.crop((x1, y1, x2, y2)))
                    crop_bbox = [bx - x1, by - y1, bw, bh]

                items.append(
                    {
                        "kind": kind,
                        "image_id": img_id,
                        "text": str(row["text"]),
                        "score": float(row["score"]),
                        "image": crop_arr,
                        "bbox": crop_bbox,
                        "image_path": str(img_path) if img_path else "",
                    }
                )
    finally:
        for im in img_cache.values():
            im.close()

    png_path, _ = plot_error_gallery(
        items,
        out_path,
        ncols=4,
        title=f"ContextDP-test Headline Error Gallery (TP={len(tp_df)}, FP={len(fp_df)}, FN={len(fn_df)}, t={t:g})",
        dpi=200,
    )
    return png_path


def _build_ctx_neg_noise_audit(
    pipeline_cfg: dict[str, Any],
    out_path: Path,
    top_k: int = 30,
) -> pd.DataFrame:
    """Score ContextDP-train ctx_neg lines with frozen headline model and save top 30."""
    headline_tier = str(pipeline_cfg["headline_tier"])
    _, predict_fn = load_detector_model(headline_tier)
    train_lines_df, _ = load_contextdp_eval_lines("train")
    ctx_neg = train_lines_df[train_lines_df["y_true"] == 0].copy().reset_index(drop=True)
    ctx_neg["score"] = predict_fn(ctx_neg["text"].astype(str).tolist())
    top = (
        ctx_neg.sort_values(by=["score", "image_id", "line_id"], ascending=[False, True, True])
        .head(top_k)
        .reset_index(drop=True)
    )
    audit_df = pd.DataFrame(
        {
            "rank": np.arange(1, len(top) + 1),
            "image_id": top["image_id"],
            "line_id": top["line_id"].astype(int),
            "text": top["text"],
            "score": top["score"].round(6),
            "ocr_conf": top["conf"].round(2),
            "bbox_x": top["bbox_x"].astype(int),
            "bbox_y": top["bbox_y"].astype(int),
            "bbox_w": top["bbox_w"].astype(int),
            "bbox_h": top["bbox_h"].astype(int),
            "manual_review_is_dark_pattern": "",
            "notes": "",
        }
    )
    atomic_write_csv(audit_df, out_path)
    return audit_df


def _read_self_peak_rss_mb() -> float:
    """Read true process peak RSS (VmHWM on Linux, immune to fork-inherited ru_maxrss)."""
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2 and parts[1].isdigit():
                    return float(int(parts[1])) / 1024.0
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _run_bench_worker(component: str) -> dict[str, Any]:
    """Executed in an isolated child process to measure clean per-component latency and peak RSS."""
    ctx_splits = pd.read_csv(DEFAULT_CTX_SPLIT, encoding="utf-8")
    test_meta = ctx_splits[ctx_splits["split"] == "test"].sort_values("image_id").reset_index(drop=True)
    pipeline_cfg = json.loads(FROZEN_PIPELINE_PATH.read_text(encoding="utf-8"))

    latencies_ms: list[float] = []
    if component == "ocr":
        ocr_cfg = load_ocr_config(REPO_ROOT / pipeline_cfg["ocr_config_path"])
        for _, row in test_meta.iterrows():
            img_path = DEFAULT_CTX_WEB / str(row["file_name"])
            t0 = time.perf_counter()
            _ = ocr_image(img_path, ocr_cfg)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    else:
        tier_cfg = pipeline_cfg["tiers"][component]
        t_val = float(tier_cfg["t"])
        g_val = float(tier_cfg["g"])
        _, predict_fn = load_detector_model(component)

        # Preload cached OCR lines so timing reflects classifier + counting only
        screen_lines: list[list[dict[str, Any]]] = []
        for _, row in test_meta.iterrows():
            ocr_path = DEFAULT_CTX_OCR_DIR / f"{row['image_id']}.json"
            data = json.loads(ocr_path.read_text(encoding="utf-8"))
            screen_lines.append(data.get("lines", []))

        # Warmup one non-empty call so lazy BLAS/PyTorch buffers settle
        warmup_texts = [ln["text"] for lns in screen_lines for ln in lns[:1]][:4] or ["Only 2 left"]
        _ = predict_fn(warmup_texts)

        for lns in screen_lines:
            texts = [str(ln.get("text", "")) for ln in lns]
            t0 = time.perf_counter()
            if texts:
                scores = predict_fn(texts)
                enriched = [{**ln, "score": float(s)} for ln, s in zip(lns, scores)]
                _ = merge_flagged_lines(enriched, t=t_val, g=g_val)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    peak_rss_mb = _read_self_peak_rss_mb()
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "component": component,
        "n_screenshots": int(len(arr)),
        "latencies_ms": [round(float(x), 4) for x in arr.tolist()],
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "total_sec": float(np.sum(arr) / 1000.0),
        "peak_rss_mb": peak_rss_mb,
    }


def measure_runtime_and_memory() -> pd.DataFrame:
    """Benchmark OCR and all 3 frozen tiers in isolated subprocesses on ContextDP-test."""
    components = ["ocr", "classical", "charcnn", "transformer"]
    results: dict[str, dict[str, Any]] = {}
    for comp in components:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--internal-bench", comp],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
        results[comp] = json.loads(last_line)

    rows: list[dict[str, Any]] = []
    label_map = {
        "ocr": "OCR (Tesseract PSM 12)",
        "classical": "Tier A: Classical",
        "charcnn": "Tier B: CharCNN",
        "transformer": "Tier C: DistilBERT",
    }
    for comp in components:
        r = results[comp]
        rows.append(
            {
                "component": label_map[comp],
                "kind": "component",
                "n_screenshots": r["n_screenshots"],
                "mean_ms": round(r["mean_ms"], 3),
                "p50_ms": round(r["p50_ms"], 3),
                "p95_ms": round(r["p95_ms"], 3),
                "total_sec": round(r["total_sec"], 3),
                "peak_rss_mb": round(r["peak_rss_mb"], 2),
            }
        )

    ocr_lat = np.asarray(results["ocr"]["latencies_ms"], dtype=float)
    ocr_rss = float(results["ocr"]["peak_rss_mb"])
    for tier in TIER_ORDER:
        tr = results[tier]
        e2e_lat = ocr_lat + np.asarray(tr["latencies_ms"], dtype=float)
        rows.append(
            {
                "component": f"End-to-End ({label_map[tier]})",
                "kind": "end_to_end",
                "n_screenshots": tr["n_screenshots"],
                "mean_ms": round(float(np.mean(e2e_lat)), 3),
                "p50_ms": round(float(np.percentile(e2e_lat, 50)), 3),
                "p95_ms": round(float(np.percentile(e2e_lat, 95)), 3),
                "total_sec": round(float(np.sum(e2e_lat) / 1000.0), 3),
                "peak_rss_mb": round(max(ocr_rss, float(tr["peak_rss_mb"])), 2),
            }
        )

    df = pd.DataFrame(rows)
    write_table_csv_and_tex(
        df,
        TABLES_DIR / "runtime_latency.csv",
        TABLES_DIR / "runtime_latency.tex",
        caption="Inference latency (ms/screenshot) and isolated peak RSS memory (MB) on ContextDP-test (CPU).",
        label="tab:runtime_latency",
        float_digits=3,
    )
    plot_runtime_latency_summary(df, FIGURES_DIR / "fig_15_runtime_latency", dpi=200)
    return df


def run_contextdp_eval(
    pipeline_cfg: dict[str, Any],
    n_boot: int = 2000,
    skip_latency: bool = False,
) -> dict[str, Any]:
    """Run locked final evaluation once on ContextDP-test for 3 tiers + 2 baselines."""
    splits_cfg = load_splits_config()
    ctx_split_df = pd.read_csv(DEFAULT_CTX_SPLIT, encoding="utf-8")
    test_split_df = ctx_splits_df = ctx_split_df[ctx_split_df["split"] == "test"].copy()
    coco = json.loads((DEFAULT_CTX_WEB / "bounding-boxes.json").read_text(encoding="utf-8"))
    cat_map = {int(c["id"]): str(c["name"]) for c in coco["categories"]}
    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)
    target_cats = list(splits_cfg["contextdp"]["target_categories"])

    lines_df, true_counts = load_contextdp_eval_lines("test", splits_cfg)
    texts = lines_df["text"].astype(str).tolist()
    headline_tier = str(pipeline_cfg["headline_tier"])

    main_rows: list[dict[str, Any]] = []
    per_cat_frames: list[pd.DataFrame] = []
    roc_curves_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cal_curves_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    headline_pred_df: pd.DataFrame | None = None
    rule8_alerts: list[str] = []

    pipelines: list[dict[str, Any]] = []
    for tier in TIER_ORDER:
        tc = pipeline_cfg["tiers"][tier]
        pipelines.append(
            {
                "key": tier,
                "tier_label": f"Tier {tc['tier_label']}",
                "model_name": str(tc["model_name"]),
                "t": float(tc["t"]),
                "g": float(tc["g"]),
                "kind": "frozen",
                "config_id": str(tc["run_id"]),
            }
        )
    pipelines.append(
        {
            "key": "always_zero",
            "tier_label": "Baseline",
            "model_name": "always_zero",
            "t": 0.5,
            "g": 1.0,
            "kind": "always_zero",
            "config_id": "always_zero",
        }
    )
    pipelines.append(
        {
            "key": "pilot_tfidf_lr_09",
            "tier_label": "Baseline",
            "model_name": "Pilot TF-IDF+LR(balanced) @0.9",
            "t": 0.9,
            "g": 1.0,
            "kind": "pilot",
            "config_id": "pilot_tfidf_lr_09",
        }
    )

    for p in pipelines:
        key = p["key"]
        run_id = f"final_contextdp_{key}"
        t0 = time.perf_counter()
        log_lines = [f"[{_now_iso()}] Starting {run_id} (dataset=contextdp, split=test)"]

        if p["kind"] == "frozen":
            _, predict_fn = load_detector_model(key)
            scores = predict_fn(texts)
        elif p["kind"] == "always_zero":
            scores = np.zeros(len(texts), dtype=float)
        elif p["kind"] == "pilot":
            _, pilot_pipe = _train_pilot_tfidf_lr(seed=42)
            scores = np.asarray(pilot_pipe.predict_proba(texts)[:, 1], dtype=float)
        else:
            raise ValueError(f"Unknown pipeline kind: {p['kind']}")

        pred_df = _format_predictions_df(
            lines_df,
            scores=scores,
            dataset="contextdp",
            split="test",
            model_name=p["model_name"],
            run_id=run_id,
        )
        eval_df = pred_df.copy()
        eval_df["category"] = lines_df["category"].tolist()

        line_res = evaluate_line_predictions(
            eval_df,
            threshold=p["t"],
            bootstrap_group="image_id",
            n_boot=n_boot,
            seed=0,
        )
        count_res = evaluate_screenshot_counting(
            eval_df,
            true_counts=true_counts,
            t=p["t"],
            g=p["g"],
            n_boot=n_boot,
            seed=0,
        )
        runtime_sec = time.perf_counter() - t0

        per_cat_df = None
        if p["kind"] == "frozen":
            per_cat_df = evaluate_per_category_contextdp(
                eval_df,
                coco_anns_by_img=anns_by_img,
                cat_map=cat_map,
                split_df=test_split_df,
                target_categories=target_cats,
                t=p["t"],
                tier_name=key,
            )
            per_cat_frames.append(per_cat_df)

        line_f1 = float(line_res["line_at_t"]["f1"])
        pres_f1 = float(count_res["presence"]["f1"])
        if line_f1 > 0.98 or pres_f1 > 0.98:
            msg = f"RULE 8 ALERT: {run_id} achieved line_f1={line_f1:.4f}, presence_f1={pres_f1:.4f} (> 0.98)!"
            rule8_alerts.append(msg)
            log_lines.append(msg)
            print(msg, file=sys.stderr)

        log_lines.append(
            f"PR-AUC={line_res['pr_auc']:.4f} ROC-AUC={line_res['roc_auc']:.4f} "
            f"F1@t={line_f1:.4f} CountMAE={count_res['count']['mae']:.4f} "
            f"NoMergeMAE={count_res['no_merge_count']['mae']:.4f} PresF1={pres_f1:.4f}"
        )

        _save_run_bundle(
            run_id=run_id,
            tier_label=p["tier_label"],
            model_name=p["model_name"],
            config_payload={
                "run_id": run_id,
                "dataset": "contextdp",
                "split": "test",
                "pipeline_key": key,
                "tier": p["tier_label"],
                "model": p["model_name"],
                "config_id": p["config_id"],
                "t": p["t"],
                "g": p["g"],
                "n_boot": n_boot,
                "seed": 42,
                "is_headline": key == headline_tier,
            },
            pred_df=pred_df,
            line_res=line_res,
            count_res=count_res,
            per_cat_df=per_cat_df,
            true_counts=true_counts,
            t=p["t"],
            g=p["g"],
            runtime_sec=runtime_sec,
            dataset="contextdp",
            split="test",
            log_lines=log_lines,
        )

        if key == headline_tier:
            headline_pred_df = pred_df

        if key != "always_zero":
            label_disp = f"{p['tier_label']}: {p['model_name']}" if p["kind"] == "frozen" else "Pilot TF-IDF+LR @0.9"
            y_arr = pred_df["y_true"].to_numpy(dtype=int)
            s_arr = pred_df["score"].to_numpy(dtype=float)
            roc_curves_map[label_disp] = (y_arr, s_arr)
            cal_curves_map[label_disp] = (y_arr, s_arr)

        main_rows.append(
            {
                "pipeline": key,
                "tier": p["tier_label"],
                "model": p["model_name"],
                "is_headline": key == headline_tier,
                "t": p["t"],
                "g": p["g"],
                "n_screens": count_res["n_screenshots"],
                "n_lines": line_res["n_samples"],
                "pr_auc": line_res["pr_auc"],
                "pr_auc_ci_low": line_res["ci_95"]["pr_auc"]["ci_low"],
                "pr_auc_ci_high": line_res["ci_95"]["pr_auc"]["ci_high"],
                "roc_auc": line_res["roc_auc"],
                "roc_auc_ci_low": line_res["ci_95"]["roc_auc"]["ci_low"],
                "roc_auc_ci_high": line_res["ci_95"]["roc_auc"]["ci_high"],
                "precision_at_t": line_res["line_at_t"]["precision"],
                "recall_at_t": line_res["line_at_t"]["recall"],
                "f1_at_t": line_f1,
                "brier": line_res["calibration"]["brier"],
                "ece": line_res["calibration"]["ece"],
                "count_mae": count_res["count"]["mae"],
                "count_mae_ci_low": count_res["ci_95"]["count_mae"]["ci_low"],
                "count_mae_ci_high": count_res["ci_95"]["count_mae"]["ci_high"],
                "no_merge_mae": count_res["no_merge_count"]["mae"],
                "count_rmse": count_res["count"]["rmse"],
                "count_bias": count_res["count"]["bias"],
                "exact_acc": count_res["count"]["exact_accuracy"],
                "within_one_acc": count_res["count"]["within_one_accuracy"],
                "skill_score": count_res["count"]["skill_score"],
                "presence_precision": count_res["presence"]["precision"],
                "presence_recall": count_res["presence"]["recall"],
                "presence_f1": pres_f1,
            }
        )

    main_df = pd.DataFrame(main_rows)
    write_table_csv_and_tex(
        main_df,
        TABLES_DIR / "contextdp_test_main.csv",
        TABLES_DIR / "contextdp_test_main.tex",
        caption="Final evaluation on ContextDP-test (33 screenshots, 773 OCR lines) across frozen tiers and baselines.",
        label="tab:contextdp_test_main",
        float_digits=4,
    )

    per_cat_all = pd.concat(per_cat_frames, ignore_index=True)
    write_table_csv_and_tex(
        per_cat_all,
        TABLES_DIR / "contextdp_test_per_category.csv",
        TABLES_DIR / "contextdp_test_per_category.tex",
        caption="Per-category detection recall and OCR coverage on ContextDP-test across frozen tiers.",
        label="tab:contextdp_test_per_category",
        float_digits=4,
    )

    # Top 30 highest-scoring ctx_neg lines from ContextDP-train using headline model
    _build_ctx_neg_noise_audit(pipeline_cfg, TABLES_DIR / "ctx_neg_noise_audit.csv", top_k=30)

    # Part H Figures
    tier_b_lc = RUNS_DIR / pipeline_cfg["tiers"]["charcnn"]["run_id"] / "figures" / "learning_curve.csv"
    tier_c_lc = RUNS_DIR / pipeline_cfg["tiers"]["transformer"]["run_id"] / "figures" / "learning_curve.csv"
    if tier_b_lc.exists() and tier_c_lc.exists():
        plot_learning_curves_summary(tier_b_lc, tier_c_lc, FIGURES_DIR / "fig_03_learning_curves", dpi=200)

    headline_run_fig = RUNS_DIR / f"final_contextdp_{headline_tier}" / "figures"
    for src_stem, dst_stem in [
        ("confusion_matrix", "fig_04_contextdp_confusion_matrix"),
        ("threshold_sweep", "fig_06_contextdp_threshold_sweep"),
        ("score_dist", "fig_07_contextdp_score_dist"),
        ("count_scatter", "fig_10_contextdp_count_scatter"),
    ]:
        for ext in (".png", ".csv"):
            src = headline_run_fig / f"{src_stem}{ext}"
            dst = FIGURES_DIR / f"{dst_stem}{ext}"
            if src.exists():
                dst.write_bytes(src.read_bytes())

    plot_roc_pr_curves(
        roc_curves_map,
        FIGURES_DIR / "fig_05_contextdp_roc_pr",
        title="ContextDP-test ROC and Precision-Recall Curves",
        dpi=200,
    )
    plot_calibration_curve(
        cal_curves_map,
        FIGURES_DIR / "fig_08_contextdp_calibration",
        title="ContextDP-test Calibration Curves",
        dpi=200,
    )
    plot_contextdp_per_category_bars(
        per_cat_all,
        FIGURES_DIR / "fig_09_contextdp_per_category",
        dpi=200,
    )

    if headline_pred_df is not None:
        _build_contextdp_error_gallery(
            headline_pred_df,
            ctx_split_df=test_split_df,
            t=float(pipeline_cfg["tiers"][headline_tier]["t"]),
            out_path=FIGURES_DIR / "fig_14_contextdp_error_gallery",
            n_each=12,
        )

    if not skip_latency:
        measure_runtime_and_memory()

    return {
        "main_df": main_df,
        "per_cat_df": per_cat_all,
        "rule8_alerts": rule8_alerts,
    }


def run_d1_eval(
    pipeline_cfg: dict[str, Any],
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run locked final evaluation once on D1-test (split == 'test') for all 3 frozen tiers."""
    d1_df = pd.read_csv(DEFAULT_D1_SPLIT, encoding="utf-8")
    d1_test = d1_df[d1_df["split"] == "test"].copy().reset_index(drop=True)
    base_df = pd.DataFrame(
        {
            "image_id": d1_test["group_id"].astype(str),
            "line_id": d1_test["row_id"].astype(int),
            "text": d1_test["text"].astype(str),
            "y_true": d1_test["label"].astype(int),
        }
    )
    texts = base_df["text"].tolist()

    main_rows: list[dict[str, Any]] = []
    roc_curves_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cal_curves_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for tier in TIER_ORDER:
        tc = pipeline_cfg["tiers"][tier]
        t_val = float(tc["t"])
        run_id = f"final_d1_{tier}"
        t0 = time.perf_counter()

        _, predict_fn = load_detector_model(tier)
        scores = predict_fn(texts)
        pred_df = _format_predictions_df(
            base_df,
            scores=scores,
            dataset="d1",
            split="test",
            model_name=str(tc["model_name"]),
            run_id=run_id,
        )
        eval_df = pred_df.copy()
        line_res = evaluate_line_predictions(
            eval_df,
            threshold=t_val,
            bootstrap_group="image_id",
            n_boot=n_boot,
            seed=0,
        )
        per_cat_df = evaluate_per_category_d1(
            eval_df,
            d1_sub_df=d1_test,
            threshold=0.5,
            tier_name=tier,
        )
        runtime_sec = time.perf_counter() - t0

        log_lines = [
            f"[{_now_iso()}] Starting {run_id} (dataset=d1, split=test, n={len(pred_df)})",
            f"PR-AUC={line_res['pr_auc']:.4f} ROC-AUC={line_res['roc_auc']:.4f} "
            f"F1@0.5={line_res['line_at_0_5']['f1']:.4f} F1@t={line_res['line_at_t']['f1']:.4f}",
        ]
        _save_run_bundle(
            run_id=run_id,
            tier_label=f"Tier {tc['tier_label']}",
            model_name=str(tc["model_name"]),
            config_payload={
                "run_id": run_id,
                "dataset": "d1",
                "split": "test",
                "pipeline_key": tier,
                "tier": f"Tier {tc['tier_label']}",
                "model": str(tc["model_name"]),
                "config_id": str(tc["run_id"]),
                "t": t_val,
                "g": None,
                "n_boot": n_boot,
                "seed": 42,
            },
            pred_df=pred_df,
            line_res=line_res,
            count_res=None,
            per_cat_df=per_cat_df,
            true_counts=None,
            t=t_val,
            g=None,
            runtime_sec=runtime_sec,
            dataset="d1",
            split="test",
            log_lines=log_lines,
        )

        label_disp = f"Tier {tc['tier_label']}: {tc['model_name']}"
        roc_curves_map[label_disp] = (pred_df["y_true"].to_numpy(dtype=int), pred_df["score"].to_numpy(dtype=float))
        cal_curves_map[label_disp] = (pred_df["y_true"].to_numpy(dtype=int), pred_df["score"].to_numpy(dtype=float))

        main_rows.append(
            {
                "tier": tier,
                "tier_label": f"Tier {tc['tier_label']}",
                "model": str(tc["model_name"]),
                "n_samples": line_res["n_samples"],
                "n_pos": line_res["n_pos"],
                "pr_auc": line_res["pr_auc"],
                "pr_auc_ci_low": line_res["ci_95"]["pr_auc"]["ci_low"],
                "pr_auc_ci_high": line_res["ci_95"]["pr_auc"]["ci_high"],
                "roc_auc": line_res["roc_auc"],
                "roc_auc_ci_low": line_res["ci_95"]["roc_auc"]["ci_low"],
                "roc_auc_ci_high": line_res["ci_95"]["roc_auc"]["ci_high"],
                "precision_at_0_5": line_res["line_at_0_5"]["precision"],
                "recall_at_0_5": line_res["line_at_0_5"]["recall"],
                "f1_at_0_5": line_res["line_at_0_5"]["f1"],
                "frozen_t": t_val,
                "precision_at_t": line_res["line_at_t"]["precision"],
                "recall_at_t": line_res["line_at_t"]["recall"],
                "f1_at_t": line_res["line_at_t"]["f1"],
                "brier": line_res["calibration"]["brier"],
                "ece": line_res["calibration"]["ece"],
            }
        )

    d1_main_df = pd.DataFrame(main_rows)
    write_table_csv_and_tex(
        d1_main_df,
        TABLES_DIR / "d1_test_main.csv",
        TABLES_DIR / "d1_test_main.tex",
        caption="Final evaluation on D1-test (337 held-out rows) across the 3 frozen tiers.",
        label="tab:d1_test_main",
        float_digits=4,
    )
    plot_roc_pr_curves(
        roc_curves_map,
        FIGURES_DIR / "fig_05_d1_roc_pr",
        title="D1-test ROC and Precision-Recall Curves",
        dpi=200,
    )
    plot_calibration_curve(
        cal_curves_map,
        FIGURES_DIR / "fig_08_d1_calibration",
        title="D1-test Calibration Curves",
        dpi=200,
    )
    return {"main_df": d1_main_df}


def _find_indian_image(app: str, stem: str) -> Path | None:
    for base in (REPO_ROOT / "indian_screens", REPO_ROOT / "indian_screens_web"):
        if not base.exists():
            continue
        app_dir = base / app if app != "_root" else base
        if not app_dir.exists():
            continue
        for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
            cand = app_dir / f"{stem}{ext}"
            if cand.exists():
                return cand
    return None


def run_indian_eval(
    pipeline_cfg: dict[str, Any],
    labels_dir: Path,
    ocr_dir: Path,
    labeller_b_dir: Path | None = None,
    n_boot: int = 2000,
) -> dict[str, Any]:
    """Run locked zero-shot final evaluation on human-labelled Indian screenshots (Phase 5D)."""
    if not labels_dir.exists():
        raise FileNotFoundError(
            f"Indian labels directory not found: {labels_dir}. Complete Phase 5C human labelling first."
        )
    label_files = sorted(labels_dir.rglob("*.json"))
    if not label_files:
        raise FileNotFoundError(
            f"No label JSON files found in {labels_dir}. Complete Phase 5C human labelling first."
        )

    rows_all: list[dict[str, Any]] = []
    true_counts_all: dict[str, int] = {}
    true_counts_certain: dict[str, int] = {}
    app_by_img: dict[str, str] = {}
    img_path_by_id: dict[str, Path | None] = {}
    total_instances = 0
    uncertain_instances = 0
    ocr_missed_instances = 0

    for lpath in label_files:
        rec = json.loads(lpath.read_text(encoding="utf-8"))
        instances = rec.get("instances", [])
        if not bool(rec.get("no_dp_confirmed", False)) and len(instances) == 0:
            continue
        rel = lpath.relative_to(labels_dir)
        app = rel.parts[0] if len(rel.parts) > 1 else "_root"
        stem = rel.stem
        img_id = f"{app}/{stem}"
        ocr_path = ocr_dir / rel
        if not ocr_path.exists():
            raise FileNotFoundError(f"Missing cached OCR JSON for labelled image {img_id}: {ocr_path}")
        ocr_data = json.loads(ocr_path.read_text(encoding="utf-8"))

        app_by_img[img_id] = app
        img_path_by_id[img_id] = _find_indian_image(app, stem)

        pos_line_ids_all: set[int] = set()
        pos_line_ids_certain: set[int] = set()
        cat_by_line: dict[int, str] = {}
        uncertain_lines: set[int] = set()

        n_cert = 0
        for inst in instances:
            total_instances += 1
            is_unc = bool(inst.get("uncertain", False))
            lids = [int(x) for x in inst.get("line_ids", [])]
            if is_unc:
                uncertain_instances += 1
            else:
                n_cert += 1
            if not lids:
                ocr_missed_instances += 1
            cat = str(inst.get("category", "OTHER"))
            for lid in lids:
                pos_line_ids_all.add(lid)
                cat_by_line[lid] = cat
                if is_unc:
                    uncertain_lines.add(lid)
                else:
                    pos_line_ids_certain.add(lid)

        true_counts_all[img_id] = len(instances)
        true_counts_certain[img_id] = n_cert

        for ln in ocr_data.get("lines", []):
            lid = int(ln["line_id"])
            lbox = ln["bbox"]
            rows_all.append(
                {
                    "image_id": img_id,
                    "app": app,
                    "split": "indian",
                    "line_id": lid,
                    "text": str(ln["text"]),
                    "conf": float(ln.get("conf", 0.0)),
                    "bbox_x": int(lbox[0]),
                    "bbox_y": int(lbox[1]),
                    "bbox_w": int(lbox[2]),
                    "bbox_h": int(lbox[3]),
                    "y_true": 1 if lid in pos_line_ids_all else 0,
                    "y_true_certain": 1 if lid in pos_line_ids_certain else 0,
                    "is_uncertain_line": lid in uncertain_lines,
                    "category": cat_by_line.get(lid, "NONE"),
                }
            )

    if not true_counts_all:
        raise RuntimeError(f"Found {len(label_files)} JSON files in {labels_dir}, but none were marked completed.")

    lines_df = pd.DataFrame(rows_all)
    texts = lines_df["text"].astype(str).tolist()
    ocr_ceiling = {
        "n_labelled_screens": len(true_counts_all),
        "total_gt_instances": total_instances,
        "uncertain_instances": uncertain_instances,
        "ocr_missed_instances": ocr_missed_instances,
        "ocr_covered_instances": total_instances - ocr_missed_instances,
        "ocr_ceiling_recall": (total_instances - ocr_missed_instances) / total_instances if total_instances else 1.0,
    }

    kappa_res = None
    if labeller_b_dir and labeller_b_dir.exists():
        kappa_res = compute_labeller_kappa(labels_dir, labeller_b_dir, ocr_dir=ocr_dir)

    main_rows: list[dict[str, Any]] = []
    per_app_rows: list[dict[str, Any]] = []
    for tier in TIER_ORDER:
        tc = pipeline_cfg["tiers"][tier]
        t_val = float(tc["t"])
        g_val = float(tc["g"])
        run_id = f"final_indian_{tier}"
        t0 = time.perf_counter()

        _, predict_fn = load_detector_model(tier)
        scores = predict_fn(texts)
        pred_df = _format_predictions_df(
            lines_df,
            scores=scores,
            dataset="indian",
            split="test",
            model_name=str(tc["model_name"]),
            run_id=run_id,
        )
        eval_df = pred_df.copy()
        eval_df["app"] = lines_df["app"].tolist()
        eval_df["category"] = lines_df["category"].tolist()

        line_all = evaluate_line_predictions(eval_df, threshold=t_val, bootstrap_group="image_id", n_boot=n_boot, seed=0)
        count_all = evaluate_screenshot_counting(eval_df, true_counts_all, t=t_val, g=g_val, n_boot=n_boot, seed=0)

        cert_df = eval_df[~lines_df["is_uncertain_line"]].copy()
        line_cert = evaluate_line_predictions(cert_df, threshold=t_val, bootstrap_group="image_id", n_boot=n_boot, seed=0)
        count_cert = evaluate_screenshot_counting(eval_df, true_counts_certain, t=t_val, g=g_val, n_boot=n_boot, seed=0)

        for app, app_df in eval_df.groupby("app"):
            app_imgs = sorted(app_df["image_id"].unique())
            app_tc = {k: true_counts_all[k] for k in app_imgs}
            app_cnt = evaluate_screenshot_counting(app_df, app_tc, t=t_val, g=g_val, n_boot=min(500, n_boot), seed=0)
            app_ap = (
                float(curve_metrics(app_df["y_true"].to_numpy(), app_df["score"].to_numpy())["pr_auc"])
                if app_df["y_true"].nunique() >= 2
                else float("nan")
            )
            per_app_rows.append(
                {
                    "tier": tier,
                    "app": app,
                    "n_screens": len(app_imgs),
                    "n_lines": len(app_df),
                    "pr_auc": app_ap,
                    "count_mae": app_cnt["count"]["mae"],
                    "presence_f1": app_cnt["presence"]["f1"],
                }
            )

        runtime_sec = time.perf_counter() - t0
        _save_run_bundle(
            run_id=run_id,
            tier_label=f"Tier {tc['tier_label']}",
            model_name=str(tc["model_name"]),
            config_payload={
                "run_id": run_id,
                "dataset": "indian",
                "split": "test",
                "pipeline_key": tier,
                "model": str(tc["model_name"]),
                "config_id": str(tc["run_id"]),
                "t": t_val,
                "g": g_val,
                "labels_dir": str(labels_dir),
            },
            pred_df=pred_df,
            line_res=line_all,
            count_res=count_all,
            per_cat_df=None,
            true_counts=true_counts_all,
            t=t_val,
            g=g_val,
            runtime_sec=runtime_sec,
            dataset="indian",
            split="test",
            log_lines=[f"[{_now_iso()}] Finished {run_id} on {len(true_counts_all)} Indian screens."],
            extra_metrics={
                "certain_only": {"line": line_cert, "counting": count_cert},
                "ocr_ceiling": ocr_ceiling,
                "kappa": kappa_res,
            },
        )
        main_rows.append(
            {
                "tier": tier,
                "model": str(tc["model_name"]),
                "t": t_val,
                "g": g_val,
                "n_screens": len(true_counts_all),
                "pr_auc_all": line_all["pr_auc"],
                "f1_all": line_all["line_at_t"]["f1"],
                "count_mae_all": count_all["count"]["mae"],
                "presence_f1_all": count_all["presence"]["f1"],
                "pr_auc_certain": line_cert["pr_auc"],
                "count_mae_certain": count_cert["count"]["mae"],
                "presence_f1_certain": count_cert["presence"]["f1"],
            }
        )

    ind_main_df = pd.DataFrame(main_rows)
    write_table_csv_and_tex(
        ind_main_df,
        TABLES_DIR / "indian_test_main.csv",
        TABLES_DIR / "indian_test_main.tex",
        caption="Zero-shot evaluation on Indian-app screenshots across frozen tiers.",
        label="tab:indian_test_main",
        float_digits=4,
    )
    per_app_df = pd.DataFrame(per_app_rows)
    write_table_csv_and_tex(
        per_app_df,
        TABLES_DIR / "indian_per_app.csv",
        TABLES_DIR / "indian_per_app.tex",
        caption="Per-app zero-shot results on Indian screenshots.",
        label="tab:indian_per_app",
        float_digits=4,
    )
    atomic_write_json(TABLES_DIR / "indian_ocr_ceiling.json", ocr_ceiling)
    if kappa_res is not None:
        atomic_write_json(TABLES_DIR / "indian_kappa.json", kappa_res)

    return {"main_df": ind_main_df, "per_app_df": per_app_df, "ocr_ceiling": ocr_ceiling, "kappa": kappa_res}


def main() -> int:
    parser = argparse.ArgumentParser(description="DarkLens locked final evaluation runner.")
    parser.add_argument(
        "--dataset",
        choices=["contextdp", "d1", "indian"],
        default=None,
        help="Target test dataset to evaluate.",
    )
    parser.add_argument("--n-boot", type=int, default=2000, help="Bootstrap iterations for 95%% CIs.")
    parser.add_argument("--skip-latency", action="store_true", help="Skip runtime/memory benchmarking.")
    parser.add_argument("--labels-dir", type=str, default=None, help="Indian labels directory override.")
    parser.add_argument("--labeller-b", type=str, default=None, help="Second labeller dir for Cohen's kappa.")
    parser.add_argument("--bench-only", action="store_true", help="Run only runtime latency & memory benchmark.")
    parser.add_argument("--internal-bench", type=str, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.internal_bench is not None:
        print(json.dumps(_run_bench_worker(args.internal_bench)))
        return 0

    if args.bench_only:
        verify_frozen_lock_strict()
        df = measure_runtime_and_memory()
        print(df.to_string(index=False))
        return 0

    if args.dataset is None:
        parser.error("--dataset is required (contextdp, d1, or indian).")

    # Step 1: Strictly verify FROZEN.lock before touching any test split or logging access.
    try:
        pipeline_cfg = verify_frozen_lock_strict()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 3

    cmd_str = " ".join(sys.argv)
    if args.dataset == "contextdp":
        log_test_access("contextdp", "classical;charcnn;transformer;always_zero;pilot_tfidf_lr_09", cmd_str)
        res = run_contextdp_eval(pipeline_cfg, n_boot=args.n_boot, skip_latency=args.skip_latency)
        print("=== ContextDP-test Summary ===")
        print(res["main_df"][["pipeline", "pr_auc", "roc_auc", "f1_at_t", "count_mae", "no_merge_mae", "presence_f1"]].to_string(index=False))
        if res["rule8_alerts"]:
            print("\n".join(res["rule8_alerts"]))
        return 0

    if args.dataset == "d1":
        log_test_access("d1", "classical;charcnn;transformer", cmd_str)
        res = run_d1_eval(pipeline_cfg, n_boot=args.n_boot)
        print("=== D1-test Summary ===")
        print(res["main_df"][["tier", "model", "pr_auc", "roc_auc", "f1_at_0_5", "f1_at_t", "brier", "ece"]].to_string(index=False))
        return 0

    if args.dataset == "indian":
        labels_dir = Path(args.labels_dir) if args.labels_dir else (REPO_ROOT / "labeling" / "labels")
        ocr_dir = REPO_ROOT / "data" / "interim" / "ocr" / "indian"
        lab_b = Path(args.labeller_b) if args.labeller_b else None
        log_test_access("indian", "classical;charcnn;transformer", cmd_str)
        res = run_indian_eval(pipeline_cfg, labels_dir=labels_dir, ocr_dir=ocr_dir, labeller_b_dir=lab_b, n_boot=args.n_boot)
        print("=== Indian-app Summary ===")
        print(res["main_df"].to_string(index=False))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
