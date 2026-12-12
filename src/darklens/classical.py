"""Tier A classical NLP dark-pattern classifiers for DarkLens."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import re
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from darklens.augment import augment_texts
from darklens.data import build_training_table, load_contextdp_eval_lines
from darklens.metrics import (
    bootstrap_ci,
    calibration_metrics,
    curve_metrics,
    line_metrics,
    pick_operating_points,
    threshold_sweep,
)
from darklens.plots import (
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_roc_pr_curves,
    plot_score_distribution,
    plot_threshold_sweep,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "config" / "train_classical.json"
DEFAULT_D1_SPLIT_PATH = ROOT / "data" / "splits" / "d1_split.csv"
DEFAULT_RUNS_DIR = ROOT / "results" / "runs"
DEFAULT_INDEX_PATH = ROOT / "results" / "INDEX.csv"
DEFAULT_BEST_DIR = ROOT / "models" / "classical" / "best"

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

INDEX_COLUMNS = [
    "run_id",
    "tier",
    "model",
    "config_id",
    "cfg_id",
    "seed",
    "ocr_noise",
    "ctx_neg",
    "ctx_pos",
    "n_train",
    "d1_val_pr_auc",
    "d1_val_roc_auc",
    "d1_val_f1",
    "contextdp_val_pr_auc",
    "contextdp_val_roc_auc",
    "contextdp_val_f1",
    "contextdp_val_max_f1",
    "contextdp_val_precision",
    "contextdp_val_recall",
    "ctx_val_pr_auc",
    "ctx_val_roc_auc",
    "ctx_val_f1_05",
    "ctx_val_max_f1",
    "ctx_val_brier",
    "ctx_val_ece",
    "train_time_sec",
    "runtime_sec",
    "run_dir",
    "timestamp",
]


class DigitMasker(BaseEstimator, TransformerMixin):
    """Replace digit sequences with a fixed placeholder token ('0' by default)."""

    def __init__(self, replacement: str = "0") -> None:
        self.replacement = replacement

    def fit(self, X: Sequence[str], y: Any = None) -> "DigitMasker":
        return self

    def transform(self, X: Sequence[str]) -> list[str]:
        pattern = re.compile(r"\d+")
        return [pattern.sub(self.replacement, "" if item is None else str(item)) for item in X]


def _now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _to_json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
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


def _atomic_write_json(path: Path, data: Any) -> None:
    _atomic_write_text(path, json.dumps(_to_json_safe(data), indent=2) + "\n")


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


@contextmanager
def _index_lock(index_path: Path):
    lock_path = index_path.parent / ".index.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "w", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def append_index_row(index_path: Path, row: dict[str, Any]) -> None:
    """Safely upsert one run row into results/INDEX.csv under an exclusive file lock."""
    with _index_lock(index_path):
        existing_rows: list[dict[str, Any]] = []
        fieldnames = list(INDEX_COLUMNS)
        if index_path.exists() and index_path.stat().st_size > 0:
            with open(index_path, "r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                if reader.fieldnames:
                    fieldnames = list(reader.fieldnames)
                    for k in row.keys():
                        if k not in fieldnames:
                            fieldnames.append(k)
                existing_rows = list(reader)

        updated_rows: list[dict[str, Any]] = []
        replaced = False
        for r in existing_rows:
            if r.get("run_id") == str(row["run_id"]):
                updated_rows.append({k: row.get(k, "") for k in fieldnames})
                replaced = True
            else:
                updated_rows.append({k: r.get(k, "") for k in fieldnames})
        if not replaced:
            updated_rows.append({k: row.get(k, "") for k in fieldnames})

        tmp = index_path.with_name(f".{index_path.name}.tmp")
        with open(tmp, "w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for r in updated_rows:
                writer.writerow(r)
        os.replace(tmp, index_path)


def build_feature_union(cfg: dict[str, Any]) -> FeatureUnion:
    """Construct TF-IDF word (1-2) + char_wb (2-5) FeatureUnion."""
    feat_cfg = cfg["features"]
    w_cfg = feat_cfg["word_tfidf"]
    c_cfg = feat_cfg["char_tfidf"]

    word_vec = TfidfVectorizer(
        ngram_range=tuple(w_cfg["ngram_range"]),
        sublinear_tf=bool(w_cfg["sublinear_tf"]),
    )
    char_vec = TfidfVectorizer(
        analyzer=str(c_cfg["analyzer"]),
        ngram_range=tuple(c_cfg["ngram_range"]),
        sublinear_tf=bool(c_cfg["sublinear_tf"]),
    )
    return FeatureUnion([("word", word_vec), ("char", char_vec)])


def iter_candidate_specs(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand the classical model hyperparameter grid into deterministic specs."""
    model_seed = int(cfg.get("model_seed", 0))
    specs: list[dict[str, Any]] = []
    for block in cfg["models"]:
        family = block["family"]
        if family == "LogisticRegression":
            for c_val in block["C_grid"]:
                specs.append(
                    {
                        "family": family,
                        "model_id": f"LogisticRegression(C={float(c_val):g})",
                        "params": {
                            "C": float(c_val),
                            "class_weight": block.get("class_weight", "balanced"),
                            "max_iter": int(block.get("max_iter", 2000)),
                            "random_state": model_seed,
                        },
                        "reg_rank": float(c_val),
                    }
                )
        elif family == "LinearSVC_Calibrated":
            for c_val in block["C_grid"]:
                specs.append(
                    {
                        "family": family,
                        "model_id": f"LinearSVC_Calibrated(C={float(c_val):g})",
                        "params": {
                            "C": float(c_val),
                            "max_iter": int(block.get("max_iter", 5000)),
                            "calibration_method": block.get("calibration_method", "sigmoid"),
                            "calibration_cv": int(block.get("calibration_cv", 5)),
                            "random_state": model_seed,
                        },
                        "reg_rank": float(c_val),
                    }
                )
        elif family == "ComplementNB":
            for alpha in block["alpha_grid"]:
                specs.append(
                    {
                        "family": family,
                        "model_id": f"ComplementNB(alpha={float(alpha):g})",
                        "params": {"alpha": float(alpha)},
                        "reg_rank": -float(alpha),  # larger alpha = stronger smoothing = simpler
                    }
                )
        else:
            raise ValueError(f"Unsupported model family: {family}")
    return specs


def make_estimator(spec: dict[str, Any]) -> BaseEstimator:
    """Instantiate a scikit-learn classifier from a candidate spec."""
    family = spec["family"]
    p = spec["params"]
    if family == "LogisticRegression":
        return LogisticRegression(
            C=float(p["C"]),
            class_weight=p.get("class_weight", "balanced"),
            max_iter=int(p.get("max_iter", 2000)),
            random_state=int(p.get("random_state", 0)),
        )
    if family == "LinearSVC_Calibrated":
        base = LinearSVC(
            C=float(p["C"]),
            max_iter=int(p.get("max_iter", 5000)),
            random_state=int(p.get("random_state", 0)),
        )
        cv = StratifiedKFold(
            n_splits=int(p.get("calibration_cv", 5)),
            shuffle=True,
            random_state=int(p.get("random_state", 0)),
        )
        return CalibratedClassifierCV(
            estimator=base,
            method=str(p.get("calibration_method", "sigmoid")),
            cv=cv,
        )
    if family == "ComplementNB":
        return ComplementNB(alpha=float(p["alpha"]))
    raise ValueError(f"Unsupported model family: {family}")


def select_best_candidate(
    candidates: list[dict[str, Any]],
    selection_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Select winning candidate by ContextDP-val PR-AUC, tie-break (<0.01) D1-val F1, then simpler model."""
    tol = float(selection_cfg.get("tie_break_tol", 0.01))
    order_list = selection_cfg.get(
        "simplicity_order",
        ["ComplementNB", "LogisticRegression", "LinearSVC_Calibrated"],
    )
    simplicity_rank = {name: idx for idx, name in enumerate(order_list)}

    max_pr_auc = max(float(c["ctx_val_pr_auc"]) for c in candidates)
    pr_pool = [c for c in candidates if float(c["ctx_val_pr_auc"]) >= max_pr_auc - tol]

    max_d1_f1 = max(float(c["d1_val_f1"]) for c in pr_pool)
    f1_pool = [c for c in pr_pool if float(c["d1_val_f1"]) >= max_d1_f1 - 1e-9]

    def _complexity_key(c: dict[str, Any]) -> tuple[int, float, int, float]:
        fam_rank = simplicity_rank.get(str(c["family"]), 99)
        reg_rank = float(c.get("reg_rank", 0.0))
        n_switches = int(c.get("n_switches", 0))
        return (fam_rank, reg_rank, n_switches, -float(c["ctx_val_pr_auc"]))

    return min(f1_pool, key=_complexity_key)


def _compute_split_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    groups: np.ndarray,
    boot_n: int = 2000,
    boot_seed: int = 0,
) -> dict[str, Any]:
    """Compute scalar, curve, calibration, operating-point, and CI metrics."""
    lm_05 = line_metrics(y_true, scores, threshold=0.5)
    cm = curve_metrics(y_true, scores)
    cal = calibration_metrics(y_true, scores, n_bins=10)
    ops = pick_operating_points(y_true, scores)

    eval_df = pd.DataFrame({"y_true": y_true, "score": scores, "group": groups})
    ci_pr = bootstrap_ci(
        lambda d: curve_metrics(d["y_true"], d["score"])["pr_auc"],
        eval_df,
        group="group",
        n=boot_n,
        seed=boot_seed,
    )
    ci_roc = bootstrap_ci(
        lambda d: curve_metrics(d["y_true"], d["score"])["roc_auc"],
        eval_df,
        group="group",
        n=boot_n,
        seed=boot_seed + 1,
    )
    ci_f1_05 = bootstrap_ci(
        lambda d: line_metrics(d["y_true"], d["score"], threshold=0.5)["f1"],
        eval_df,
        group="group",
        n=boot_n,
        seed=boot_seed + 2,
    )

    return {
        "n_samples": int(len(y_true)),
        "n_pos": int(np.sum(y_true == 1)),
        "prevalence": float(cm["prevalence"]),
        "pr_auc": float(cm["pr_auc"]),
        "roc_auc": float(cm["roc_auc"]),
        "line_at_0_5": lm_05,
        "calibration": {
            "brier": float(cal["brier"]),
            "log_loss": float(cal["log_loss"]),
            "ece": float(cal["ece"]),
            "bin_stats": cal["bin_stats"],
        },
        "operating_points": ops,
        "ci_95": {
            "pr_auc": ci_pr,
            "roc_auc": ci_roc,
            "f1_at_0_5": ci_f1_05,
        },
    }


def _build_predictions_df(
    d1_val_df: pd.DataFrame,
    d1_scores: np.ndarray,
    ctx_val_df: pd.DataFrame,
    ctx_scores: np.ndarray,
    model_id: str,
    run_id: str,
) -> pd.DataFrame:
    """Create unified predictions.csv matching the shared DarkLens schema."""
    d1_pred = pd.DataFrame(
        {
            "unit_id": [f"d1_val_{rid}" for rid in d1_val_df["row_id"].astype(int)],
            "dataset": "d1",
            "split": "val",
            "image_id": d1_val_df["page_id"].astype(str).tolist(),
            "line_id": d1_val_df["row_id"].astype(int).tolist(),
            "text": d1_val_df["text"].astype(str).tolist(),
            "bbox_x": np.nan,
            "bbox_y": np.nan,
            "bbox_w": np.nan,
            "bbox_h": np.nan,
            "y_true": d1_val_df["label"].astype(int).tolist(),
            "score": np.asarray(d1_scores, dtype=float).tolist(),
            "model": model_id,
            "run_id": run_id,
        }
    )

    ctx_pred = pd.DataFrame(
        {
            "unit_id": [
                f"contextdp_val_{img}_{lid}"
                for img, lid in zip(ctx_val_df["image_id"], ctx_val_df["line_id"])
            ],
            "dataset": "contextdp",
            "split": "val",
            "image_id": ctx_val_df["image_id"].astype(str).tolist(),
            "line_id": ctx_val_df["line_id"].astype(int).tolist(),
            "text": ctx_val_df["text"].astype(str).tolist(),
            "bbox_x": ctx_val_df["bbox_x"].astype(int).tolist(),
            "bbox_y": ctx_val_df["bbox_y"].astype(int).tolist(),
            "bbox_w": ctx_val_df["bbox_w"].astype(int).tolist(),
            "bbox_h": ctx_val_df["bbox_h"].astype(int).tolist(),
            "y_true": ctx_val_df["y_true"].astype(int).tolist(),
            "score": np.asarray(ctx_scores, dtype=float).tolist(),
            "model": model_id,
            "run_id": run_id,
        }
    )

    combined = pd.concat([d1_pred, ctx_pred], ignore_index=True)
    return combined[PREDICTION_COLUMNS]


def _generate_run_figures(
    figures_dir: Path,
    run_id: str,
    model_id: str,
    y_d1: np.ndarray,
    s_d1: np.ndarray,
    y_ctx: np.ndarray,
    s_ctx: np.ndarray,
    ctx_ops: dict[str, Any],
) -> None:
    """Save required PNG (>=200 dpi) + CSV figure pairs for a run."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    max_f1_op = ctx_ops.get("max_f1")
    cm_thresh = float(max_f1_op["threshold"]) if isinstance(max_f1_op, dict) else 0.5

    plot_confusion_matrix(
        y_ctx,
        s_ctx,
        figures_dir / "confusion_matrix_contextdp_val",
        threshold=cm_thresh,
        title=f"{run_id} ({model_id}) - ContextDP-val CM @ t={cm_thresh:.3f}",
    )
    plot_confusion_matrix(
        y_d1,
        s_d1,
        figures_dir / "confusion_matrix_d1_val",
        threshold=0.5,
        title=f"{run_id} ({model_id}) - D1-val CM @ t=0.500",
    )
    plot_roc_pr_curves(
        {f"{model_id}": (y_ctx, s_ctx)},
        figures_dir / "roc_pr_contextdp_val",
        title=f"{run_id} - ContextDP-val ROC & PR",
    )
    plot_roc_pr_curves(
        {f"{model_id}": (y_d1, s_d1)},
        figures_dir / "roc_pr_d1_val",
        title=f"{run_id} - D1-val ROC & PR",
    )
    sweep_df = threshold_sweep(y_ctx, s_ctx)
    plot_threshold_sweep(
        sweep_df,
        figures_dir / "threshold_sweep_contextdp_val",
        operating_points=ctx_ops,
        title=f"{run_id} - ContextDP-val Threshold Sweep",
    )
    plot_score_distribution(
        y_ctx,
        s_ctx,
        figures_dir / "score_dist_contextdp_val",
        threshold=cm_thresh,
        title=f"{run_id} - ContextDP-val Score Distribution",
    )
    plot_calibration_curve(
        {f"{model_id} (ContextDP-val)": (y_ctx, s_ctx), f"{model_id} (D1-val)": (y_d1, s_d1)},
        figures_dir / "calibration_contextdp_val",
        title=f"{run_id} - Calibration Curves",
    )


def _prepare_training_texts(
    switch_cfg: dict[str, Any],
    seed: int,
    ocr_noise_p: float,
) -> tuple[list[str], np.ndarray, dict[str, int]]:
    """Build training table via build_training_table and apply seeded OCR noise if enabled."""
    ctx_neg = bool(switch_cfg["ctx_neg"])
    ctx_pos = bool(switch_cfg["ctx_pos"])
    ocr_noise = bool(switch_cfg["ocr_noise"])
    sources = list(switch_cfg["sources"])

    df = build_training_table(
        {
            "include_d1": True,
            "include_contextdp": (ctx_neg or ctx_pos),
            "sources": sources,
            "seed": seed,
        }
    )
    texts = df["text"].astype(str).tolist()
    if ocr_noise:
        d1_mask = (df["source"] == "d1").tolist()
        texts = augment_texts(texts, seed=seed, p=ocr_noise_p, mask=d1_mask)

    labels = df["label"].to_numpy(dtype=int)
    source_counts = {str(k): int(v) for k, v in df["source"].value_counts().to_dict().items()}
    return texts, labels, source_counts


def _build_index_row(
    run_config: dict[str, Any],
    run_metrics: dict[str, Any],
    run_dir: Path,
) -> dict[str, Any]:
    d1_m = run_metrics["d1_val"]
    ctx_m = run_metrics["contextdp_val"]
    max_f1_op = ctx_m["operating_points"].get("max_f1")
    ctx_max_f1 = float(max_f1_op["f1"]) if isinstance(max_f1_op, dict) else float("nan")
    runtime_sec = float(run_metrics["runtime_sec"])
    return {
        "run_id": run_config["run_id"],
        "tier": "A",
        "model": run_config["best_model"]["model_id"],
        "config_id": run_config["cfg_id"],
        "cfg_id": run_config["cfg_id"],
        "seed": int(run_config["model_seed"]),
        "ocr_noise": bool(run_config["ocr_noise"]),
        "ctx_neg": bool(run_config["ctx_neg"]),
        "ctx_pos": bool(run_config["ctx_pos"]),
        "n_train": int(run_config["n_train"]),
        "d1_val_pr_auc": f"{d1_m['pr_auc']:.6f}",
        "d1_val_roc_auc": f"{d1_m['roc_auc']:.6f}",
        "d1_val_f1": f"{d1_m['line_at_0_5']['f1']:.6f}",
        "contextdp_val_pr_auc": f"{ctx_m['pr_auc']:.6f}",
        "contextdp_val_roc_auc": f"{ctx_m['roc_auc']:.6f}",
        "contextdp_val_f1": f"{ctx_m['line_at_0_5']['f1']:.6f}",
        "contextdp_val_max_f1": f"{ctx_max_f1:.6f}" if not math.isnan(ctx_max_f1) else "",
        "contextdp_val_precision": f"{ctx_m['line_at_0_5']['precision']:.6f}",
        "contextdp_val_recall": f"{ctx_m['line_at_0_5']['recall']:.6f}",
        "ctx_val_pr_auc": f"{ctx_m['pr_auc']:.6f}",
        "ctx_val_roc_auc": f"{ctx_m['roc_auc']:.6f}",
        "ctx_val_f1_05": f"{ctx_m['line_at_0_5']['f1']:.6f}",
        "ctx_val_max_f1": f"{ctx_max_f1:.6f}" if not math.isnan(ctx_max_f1) else "",
        "ctx_val_brier": f"{ctx_m['calibration']['brier']:.6f}",
        "ctx_val_ece": f"{ctx_m['calibration']['ece']:.6f}",
        "train_time_sec": f"{runtime_sec:.3f}",
        "runtime_sec": f"{runtime_sec:.3f}",
        "run_dir": str(run_dir.relative_to(ROOT)),
        "timestamp": run_config["timestamp"],
    }


def run_switch_config(
    switch_cfg: dict[str, Any],
    cfg: dict[str, Any],
    d1_val_df: pd.DataFrame,
    ctx_val_df: pd.DataFrame,
    runs_dir: Path,
    index_path: Path,
    force: bool = False,
) -> tuple[dict[str, Any], Pipeline | None]:
    """Train and evaluate all classical models for one switch config; persist winning run."""
    cfg_id = str(switch_cfg["cfg_id"])
    run_id = f"tierA_{cfg_id}"
    run_dir = runs_dir / run_id
    done_marker = run_dir / "DONE"

    if done_marker.exists() and not force:
        saved_metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
        saved_cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
        model_path = run_dir / "model.joblib"
        loaded_pipe = joblib.load(model_path) if model_path.exists() else None
        append_index_row(index_path, _build_index_row(saved_cfg, saved_metrics, run_dir))
        summary = {
            "run_id": run_id,
            "cfg_id": cfg_id,
            "family": saved_cfg["best_model"]["family"],
            "model_id": saved_cfg["best_model"]["model_id"],
            "reg_rank": float(saved_cfg["best_model"]["reg_rank"]),
            "n_switches": int(switch_cfg["ocr_noise"]) + int(switch_cfg["ctx_neg"]) + int(switch_cfg["ctx_pos"]),
            "ctx_val_pr_auc": float(saved_metrics["contextdp_val"]["pr_auc"]),
            "d1_val_f1": float(saved_metrics["d1_val"]["line_at_0_5"]["f1"]),
            "metrics": saved_metrics,
            "config": saved_cfg,
            "run_dir": str(run_dir.relative_to(ROOT)),
        }
        return summary, loaded_pipe

    t0 = time.perf_counter()
    seed = int(cfg.get("seed", 42))
    ocr_noise_p = float(cfg.get("ocr_noise_p", 0.3))
    replacement = str(cfg.get("digit_mask_replacement", "0"))

    log_lines: list[str] = [f"[{_now_iso()}] Starting {run_id}"]
    train_texts, y_train, source_counts = _prepare_training_texts(switch_cfg, seed=seed, ocr_noise_p=ocr_noise_p)
    log_lines.append(
        f"Training rows: {len(train_texts)} | pos={int(np.sum(y_train == 1))} neg={int(np.sum(y_train == 0))} | sources={source_counts}"
    )

    d1_val_texts = d1_val_df["text"].astype(str).tolist()
    y_d1 = d1_val_df["label"].to_numpy(dtype=int)
    d1_groups = d1_val_df["group_id"].to_numpy()

    ctx_val_texts = ctx_val_df["text"].astype(str).tolist()
    y_ctx = ctx_val_df["y_true"].to_numpy(dtype=int)
    ctx_groups = ctx_val_df["image_id"].astype(str).to_numpy()

    # Fit digit masker + TF-IDF FeatureUnion once per switch config for fast grid evaluation
    digit_masker = DigitMasker(replacement=replacement)
    feat_union = build_feature_union(cfg)

    masked_train = digit_masker.fit_transform(train_texts)
    X_train_vec = feat_union.fit_transform(masked_train)
    X_d1_vec = feat_union.transform(digit_masker.transform(d1_val_texts))
    X_ctx_vec = feat_union.transform(digit_masker.transform(ctx_val_texts))
    log_lines.append(f"TF-IDF feature matrix shape: {X_train_vec.shape}")

    specs = iter_candidate_specs(cfg)
    candidates: list[dict[str, Any]] = []
    n_switches = int(switch_cfg["ocr_noise"]) + int(switch_cfg["ctx_neg"]) + int(switch_cfg["ctx_pos"])

    for spec in specs:
        est = make_estimator(spec)
        est.fit(X_train_vec, y_train)
        s_d1 = np.clip(est.predict_proba(X_d1_vec)[:, 1], 0.0, 1.0)
        s_ctx = np.clip(est.predict_proba(X_ctx_vec)[:, 1], 0.0, 1.0)

        d1_cm = curve_metrics(y_d1, s_d1)
        d1_lm = line_metrics(y_d1, s_d1, threshold=0.5)
        ctx_cm = curve_metrics(y_ctx, s_ctx)
        ctx_lm = line_metrics(y_ctx, s_ctx, threshold=0.5)
        ctx_cal = calibration_metrics(y_ctx, s_ctx)

        rec = {
            "family": spec["family"],
            "model_id": spec["model_id"],
            "params": spec["params"],
            "reg_rank": spec["reg_rank"],
            "n_switches": n_switches,
            "d1_val_pr_auc": float(d1_cm["pr_auc"]),
            "d1_val_roc_auc": float(d1_cm["roc_auc"]),
            "d1_val_f1": float(d1_lm["f1"]),
            "ctx_val_pr_auc": float(ctx_cm["pr_auc"]),
            "ctx_val_roc_auc": float(ctx_cm["roc_auc"]),
            "ctx_val_f1_05": float(ctx_lm["f1"]),
            "ctx_val_brier": float(ctx_cal["brier"]),
            "ctx_val_ece": float(ctx_cal["ece"]),
            "_estimator": est,
            "_s_d1": s_d1,
            "_s_ctx": s_ctx,
        }
        candidates.append(rec)
        log_lines.append(
            f"  {spec['model_id']}: ctx_PR-AUC={rec['ctx_val_pr_auc']:.4f}, "
            f"ctx_ROC-AUC={rec['ctx_val_roc_auc']:.4f}, ctx_F1@0.5={rec['ctx_val_f1_05']:.4f}, "
            f"d1_F1@0.5={rec['d1_val_f1']:.4f}"
        )

    winner = select_best_candidate(candidates, cfg["selection"])
    best_pipe = Pipeline(
        [
            ("digit_mask", digit_masker),
            ("features", feat_union),
            ("clf", winner["_estimator"]),
        ]
    )

    # Verify end-to-end Pipeline inference matches vectorized predictions exactly
    pipe_s_ctx = np.clip(best_pipe.predict_proba(ctx_val_texts)[:, 1], 0.0, 1.0)
    pipe_s_d1 = np.clip(best_pipe.predict_proba(d1_val_texts)[:, 1], 0.0, 1.0)
    if not np.allclose(pipe_s_ctx, winner["_s_ctx"], atol=1e-9):
        raise RuntimeError(f"Pipeline output mismatch on ContextDP-val for {run_id}")
    if not np.allclose(pipe_s_d1, winner["_s_d1"], atol=1e-9):
        raise RuntimeError(f"Pipeline output mismatch on D1-val for {run_id}")

    d1_metrics = _compute_split_metrics(y_d1, pipe_s_d1, d1_groups, boot_n=2000, boot_seed=seed)
    ctx_metrics = _compute_split_metrics(y_ctx, pipe_s_ctx, ctx_groups, boot_n=2000, boot_seed=seed + 10)
    runtime_sec = float(time.perf_counter() - t0)

    log_lines.append(
        f"SELECTED {winner['model_id']} | ctx_PR-AUC={ctx_metrics['pr_auc']:.4f} "
        f"| d1_F1={d1_metrics['line_at_0_5']['f1']:.4f} | runtime={runtime_sec:.2f}s"
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    grid_table = [
        {k: v for k, v in c.items() if not k.startswith("_")}
        for c in candidates
    ]

    run_config = {
        "run_id": run_id,
        "tier": "A",
        "cfg_id": cfg_id,
        "seed": seed,
        "model_seed": int(cfg.get("model_seed", 0)),
        "ocr_noise": bool(switch_cfg["ocr_noise"]),
        "ocr_noise_p": ocr_noise_p if switch_cfg["ocr_noise"] else 0.0,
        "ctx_neg": bool(switch_cfg["ctx_neg"]),
        "ctx_pos": bool(switch_cfg["ctx_pos"]),
        "sources": list(switch_cfg["sources"]),
        "source_counts": source_counts,
        "n_train": len(train_texts),
        "digit_mask_replacement": replacement,
        "features": cfg["features"],
        "best_model": {
            "family": winner["family"],
            "model_id": winner["model_id"],
            "params": winner["params"],
            "reg_rank": winner["reg_rank"],
        },
        "runtime_sec": runtime_sec,
        "timestamp": _now_iso(),
    }

    run_metrics = {
        "run_id": run_id,
        "cfg_id": cfg_id,
        "model": winner["model_id"],
        "runtime_sec": runtime_sec,
        "d1_val": d1_metrics,
        "contextdp_val": ctx_metrics,
        "grid_results": grid_table,
    }

    preds_df = _build_predictions_df(
        d1_val_df=d1_val_df,
        d1_scores=pipe_s_d1,
        ctx_val_df=ctx_val_df,
        ctx_scores=pipe_s_ctx,
        model_id=winner["model_id"],
        run_id=run_id,
    )

    _atomic_write_json(run_dir / "config.json", run_config)
    _atomic_write_json(run_dir / "metrics.json", run_metrics)
    _atomic_write_csv(preds_df, run_dir / "predictions.csv")

    tmp_joblib = run_dir / ".model.joblib.tmp"
    joblib.dump(best_pipe, tmp_joblib)
    os.replace(tmp_joblib, run_dir / "model.joblib")

    _generate_run_figures(
        figures_dir=run_dir / "figures",
        run_id=run_id,
        model_id=winner["model_id"],
        y_d1=y_d1,
        s_d1=pipe_s_d1,
        y_ctx=y_ctx,
        s_ctx=pipe_s_ctx,
        ctx_ops=ctx_metrics["operating_points"],
    )

    _atomic_write_text(run_dir / "log.txt", "\n".join(log_lines) + "\n")
    _atomic_write_text(done_marker, f"completed_at={_now_iso()}\n")

    append_index_row(index_path, _build_index_row(run_config, run_metrics, run_dir))

    summary = {
        "run_id": run_id,
        "cfg_id": cfg_id,
        "family": winner["family"],
        "model_id": winner["model_id"],
        "reg_rank": float(winner["reg_rank"]),
        "n_switches": n_switches,
        "ctx_val_pr_auc": float(ctx_metrics["pr_auc"]),
        "d1_val_f1": float(d1_metrics["line_at_0_5"]["f1"]),
        "metrics": run_metrics,
        "config": run_config,
        "run_dir": str(run_dir.relative_to(ROOT)),
    }
    return summary, best_pipe


def save_best_classical_model(
    best_summary: dict[str, Any],
    best_pipe: Pipeline,
    all_summaries: list[dict[str, Any]],
    best_dir: Path,
) -> None:
    """Save the overall best Tier A pipeline, config.json, and model_card.md."""
    best_dir.mkdir(parents=True, exist_ok=True)
    tmp_joblib = best_dir / ".model.joblib.tmp"
    joblib.dump(best_pipe, tmp_joblib)
    os.replace(tmp_joblib, best_dir / "model.joblib")

    best_cfg = best_summary["config"]
    best_met = best_summary["metrics"]
    ctx_val = best_met["contextdp_val"]
    d1_val = best_met["d1_val"]

    saved_config = {
        "tier": "A",
        "selected_run_id": best_summary["run_id"],
        "cfg_id": best_summary["cfg_id"],
        "model": best_summary["model_id"],
        "family": best_summary["family"],
        "params": best_cfg["best_model"]["params"],
        "switches": {
            "ocr_noise": best_cfg["ocr_noise"],
            "ctx_neg": best_cfg["ctx_neg"],
            "ctx_pos": best_cfg["ctx_pos"],
        },
        "sources": best_cfg["sources"],
        "n_train": best_cfg["n_train"],
        "digit_mask_replacement": best_cfg["digit_mask_replacement"],
        "validation_metrics": {
            "contextdp_val_pr_auc": ctx_val["pr_auc"],
            "contextdp_val_roc_auc": ctx_val["roc_auc"],
            "contextdp_val_f1_at_0_5": ctx_val["line_at_0_5"]["f1"],
            "contextdp_val_brier": ctx_val["calibration"]["brier"],
            "contextdp_val_ece": ctx_val["calibration"]["ece"],
            "contextdp_val_operating_points": ctx_val["operating_points"],
            "d1_val_pr_auc": d1_val["pr_auc"],
            "d1_val_roc_auc": d1_val["roc_auc"],
            "d1_val_f1_at_0_5": d1_val["line_at_0_5"]["f1"],
        },
        "saved_at": _now_iso(),
    }
    _atomic_write_json(best_dir / "config.json", saved_config)

    max_f1_op = ctx_val["operating_points"].get("max_f1")
    max_f1_str = (
        f"{max_f1_op['f1']:.4f} @ t={max_f1_op['threshold']:.4f}"
        if isinstance(max_f1_op, dict)
        else "N/A"
    )
    rows_md = []
    for s in sorted(all_summaries, key=lambda x: x["ctx_val_pr_auc"], reverse=True):
        m = s["metrics"]
        c_max = m["contextdp_val"]["operating_points"].get("max_f1")
        c_max_f1 = f"{c_max['f1']:.4f}" if isinstance(c_max, dict) else "N/A"
        rows_md.append(
            f"| {s['run_id']} | {s['model_id']} | {m['contextdp_val']['pr_auc']:.4f} | "
            f"{m['contextdp_val']['roc_auc']:.4f} | {c_max_f1} | {m['d1_val']['line_at_0_5']['f1']:.4f} |"
        )

    card_lines = [
        "# Model Card: DarkLens Tier A Classical Best Model",
        "",
        f"- **Selected Run ID**: `{best_summary['run_id']}`",
        f"- **Model**: `{best_summary['model_id']}`",
        f"- **Data Switches**: `ocr_noise={best_cfg['ocr_noise']}`, `ctx_neg={best_cfg['ctx_neg']}`, `ctx_pos={best_cfg['ctx_pos']}`",
        f"- **Training Samples**: {best_cfg['n_train']} (`{best_cfg['source_counts']}`)",
        "- **Pipeline Steps**: `DigitMasker(r'\\d+' -> '0')` -> `FeatureUnion(TF-IDF word(1,2) + TF-IDF char_wb(2,5), sublinear_tf=True)` -> classifier",
        "",
        "## Validation Performance (No Test Data Touched)",
        f"- **ContextDP-val PR-AUC (primary)**: {ctx_val['pr_auc']:.4f} (95% CI [{ctx_val['ci_95']['pr_auc']['ci_low']:.4f}, {ctx_val['ci_95']['pr_auc']['ci_high']:.4f}])",
        f"- **ContextDP-val ROC-AUC**: {ctx_val['roc_auc']:.4f}",
        f"- **ContextDP-val F1 @ 0.50**: {ctx_val['line_at_0_5']['f1']:.4f}",
        f"- **ContextDP-val Max-F1**: {max_f1_str}",
        f"- **ContextDP-val Calibration**: Brier={ctx_val['calibration']['brier']:.4f}, ECE={ctx_val['calibration']['ece']:.4f}",
        f"- **D1-val PR-AUC / F1 @ 0.50**: {d1_val['pr_auc']:.4f} / {d1_val['line_at_0_5']['f1']:.4f}",
        "",
        "## 8-Switch Ablation Leaderboard (Validation)",
        "| Run ID | Best Classifier | ContextDP-val PR-AUC | ContextDP-val ROC-AUC | ContextDP-val Max-F1 | D1-val F1@0.5 |",
        "|---|---|---:|---:|---:|---:|",
        *rows_md,
        "",
    ]
    _atomic_write_text(best_dir / "model_card.md", "\n".join(card_lines))


def train_and_evaluate_all(
    config_path: Path = DEFAULT_CONFIG_PATH,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    index_path: Path = DEFAULT_INDEX_PATH,
    best_dir: Path = DEFAULT_BEST_DIR,
    force: bool = False,
) -> dict[str, Any]:
    """Run full 8-switch x 11-model Tier A grid and save best pipeline."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))

    d1_df = pd.read_csv(DEFAULT_D1_SPLIT_PATH, encoding="utf-8")
    d1_val_df = d1_df[d1_df["split"] == "val"].reset_index(drop=True)
    ctx_val_df, _ = load_contextdp_eval_lines("val")

    summaries: list[dict[str, Any]] = []
    pipes_by_run: dict[str, Pipeline] = {}

    for switch_cfg in cfg["switch_configs"]:
        summary, pipe = run_switch_config(
            switch_cfg=switch_cfg,
            cfg=cfg,
            d1_val_df=d1_val_df,
            ctx_val_df=ctx_val_df,
            runs_dir=runs_dir,
            index_path=index_path,
            force=force,
        )
        summaries.append(summary)
        if pipe is not None:
            pipes_by_run[summary["run_id"]] = pipe

    best_summary = select_best_candidate(summaries, cfg["selection"])
    best_pipe = pipes_by_run.get(best_summary["run_id"])
    if best_pipe is None:
        best_pipe = joblib.load(ROOT / best_summary["run_dir"] / "model.joblib")

    save_best_classical_model(
        best_summary=best_summary,
        best_pipe=best_pipe,
        all_summaries=summaries,
        best_dir=best_dir,
    )
    return {
        "best_run_id": best_summary["run_id"],
        "best_model": best_summary["model_id"],
        "ctx_val_pr_auc": best_summary["ctx_val_pr_auc"],
        "d1_val_f1": best_summary["d1_val_f1"],
        "n_runs": len(summaries),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate Tier A classical DarkLens models.")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to train_classical.json config file.",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=DEFAULT_RUNS_DIR,
        help="Directory to write tierA_* run outputs.",
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        default=DEFAULT_INDEX_PATH,
        help="Path to results/INDEX.csv.",
    )
    parser.add_argument(
        "--best-dir",
        type=Path,
        default=DEFAULT_BEST_DIR,
        help="Directory to save models/classical/best/ artifacts.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Retrain even if a run's DONE marker already exists.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    result = train_and_evaluate_all(
        config_path=args.config,
        runs_dir=args.runs_dir,
        index_path=args.index_path,
        best_dir=args.best_dir,
        force=args.force,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    from darklens.classical import main as _pkg_main

    raise SystemExit(_pkg_main())
