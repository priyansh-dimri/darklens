"""Tier B PyTorch CPU CharCNN classifier for DarkLens."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import random
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from darklens.augment import augment_text
from darklens.data import build_training_table, load_contextdp_eval_lines
from darklens.metrics import (
    calibration_metrics,
    curve_metrics,
    line_metrics,
    pick_operating_points,
    threshold_sweep,
)
from darklens.plots import (
    plot_calibration_curve,
    plot_confusion_matrix,
    plot_learning_curves,
    plot_roc_pr_curves,
    plot_score_distribution,
    plot_threshold_sweep,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRAIN_CONFIG = ROOT / "config" / "train_charcnn.json"
DEFAULT_D1_SPLIT = ROOT / "data" / "splits" / "d1_split.csv"
DEFAULT_RUNS_DIR = ROOT / "results" / "runs"
DEFAULT_MODELS_DIR = ROOT / "models" / "charcnn"
DEFAULT_BEST_MODEL_DIR = DEFAULT_MODELS_DIR / "best"
DEFAULT_INDEX_PATH = ROOT / "results" / "INDEX.csv"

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


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_json(path: Path, data: Any) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    df.to_csv(tmp, index=False, encoding="utf-8")
    tmp.replace(path)


def _atomic_torch_save(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    tmp.replace(path)


def _append_index_row(row: dict[str, Any], index_path: Path = DEFAULT_INDEX_PATH) -> None:
    index_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = index_path.parent / ".index.lock"
    with lock_path.open("w", encoding="utf-8") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            if index_path.exists() and index_path.stat().st_size > 0:
                existing = pd.read_csv(index_path, encoding="utf-8")
                if "run_id" in existing.columns:
                    existing = existing[existing["run_id"].astype(str) != str(row["run_id"])]
                combined = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
            else:
                combined = pd.DataFrame([row])
            _atomic_write_csv(combined, index_path)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


def build_char_vocab(
    texts: Sequence[str],
    min_freq: int = 2,
    lowercase: bool = True,
    pad_token: str = "<pad>",
    unk_token: str = "<unk>",
) -> dict[str, int]:
    """Build character vocabulary from training texts (<pad>=0, <unk>=1)."""
    counts: Counter[str] = Counter()
    for text in texts:
        s = str(text)
        if lowercase:
            s = s.lower()
        counts.update(s)

    vocab: dict[str, int] = {pad_token: 0, unk_token: 1}
    sorted_chars = sorted(
        ((ch, cnt) for ch, cnt in counts.items() if cnt >= min_freq and ch not in vocab),
        key=lambda item: (-item[1], item[0]),
    )
    for ch, _ in sorted_chars:
        vocab[ch] = len(vocab)
    return vocab


def encode_text(
    text: str,
    vocab: Mapping[str, int],
    max_len: int = 96,
    lowercase: bool = True,
    pad_id: int = 0,
    unk_id: int = 1,
) -> list[int]:
    """Encode a single text string into fixed-length character IDs."""
    s = str(text)
    if lowercase:
        s = s.lower()
    ids = [vocab.get(ch, unk_id) for ch in s[:max_len]]
    if len(ids) < max_len:
        ids.extend([pad_id] * (max_len - len(ids)))
    return ids


def encode_texts(
    texts: Sequence[str],
    vocab: Mapping[str, int],
    max_len: int = 96,
    lowercase: bool = True,
    pad_id: int = 0,
    unk_id: int = 1,
) -> torch.Tensor:
    """Encode a sequence of texts into a (N, max_len) int64 tensor."""
    rows = [
        encode_text(t, vocab=vocab, max_len=max_len, lowercase=lowercase, pad_id=pad_id, unk_id=unk_id)
        for t in texts
    ]
    if not rows:
        return torch.empty((0, max_len), dtype=torch.long)
    return torch.tensor(rows, dtype=torch.long)


class CharCNN(nn.Module):
    """Parallel multi-kernel 1D CNN over character embeddings."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 32,
        kernel_sizes: Sequence[int] = (3, 4, 5),
        num_filters: int = 128,
        dropout: float = 0.3,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.convs = nn.ModuleList(
            [nn.Conv1d(embedding_dim, num_filters, kernel_size=int(k)) for k in kernel_sizes]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        emb = self.embedding(x).transpose(1, 2)
        pooled = [F.relu(conv(emb)).amax(dim=2) for conv in self.convs]
        feat = torch.cat(pooled, dim=1)
        return self.fc(self.dropout(feat)).squeeze(-1)


class CharCNNPredictor:
    """Inference wrapper for a trained CharCNN model."""

    def __init__(
        self,
        model: CharCNN,
        vocab: Mapping[str, int],
        config: Mapping[str, Any],
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.vocab = dict(vocab)
        self.config = dict(config)
        text_cfg = self.config.get("text", {})
        self.max_len = int(text_cfg.get("max_len", 96))
        self.lowercase = bool(text_cfg.get("lowercase", True))
        self.pad_id = int(text_cfg.get("pad_id", 0))
        self.unk_id = int(text_cfg.get("unk_id", 1))

    def predict_proba(self, texts: Sequence[str], batch_size: int = 256) -> np.ndarray:
        """Return predicted dark-pattern probabilities in [0, 1] for input texts."""
        if len(texts) == 0:
            return np.empty(0, dtype=float)
        encoded = encode_texts(
            texts,
            vocab=self.vocab,
            max_len=self.max_len,
            lowercase=self.lowercase,
            pad_id=self.pad_id,
            unk_id=self.unk_id,
        )
        probs: list[np.ndarray] = []
        self.model.eval()
        with torch.no_grad():
            for start in range(0, len(encoded), batch_size):
                batch = encoded[start : start + batch_size].to(self.device)
                logits = self.model(batch)
                p = torch.sigmoid(logits).cpu().numpy().astype(float)
                probs.append(np.atleast_1d(p))
        return np.concatenate(probs, axis=0)

    def predict(self, texts: Sequence[str], threshold: float = 0.5, batch_size: int = 256) -> np.ndarray:
        """Return binary predictions at the given threshold."""
        return (self.predict_proba(texts, batch_size=batch_size) >= threshold).astype(int)


def load_charcnn(model_dir: str | Path = DEFAULT_BEST_MODEL_DIR) -> CharCNNPredictor:
    """Load saved CharCNN weights, vocabulary, and config from disk."""
    mdir = Path(model_dir)
    config = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
    vocab = json.loads((mdir / "vocab.json").read_text(encoding="utf-8"))
    arch = config["architecture"]
    text_cfg = config["text"]
    model = CharCNN(
        vocab_size=len(vocab),
        embedding_dim=int(arch["embedding_dim"]),
        kernel_sizes=[int(k) for k in arch["kernel_sizes"]],
        num_filters=int(arch["num_filters"]),
        dropout=float(arch["dropout"]),
        pad_id=int(text_cfg.get("pad_id", 0)),
    )
    state = torch.load(mdir / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return CharCNNPredictor(model=model, vocab=vocab, config=config, device="cpu")


def predict_proba(
    texts: Sequence[str],
    model_or_dir: CharCNNPredictor | str | Path = DEFAULT_BEST_MODEL_DIR,
    batch_size: int = 256,
) -> np.ndarray:
    """Predict dark-pattern probabilities using a loaded CharCNNPredictor or model directory."""
    predictor = (
        model_or_dir
        if isinstance(model_or_dir, CharCNNPredictor)
        else load_charcnn(model_or_dir)
    )
    return predictor.predict_proba(texts, batch_size=batch_size)


def _load_val_datasets(
    d1_split_path: Path = DEFAULT_D1_SPLIT,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    d1_df = pd.read_csv(d1_split_path, encoding="utf-8")
    d1_val = d1_df[d1_df["split"] == "val"].copy().reset_index(drop=True)
    d1_val["text"] = d1_val["text"].astype(str).str.strip()
    ctx_val, _ = load_contextdp_eval_lines("val")
    ctx_val = ctx_val.copy().reset_index(drop=True)
    ctx_val["text"] = ctx_val["text"].astype(str)
    return d1_val, ctx_val


def _prepare_training_texts(
    sources: Sequence[str],
    ocr_noise: bool,
    seed: int,
    ocr_noise_p: float,
) -> tuple[list[str], np.ndarray, dict[str, int]]:
    df = build_training_table(
        {
            "include_d1": True,
            "include_contextdp": any(s != "d1" for s in sources),
            "sources": list(sources),
            "seed": 42,
        }
    )
    texts = df["text"].astype(str).tolist()
    labels = df["label"].to_numpy(dtype=np.int64)
    src_list = df["source"].astype(str).tolist()
    if ocr_noise:
        rng = random.Random(seed)
        texts = [
            augment_text(t, rng, p=ocr_noise_p) if s == "d1" else t
            for t, s in zip(texts, src_list)
        ]
    source_counts = {str(k): int(v) for k, v in df["source"].value_counts().to_dict().items()}
    return texts, labels, source_counts


def _evaluate_split(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    lm_05 = line_metrics(y_true, scores, threshold=0.5)
    cm = curve_metrics(y_true, scores)
    cal = calibration_metrics(y_true, scores, n_bins=10)
    ops = pick_operating_points(y_true, scores)
    sweep_df = threshold_sweep(y_true, scores)
    max_f1_op = ops["max_f1"] if isinstance(ops["max_f1"], dict) else {}
    return {
        "n_samples": int(len(y_true)),
        "n_pos": int(np.sum(y_true == 1)),
        "prevalence": float(cm["prevalence"]),
        "roc_auc": float(cm["roc_auc"]),
        "pr_auc": float(cm["pr_auc"]),
        "line_at_0_5": lm_05,
        "brier": float(cal["brier"]),
        "log_loss": float(cal["log_loss"]),
        "ece": float(cal["ece"]),
        "operating_points": ops,
        "max_f1": float(max_f1_op.get("f1", 0.0)),
        "max_f1_threshold": float(max_f1_op.get("threshold", 0.5)),
        "_cal_full": cal,
        "_curve_full": cm,
        "_sweep_df": sweep_df,
    }


def _eval_bce_loss(
    model: CharCNN,
    x_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    batch_size: int = 256,
) -> tuple[float, np.ndarray]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    total_loss = 0.0
    probs_all: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x_tensor), batch_size):
            xb = x_tensor[start : start + batch_size]
            yb = y_tensor[start : start + batch_size]
            logits = model(xb)
            total_loss += float(criterion(logits, yb).item())
            probs_all.append(np.atleast_1d(torch.sigmoid(logits).cpu().numpy().astype(float)))
    mean_loss = total_loss / max(len(x_tensor), 1)
    return float(mean_loss), np.concatenate(probs_all, axis=0)


def _build_predictions_df(
    d1_val: pd.DataFrame,
    d1_scores: np.ndarray,
    ctx_val: pd.DataFrame,
    ctx_scores: np.ndarray,
    run_id: str,
) -> pd.DataFrame:
    d1_rows = pd.DataFrame(
        {
            "unit_id": [f"d1_val_{rid}" for rid in d1_val["row_id"]],
            "dataset": "d1",
            "split": "val",
            "image_id": d1_val["page_id"].astype(str),
            "line_id": d1_val["row_id"].astype(int),
            "text": d1_val["text"].astype(str),
            "bbox_x": np.nan,
            "bbox_y": np.nan,
            "bbox_w": np.nan,
            "bbox_h": np.nan,
            "y_true": d1_val["label"].astype(int),
            "score": d1_scores.astype(float),
            "model": "CharCNN",
            "run_id": run_id,
        }
    )
    ctx_rows = pd.DataFrame(
        {
            "unit_id": [
                f"contextdp_val_{img}_{lid}"
                for img, lid in zip(ctx_val["image_id"], ctx_val["line_id"])
            ],
            "dataset": "contextdp",
            "split": "val",
            "image_id": ctx_val["image_id"].astype(str),
            "line_id": ctx_val["line_id"].astype(int),
            "text": ctx_val["text"].astype(str),
            "bbox_x": ctx_val["bbox_x"].astype(int),
            "bbox_y": ctx_val["bbox_y"].astype(int),
            "bbox_w": ctx_val["bbox_w"].astype(int),
            "bbox_h": ctx_val["bbox_h"].astype(int),
            "y_true": ctx_val["y_true"].astype(int),
            "score": ctx_scores.astype(float),
            "model": "CharCNN",
            "run_id": run_id,
        }
    )
    return pd.concat([d1_rows, ctx_rows], ignore_index=True)[PREDICTION_COLUMNS]


def _save_run_figures(
    run_dir: Path,
    run_id: str,
    history_df: pd.DataFrame,
    y_d1: np.ndarray,
    s_d1: np.ndarray,
    d1_eval: dict[str, Any],
    y_ctx: np.ndarray,
    s_ctx: np.ndarray,
    ctx_eval: dict[str, Any],
) -> None:
    fig_dir = run_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_learning_curves(
        history_df,
        fig_dir / "learning_curve",
        epoch_col="epoch",
        train_col="train_loss",
        val_col="val_loss",
        title=f"{run_id}: Learning Curve",
    )
    plot_confusion_matrix(
        y_d1,
        s_d1,
        fig_dir / "d1_val_confusion_matrix",
        threshold=0.5,
        title=f"{run_id}: D1-val Confusion Matrix (@0.5)",
    )
    plot_confusion_matrix(
        y_ctx,
        s_ctx,
        fig_dir / "contextdp_val_confusion_matrix",
        threshold=0.5,
        title=f"{run_id}: ContextDP-val Confusion Matrix (@0.5)",
    )
    plot_roc_pr_curves(
        {
            "D1-val": d1_eval["_curve_full"],
            "ContextDP-val": ctx_eval["_curve_full"],
        },
        fig_dir / "roc_pr_curves",
        title=f"{run_id}: ROC and PR Curves",
    )
    plot_threshold_sweep(
        d1_eval["_sweep_df"],
        fig_dir / "d1_val_threshold_sweep",
        operating_points=d1_eval["operating_points"],
        title=f"{run_id}: D1-val Threshold Sweep",
    )
    plot_threshold_sweep(
        ctx_eval["_sweep_df"],
        fig_dir / "contextdp_val_threshold_sweep",
        operating_points=ctx_eval["operating_points"],
        title=f"{run_id}: ContextDP-val Threshold Sweep",
    )
    plot_calibration_curve(
        {"D1-val": d1_eval["_cal_full"], "ContextDP-val": ctx_eval["_cal_full"]},
        fig_dir / "calibration_curve",
        title=f"{run_id}: Calibration Curves",
    )
    plot_score_distribution(
        y_d1,
        s_d1,
        fig_dir / "d1_val_score_dist",
        threshold=0.5,
        title=f"{run_id}: D1-val Score Distribution",
    )
    plot_score_distribution(
        y_ctx,
        s_ctx,
        fig_dir / "contextdp_val_score_dist",
        threshold=0.5,
        title=f"{run_id}: ContextDP-val Score Distribution",
    )


def train_single_run(
    cfg_entry: Mapping[str, Any],
    seed: int,
    train_cfg: Mapping[str, Any],
    d1_val: pd.DataFrame,
    ctx_val: pd.DataFrame,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    models_dir: Path = DEFAULT_MODELS_DIR,
    index_path: Path = DEFAULT_INDEX_PATH,
    force: bool = False,
) -> dict[str, Any]:
    """Train or resume one (config, seed) CharCNN run and persist all artifacts."""
    cfg_name = str(cfg_entry["name"])
    sources = list(cfg_entry["sources"])
    ocr_noise = bool(cfg_entry["ocr_noise"])
    run_id = f"tierB_{cfg_name}_s{seed}"

    run_dir = runs_dir / run_id
    model_run_dir = models_dir / run_id
    ckpt_dir = models_dir / "checkpoints" / run_id
    done_marker = run_dir / "DONE"

    if (
        not force
        and done_marker.exists()
        and (run_dir / "metrics.json").exists()
        and (model_run_dir / "weights.pt").exists()
    ):
        return json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    model_run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    _set_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    text_cfg = train_cfg["text"]
    arch_cfg = train_cfg["architecture"]
    tr_cfg = train_cfg["training"]

    max_len = int(text_cfg["max_len"])
    lowercase = bool(text_cfg["lowercase"])
    min_freq = int(text_cfg["min_freq"])
    pad_id = int(text_cfg["pad_id"])
    unk_id = int(text_cfg["unk_id"])
    batch_size = int(tr_cfg["batch_size"])
    max_epochs = int(tr_cfg["max_epochs"])
    patience = int(tr_cfg["early_stopping_patience"])
    lr = float(tr_cfg["lr"])
    weight_decay = float(tr_cfg["weight_decay"])
    ocr_noise_p = float(tr_cfg.get("ocr_noise_p", 0.3))

    train_texts, train_labels, source_counts = _prepare_training_texts(
        sources=sources,
        ocr_noise=ocr_noise,
        seed=seed,
        ocr_noise_p=ocr_noise_p,
    )
    vocab = build_char_vocab(
        train_texts,
        min_freq=min_freq,
        lowercase=lowercase,
        pad_token=str(text_cfg["pad_token"]),
        unk_token=str(text_cfg["unk_token"]),
    )

    x_train = encode_texts(train_texts, vocab, max_len=max_len, lowercase=lowercase, pad_id=pad_id, unk_id=unk_id)
    y_train = torch.tensor(train_labels, dtype=torch.float32)

    x_d1_val = encode_texts(
        d1_val["text"].tolist(), vocab, max_len=max_len, lowercase=lowercase, pad_id=pad_id, unk_id=unk_id
    )
    y_d1_val_np = d1_val["label"].to_numpy(dtype=int)
    y_d1_val = torch.tensor(y_d1_val_np, dtype=torch.float32)

    x_ctx_val = encode_texts(
        ctx_val["text"].tolist(), vocab, max_len=max_len, lowercase=lowercase, pad_id=pad_id, unk_id=unk_id
    )
    y_ctx_val_np = ctx_val["y_true"].to_numpy(dtype=int)
    y_ctx_val = torch.tensor(y_ctx_val_np, dtype=torch.float32)

    n_pos = int(np.sum(train_labels == 1))
    n_neg = int(np.sum(train_labels == 0))
    pos_weight_val = float(n_neg / max(n_pos, 1)) if tr_cfg.get("use_pos_weight", True) else 1.0

    model = CharCNN(
        vocab_size=len(vocab),
        embedding_dim=int(arch_cfg["embedding_dim"]),
        kernel_sizes=[int(k) for k in arch_cfg["kernel_sizes"]],
        num_filters=int(arch_cfg["num_filters"]),
        dropout=float(arch_cfg["dropout"]),
        pad_id=pad_id,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))

    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
    best_ckpt_path = ckpt_dir / "best_checkpoint.pt"

    start_epoch = 1
    best_val_loss = float("inf")
    best_epoch = 0
    wait = 0
    history: list[dict[str, Any]] = []
    elapsed_prior = 0.0
    log_lines: list[str] = []

    if not force and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location="cpu", weights_only=False)
        if ckpt.get("vocab_size") == len(vocab):
            model.load_state_dict(ckpt["model_state_dict"])
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            start_epoch = int(ckpt["epoch"]) + 1
            best_val_loss = float(ckpt["best_val_loss"])
            best_epoch = int(ckpt["best_epoch"])
            wait = int(ckpt["wait"])
            history = list(ckpt["history"])
            elapsed_prior = float(ckpt["elapsed_sec"])
            log_lines = list(ckpt.get("log_lines", []))
            log_lines.append(f"Resumed {run_id} from epoch {start_epoch - 1}")

    dl_gen = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        TensorDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        generator=dl_gen,
    )

    if not log_lines:
        log_lines.append(
            f"Run {run_id}: n_train={len(train_labels)} (pos={n_pos}, neg={n_neg}), "
            f"pos_weight={pos_weight_val:.4f}, vocab_size={len(vocab)}, sources={source_counts}"
        )

    t0 = time.perf_counter()
    stopped_early = wait >= patience

    for epoch in range(start_epoch, max_epochs + 1):
        if stopped_early:
            break
        model.train()
        total_tr_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_tr_loss += float(loss.item()) * len(xb)
        train_loss = total_tr_loss / max(len(train_labels), 1)

        val_loss, d1_probs = _eval_bce_loss(model, x_d1_val, y_d1_val)
        d1_ep_cm = curve_metrics(y_d1_val_np, d1_probs)
        d1_ep_lm = line_metrics(y_d1_val_np, d1_probs, threshold=0.5)

        _, ctx_probs = _eval_bce_loss(model, x_ctx_val, y_ctx_val)
        ctx_ep_cm = curve_metrics(y_ctx_val_np, ctx_probs)

        improved = val_loss < (best_val_loss - 1e-6)
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            wait = 0
            _atomic_torch_save({"epoch": epoch, "val_loss": val_loss, "model_state_dict": model.state_dict()}, best_ckpt_path)
        else:
            wait += 1

        history.append(
            {
                "epoch": epoch,
                "train_loss": float(train_loss),
                "val_loss": float(val_loss),
                "d1_val_pr_auc": float(d1_ep_cm["pr_auc"]),
                "d1_val_f1": float(d1_ep_lm["f1"]),
                "contextdp_val_pr_auc": float(ctx_ep_cm["pr_auc"]),
                "improved": bool(improved),
            }
        )
        msg = (
            f"Epoch {epoch:02d}/{max_epochs:02d} | train_loss={train_loss:.4f} | "
            f"d1_val_loss={val_loss:.4f} | d1_f1={d1_ep_lm['f1']:.4f} | "
            f"ctx_pr_auc={ctx_ep_cm['pr_auc']:.4f} | wait={wait}/{patience}"
        )
        log_lines.append(msg)

        elapsed_total = elapsed_prior + (time.perf_counter() - t0)
        _atomic_torch_save(
            {
                "epoch": epoch,
                "vocab_size": len(vocab),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "best_epoch": best_epoch,
                "wait": wait,
                "history": history,
                "elapsed_sec": elapsed_total,
                "log_lines": log_lines,
            },
            last_ckpt_path,
        )

        if wait >= patience:
            log_lines.append(f"Early stopping at epoch {epoch} (best_epoch={best_epoch}, best_val_loss={best_val_loss:.4f})")
            break

    train_time_sec = elapsed_prior + (time.perf_counter() - t0)

    best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    model.eval()

    run_config = {
        "run_id": run_id,
        "tier": "B",
        "model_name": "CharCNN",
        "config_name": cfg_name,
        "seed": seed,
        "sources": sources,
        "ocr_noise": ocr_noise,
        "ocr_noise_p": ocr_noise_p if ocr_noise else 0.0,
        "vocab_size": len(vocab),
        "n_train": int(len(train_labels)),
        "n_train_pos": n_pos,
        "n_train_neg": n_neg,
        "pos_weight": pos_weight_val,
        "source_counts": source_counts,
        "text": dict(text_cfg),
        "architecture": dict(arch_cfg),
        "training": dict(tr_cfg),
    }

    _atomic_torch_save(model.state_dict(), model_run_dir / "weights.pt")
    _atomic_write_json(model_run_dir / "vocab.json", vocab)
    _atomic_write_json(model_run_dir / "config.json", run_config)

    predictor = CharCNNPredictor(model=model, vocab=vocab, config=run_config, device="cpu")
    s_d1 = predictor.predict_proba(d1_val["text"].tolist())
    s_ctx = predictor.predict_proba(ctx_val["text"].tolist())

    d1_eval = _evaluate_split(y_d1_val_np, s_d1)
    ctx_eval = _evaluate_split(y_ctx_val_np, s_ctx)

    history_df = pd.DataFrame(history)
    _save_run_figures(
        run_dir=run_dir,
        run_id=run_id,
        history_df=history_df,
        y_d1=y_d1_val_np,
        s_d1=s_d1,
        d1_eval=d1_eval,
        y_ctx=y_ctx_val_np,
        s_ctx=s_ctx,
        ctx_eval=ctx_eval,
    )

    preds_df = _build_predictions_df(d1_val=d1_val, d1_scores=s_d1, ctx_val=ctx_val, ctx_scores=s_ctx, run_id=run_id)
    _atomic_write_csv(preds_df, run_dir / "predictions.csv")

    d1_summary = {k: v for k, v in d1_eval.items() if not k.startswith("_")}
    ctx_summary = {k: v for k, v in ctx_eval.items() if not k.startswith("_")}

    metrics_payload = {
        "run_id": run_id,
        "tier": "B",
        "model": "CharCNN",
        "config_name": cfg_name,
        "seed": seed,
        "ocr_noise": ocr_noise,
        "ctx_neg": "ctx_neg" in sources,
        "ctx_pos": "ctx_pos" in sources,
        "best_epoch": int(best_epoch),
        "best_d1_val_loss": float(best_val_loss),
        "epochs_trained": int(len(history)),
        "train_time_sec": float(train_time_sec),
        "d1_val": d1_summary,
        "contextdp_val": ctx_summary,
        "history": history,
    }

    log_lines.append(
        f"Final (best_epoch={best_epoch}) | D1-val PR-AUC={d1_summary['pr_auc']:.4f}, "
        f"F1@0.5={d1_summary['line_at_0_5']['f1']:.4f} | "
        f"ContextDP-val PR-AUC={ctx_summary['pr_auc']:.4f}, ROC-AUC={ctx_summary['roc_auc']:.4f}, "
        f"F1@0.5={ctx_summary['line_at_0_5']['f1']:.4f}, max-F1={ctx_summary['max_f1']:.4f} | "
        f"time={train_time_sec:.2f}s"
    )

    _atomic_write_json(run_dir / "config.json", run_config)
    _atomic_write_json(run_dir / "metrics.json", metrics_payload)
    _atomic_write_text(run_dir / "log.txt", "\n".join(log_lines) + "\n")

    index_row = {
        "run_id": run_id,
        "tier": "B",
        "model": "CharCNN",
        "config_id": cfg_name,
        "seed": seed,
        "ocr_noise": ocr_noise,
        "ctx_neg": "ctx_neg" in sources,
        "ctx_pos": "ctx_pos" in sources,
        "d1_val_pr_auc": float(d1_summary["pr_auc"]),
        "d1_val_roc_auc": float(d1_summary["roc_auc"]),
        "d1_val_f1": float(d1_summary["line_at_0_5"]["f1"]),
        "contextdp_val_pr_auc": float(ctx_summary["pr_auc"]),
        "contextdp_val_roc_auc": float(ctx_summary["roc_auc"]),
        "contextdp_val_f1": float(ctx_summary["line_at_0_5"]["f1"]),
        "contextdp_val_max_f1": float(ctx_summary["max_f1"]),
        "contextdp_val_precision": float(ctx_summary["line_at_0_5"]["precision"]),
        "contextdp_val_recall": float(ctx_summary["line_at_0_5"]["recall"]),
        "train_time_sec": float(train_time_sec),
        "run_dir": str(run_dir.relative_to(ROOT)),
    }
    _append_index_row(index_row, index_path=index_path)
    _atomic_write_text(done_marker, "done\n")
    return metrics_payload


def select_best_run(
    run_metrics: Sequence[Mapping[str, Any]],
    configs_order: Sequence[str],
    tie_break_tol: float = 0.01,
) -> Mapping[str, Any]:
    """Select best run by ContextDP-val PR-AUC, tie-break <0.01 on D1-val F1, then simpler config."""
    if not run_metrics:
        raise ValueError("No runs available for selection.")
    complexity_rank = {name: i for i, name in enumerate(configs_order)}
    best_pr_auc = max(float(m["contextdp_val"]["pr_auc"]) for m in run_metrics)
    near_best = [
        m
        for m in run_metrics
        if (best_pr_auc - float(m["contextdp_val"]["pr_auc"])) < tie_break_tol
    ]
    return max(
        near_best,
        key=lambda m: (
            round(float(m["d1_val"]["line_at_0_5"]["f1"]), 12),
            -complexity_rank.get(str(m["config_name"]), 999),
            float(m["contextdp_val"]["pr_auc"]),
        ),
    )


def export_best_model(
    best_metrics: Mapping[str, Any],
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> Path:
    """Copy best run artifacts to models/charcnn/best/ and write model_card.md."""
    run_id = str(best_metrics["run_id"])
    src_dir = models_dir / run_id
    best_dir = models_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)

    for fname in ("weights.pt", "vocab.json", "config.json"):
        tmp = best_dir / f".{fname}.tmp"
        shutil.copy2(src_dir / fname, tmp)
        tmp.replace(best_dir / fname)

    d1 = best_metrics["d1_val"]
    ctx = best_metrics["contextdp_val"]
    card = "\n".join(
        [
            "# CharCNN Best Model Card (Tier B)",
            "",
            f"- **Selected Run ID**: `{run_id}`",
            f"- **Config**: `{best_metrics['config_name']}` (seed={best_metrics['seed']})",
            f"- **Switches**: `ocr_noise={best_metrics['ocr_noise']}`, `ctx_neg={best_metrics['ctx_neg']}`, `ctx_pos={best_metrics['ctx_pos']}`",
            f"- **Best Epoch**: {best_metrics['best_epoch']} / {best_metrics['epochs_trained']}",
            f"- **Selection Rule**: ContextDP-val PR-AUC (tie-break <0.01 on D1-val F1)",
            "",
            "## Validation Metrics",
            f"- **ContextDP-val PR-AUC**: {ctx['pr_auc']:.4f} (prevalence {ctx['prevalence']:.4f})",
            f"- **ContextDP-val ROC-AUC**: {ctx['roc_auc']:.4f}",
            f"- **ContextDP-val F1 (@0.5)**: {ctx['line_at_0_5']['f1']:.4f} (P={ctx['line_at_0_5']['precision']:.4f}, R={ctx['line_at_0_5']['recall']:.4f})",
            f"- **ContextDP-val max-F1**: {ctx['max_f1']:.4f} (@ threshold {ctx['max_f1_threshold']:.4f})",
            f"- **ContextDP-val Brier / ECE**: {ctx['brier']:.4f} / {ctx['ece']:.4f}",
            f"- **D1-val PR-AUC**: {d1['pr_auc']:.4f}",
            f"- **D1-val F1 (@0.5)**: {d1['line_at_0_5']['f1']:.4f}",
            "",
        ]
    )
    _atomic_write_text(best_dir / "model_card.md", card)
    return best_dir


def summarize_by_config(run_metrics: Sequence[Mapping[str, Any]], configs_order: Sequence[str]) -> pd.DataFrame:
    """Compute mean and std across seeds for each CharCNN configuration."""
    rows: list[dict[str, Any]] = []
    for cfg_name in configs_order:
        subset = [m for m in run_metrics if m["config_name"] == cfg_name]
        if not subset:
            continue
        d1_pr = [float(m["d1_val"]["pr_auc"]) for m in subset]
        d1_f1 = [float(m["d1_val"]["line_at_0_5"]["f1"]) for m in subset]
        ctx_pr = [float(m["contextdp_val"]["pr_auc"]) for m in subset]
        ctx_roc = [float(m["contextdp_val"]["roc_auc"]) for m in subset]
        ctx_f1 = [float(m["contextdp_val"]["line_at_0_5"]["f1"]) for m in subset]
        ctx_max_f1 = [float(m["contextdp_val"]["max_f1"]) for m in subset]
        times = [float(m["train_time_sec"]) for m in subset]
        rows.append(
            {
                "config": cfg_name,
                "n_seeds": len(subset),
                "d1_pr_auc_mean": float(np.mean(d1_pr)),
                "d1_pr_auc_std": float(np.std(d1_pr, ddof=0)),
                "d1_f1_mean": float(np.mean(d1_f1)),
                "d1_f1_std": float(np.std(d1_f1, ddof=0)),
                "ctx_pr_auc_mean": float(np.mean(ctx_pr)),
                "ctx_pr_auc_std": float(np.std(ctx_pr, ddof=0)),
                "ctx_roc_auc_mean": float(np.mean(ctx_roc)),
                "ctx_roc_auc_std": float(np.std(ctx_roc, ddof=0)),
                "ctx_f1_mean": float(np.mean(ctx_f1)),
                "ctx_f1_std": float(np.std(ctx_f1, ddof=0)),
                "ctx_max_f1_mean": float(np.mean(ctx_max_f1)),
                "ctx_max_f1_std": float(np.std(ctx_max_f1, ddof=0)),
                "time_sec_mean": float(np.mean(times)),
            }
        )
    return pd.DataFrame(rows)


def train_all(
    config_path: str | Path = DEFAULT_TRAIN_CONFIG,
    force: bool = False,
) -> tuple[list[dict[str, Any]], Mapping[str, Any], pd.DataFrame]:
    """Run all 4 CharCNN configs x 3 seeds, select best model, and export to models/charcnn/best/."""
    train_cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    seeds = [int(s) for s in train_cfg["seeds"]]
    configs = list(train_cfg["configs"])
    configs_order = [str(c["name"]) for c in configs]
    tie_tol = float(train_cfg.get("selection", {}).get("tie_break_tol", 0.01))

    d1_val, ctx_val = _load_val_datasets()
    all_metrics: list[dict[str, Any]] = []
    for cfg_entry in configs:
        for seed in seeds:
            m = train_single_run(
                cfg_entry=cfg_entry,
                seed=seed,
                train_cfg=train_cfg,
                d1_val=d1_val,
                ctx_val=ctx_val,
                force=force,
            )
            all_metrics.append(m)
            print(
                f"[{m['run_id']}] ctx_pr_auc={m['contextdp_val']['pr_auc']:.4f} "
                f"ctx_f1={m['contextdp_val']['line_at_0_5']['f1']:.4f} "
                f"d1_f1={m['d1_val']['line_at_0_5']['f1']:.4f} "
                f"({m['train_time_sec']:.1f}s)",
                flush=True,
            )

    best_metrics = select_best_run(all_metrics, configs_order=configs_order, tie_break_tol=tie_tol)
    export_best_model(best_metrics)
    summary_df = summarize_by_config(all_metrics, configs_order=configs_order)
    return all_metrics, best_metrics, summary_df


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate Tier B CharCNN models for DarkLens.")
    parser.add_argument("--config", type=Path, default=DEFAULT_TRAIN_CONFIG, help="Path to train_charcnn.json")
    parser.add_argument("--force", action="store_true", help="Re-train even if DONE marker exists")
    args = parser.parse_args()

    _, best_metrics, summary_df = train_all(config_path=args.config, force=args.force)
    print("\n=== CharCNN Summary (mean +/- std across 3 seeds) ===")
    print(summary_df.to_string(index=False))
    print(
        f"\nBest run: {best_metrics['run_id']} "
        f"(ContextDP-val PR-AUC={best_metrics['contextdp_val']['pr_auc']:.4f}, "
        f"D1-val F1={best_metrics['d1_val']['line_at_0_5']['f1']:.4f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
