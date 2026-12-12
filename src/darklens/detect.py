"""End-to-end DarkLens CLI for detecting dark patterns in UI screenshots."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Sequence

import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from darklens.ocr import ocr_image

try:
    from darklens.counting import merge_flagged_lines
except ImportError:
    merge_flagged_lines = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OCR_CONFIG = ROOT / "config" / "ocr_frozen.json"
DEFAULT_FALLBACK_OCR_CONFIG = ROOT / "config" / "ocr_rules.json"
DEFAULT_FROZEN_PIPELINE = ROOT / "config" / "frozen_pipeline.json"
DEFAULT_MODELS_DIR = ROOT / "models"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
FALLBACK_MODEL_ORDER = ("transformer", "classical", "charcnn")
FALLBACK_THRESHOLDS: dict[str, tuple[float, float]] = {
    "classical": (0.999, 1.0),
    "charcnn": (0.95, 1.0),
    "transformer": (0.985, 1.0),
}

_TIER_ALIASES = {
    "classical": "classical",
    "a": "classical",
    "tiera": "classical",
    "tier_a": "classical",
    "tier-a": "classical",
    "complementnb": "classical",
    "charcnn": "charcnn",
    "b": "charcnn",
    "tierb": "charcnn",
    "tier_b": "charcnn",
    "tier-b": "charcnn",
    "transformer": "transformer",
    "c": "transformer",
    "tierc": "transformer",
    "tier_c": "transformer",
    "tier-c": "transformer",
    "distilbert": "transformer",
}


def _normalize_tier_name(raw: Any) -> str | None:
    if raw is None:
        return None
    key = str(raw).strip().lower()
    if key in _TIER_ALIASES:
        return _TIER_ALIASES[key]
    for prefix, canonical in (
        ("complementnb", "classical"),
        ("logistic", "classical"),
        ("linearsvc", "classical"),
        ("charcnn", "charcnn"),
        ("distilbert", "transformer"),
    ):
        if key.startswith(prefix):
            return canonical
    return None


def _model_exists(tier: str, models_dir: Path) -> bool:
    if tier == "classical":
        return (models_dir / "classical" / "best" / "model.joblib").exists()
    if tier == "charcnn":
        return (models_dir / "charcnn" / "best" / "weights.pt").exists()
    if tier == "transformer":
        return (models_dir / "transformer" / "best" / "config.json").exists()
    return False


def _extract_t_g(mapping: Any) -> tuple[float | None, float | None]:
    if not isinstance(mapping, dict):
        return None, None
    t_val: float | None = None
    g_val: float | None = None
    for tk in ("t", "threshold", "best_t"):
        if mapping.get(tk) is not None:
            t_val = float(mapping[tk])
            break
    for gk in ("g", "gap", "best_g"):
        if mapping.get(gk) is not None:
            g_val = float(mapping[gk])
            break
    return t_val, g_val


def _lookup_tier_block(container: Any, tier: str) -> dict[str, Any] | None:
    if not isinstance(container, dict):
        return None
    for key, val in container.items():
        if _normalize_tier_name(key) == tier and isinstance(val, dict):
            return val
    return None


def resolve_pipeline_settings(
    requested_model: str = "best",
    frozen_path: Path = DEFAULT_FROZEN_PIPELINE,
    models_dir: Path = DEFAULT_MODELS_DIR,
    override_t: float | None = None,
    override_g: float | None = None,
) -> tuple[str, float, float]:
    """Resolve active model tier and (t, g) counting thresholds."""
    frozen_cfg: dict[str, Any] = {}
    if frozen_path.exists():
        frozen_cfg = json.loads(frozen_path.read_text(encoding="utf-8"))

    headline_tier: str | None = None
    for key in ("headline_tier", "best_tier", "tier", "model", "best_model"):
        cand = _normalize_tier_name(frozen_cfg.get(key))
        if cand is not None:
            headline_tier = cand
            break
    if headline_tier is None and isinstance(frozen_cfg.get("headline"), dict):
        for key in ("tier", "model", "name"):
            cand = _normalize_tier_name(frozen_cfg["headline"].get(key))
            if cand is not None:
                headline_tier = cand
                break

    if requested_model == "best":
        tier: str | None = headline_tier if (headline_tier and _model_exists(headline_tier, models_dir)) else None
        if tier is None:
            for candidate in FALLBACK_MODEL_ORDER:
                if _model_exists(candidate, models_dir):
                    tier = candidate
                    break
        if tier is None:
            raise FileNotFoundError(f"No trained best model found under {models_dir}")
    else:
        tier = _normalize_tier_name(requested_model)
        if tier is None:
            raise ValueError(f"Unsupported --model value: {requested_model!r}")
        if not _model_exists(tier, models_dir):
            raise FileNotFoundError(f"Model artifacts for '{tier}' not found under {models_dir / tier / 'best'}")

    t_val: float | None = None
    g_val: float | None = None

    for section_key in ("tiers", "per_tier", "pipelines", "models"):
        block = _lookup_tier_block(frozen_cfg.get(section_key), tier)
        if block is not None:
            bt, bg = _extract_t_g(block)
            if t_val is None:
                t_val = bt
            if g_val is None:
                g_val = bg
            if isinstance(block.get("counting"), dict):
                ct, cg = _extract_t_g(block["counting"])
                if t_val is None:
                    t_val = ct
                if g_val is None:
                    g_val = cg

    if headline_tier is None or tier == headline_tier:
        for block in (frozen_cfg.get("headline"), frozen_cfg.get("counting"), frozen_cfg):
            bt, bg = _extract_t_g(block)
            if t_val is None:
                t_val = bt
            if g_val is None:
                g_val = bg

    default_t, default_g = FALLBACK_THRESHOLDS[tier]
    resolved_t = float(override_t) if override_t is not None else float(t_val if t_val is not None else default_t)
    resolved_g = float(override_g) if override_g is not None else float(g_val if g_val is not None else default_g)
    return tier, resolved_t, resolved_g


def load_detector_model(
    tier: str,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> tuple[str, Callable[[Sequence[str]], np.ndarray]]:
    """Load one trained DarkLens tier model once on CPU and return (model_id, predict_proba_fn)."""
    best_dir = models_dir / tier / "best"
    if tier == "classical":
        import darklens.classical  # noqa: F401  # Needed for unpickling DigitMasker

        pipe = joblib.load(best_dir / "model.joblib")
        cfg_path = best_dir / "config.json"
        model_id = "classical"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            model_id = str(cfg.get("model", "classical"))

        def _predict_classical(texts: Sequence[str]) -> np.ndarray:
            if len(texts) == 0:
                return np.empty(0, dtype=float)
            probs = pipe.predict_proba(list(texts))[:, 1]
            return np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)

        return model_id, _predict_classical

    if tier == "charcnn":
        from darklens.charcnn import load_charcnn

        predictor = load_charcnn(best_dir)
        cfg_path = best_dir / "config.json"
        model_id = "CharCNN"
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            model_id = str(cfg.get("run_id") or cfg.get("model_name") or "CharCNN")

        def _predict_charcnn(texts: Sequence[str]) -> np.ndarray:
            if len(texts) == 0:
                return np.empty(0, dtype=float)
            return np.clip(np.asarray(predictor.predict_proba(list(texts)), dtype=float), 0.0, 1.0)

        return model_id, _predict_charcnn

    if tier == "transformer":
        from darklens.transformer import load_transformer

        predictor = load_transformer(best_dir, device="cpu")
        tr_cfg_path = best_dir / "training_config.json"
        model_id = "DistilBERT"
        if tr_cfg_path.exists():
            cfg = json.loads(tr_cfg_path.read_text(encoding="utf-8"))
            model_id = str(cfg.get("run_id") or cfg.get("model_name") or "DistilBERT")

        def _predict_transformer(texts: Sequence[str]) -> np.ndarray:
            if len(texts) == 0:
                return np.empty(0, dtype=float)
            return np.clip(np.asarray(predictor.predict_proba(list(texts)), dtype=float), 0.0, 1.0)

        return model_id, _predict_transformer

    raise ValueError(f"Unsupported tier: {tier!r}")


def collect_images(input_path: Path) -> list[Path]:
    """Collect one image file or all image files inside a folder."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {input_path.suffix}")
        return [input_path]
    if input_path.is_dir():
        top_level = sorted(
            p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if top_level:
            return top_level
        recursive = sorted(
            p for p in input_path.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not recursive:
            raise FileNotFoundError(f"No image files found in directory: {input_path}")
        return recursive
    raise ValueError(f"Input path is neither a file nor a directory: {input_path}")


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: Any) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def render_annotated_image(
    image_path: Path,
    flagged_lines: list[dict[str, Any]],
    instances: list[dict[str, Any]],
    model_id: str,
    t: float,
    g: float,
    out_path: Path,
) -> None:
    """Render annotated PNG with top summary banner, red flagged line boxes, and numbered instances."""
    with Image.open(image_path) as src:
        base = src.convert("RGB")

    w, h = base.size
    banner_h = 46
    canvas = Image.new("RGB", (w, h + banner_h), color=(24, 24, 27))
    canvas.paste(base, (0, banner_h))

    draw = ImageDraw.Draw(canvas)
    banner_font = _load_font(16)
    label_font = _load_font(13)

    count = len(instances)
    banner_bg = (127, 29, 29) if count > 0 else (20, 83, 45)
    draw.rectangle([0, 0, w, banner_h], fill=banner_bg)
    banner_text = (
        f"DarkLens | {image_path.name} | {model_id} | "
        f"Detected: {count} dark pattern{'s' if count != 1 else ''} (t={t:g}, g={g:g})"
    )
    draw.text((12, 13), banner_text, fill=(255, 255, 255), font=banner_font)

    # Draw individual flagged lines in red with score pill
    for line in flagged_lines:
        lx, ly, lw, lh = [int(v) for v in line["bbox"]]
        y0 = ly + banner_h
        x1 = lx + max(1, lw)
        y1 = y0 + max(1, lh)
        draw.rectangle([lx, y0, x1, y1], outline=(220, 38, 38), width=2)

        score_label = f"{float(line['score']):.2f}"
        tw, th = _text_size(draw, score_label, label_font)
        pill_x0 = max(0, min(w - tw - 8, lx))
        pill_y0 = max(banner_h, y0 - th - 6)
        draw.rectangle([pill_x0, pill_y0, pill_x0 + tw + 6, pill_y0 + th + 4], fill=(220, 38, 38))
        draw.text((pill_x0 + 3, pill_y0 + 2), score_label, fill=(255, 255, 255), font=label_font)

    # Draw merged instances with outer box and numbered instance badge
    for inst in instances:
        ix, iy, iw, ih = [int(v) for v in inst["bbox"]]
        y0 = iy + banner_h
        x1 = ix + max(1, iw)
        y1 = y0 + max(1, ih)
        pad = 3
        draw.rectangle(
            [max(0, ix - pad), max(banner_h, y0 - pad), min(w - 1, x1 + pad), min(h + banner_h - 1, y1 + pad)],
            outline=(249, 115, 22),
            width=3,
        )
        badge = f"#{int(inst['instance_id'])}"
        bw, bh = _text_size(draw, badge, label_font)
        bx0 = max(0, min(w - bw - 10, x1 - bw - 8))
        by0 = max(banner_h, y0 - bh - 6)
        draw.rectangle([bx0, by0, bx0 + bw + 8, by0 + bh + 4], fill=(194, 65, 12))
        draw.text((bx0 + 4, by0 + 2), badge, fill=(255, 255, 255), font=label_font)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.png")
    canvas.save(tmp_path, format="PNG")
    os.replace(tmp_path, out_path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def _atomic_write_summary_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    fieldnames = ["image", "count", "flagged_texts_joined"]
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})
    os.replace(tmp_path, path)


def _get_merge_fn():
    if merge_flagged_lines is not None:
        return merge_flagged_lines
    from darklens.counting import merge_flagged_lines as _merge_fn

    return _merge_fn


def detect_image(
    image_path: Path,
    out_dir: Path,
    tier: str,
    model_id: str,
    predict_fn: Callable[[Sequence[str]], np.ndarray],
    ocr_config_path: Path,
    t: float,
    g: float,
) -> dict[str, Any]:
    """Run OCR, scoring, line merging, JSON serialization, and image annotation for one screenshot."""
    merge_fn = _get_merge_fn()
    ocr_res = ocr_image(image_path, config=ocr_config_path, image_label=image_path.name)
    raw_lines = ocr_res.get("lines", [])

    texts = [str(line["text"]) for line in raw_lines]
    scores = predict_fn(texts) if texts else np.empty(0, dtype=float)

    scored_lines: list[dict[str, Any]] = []
    for line, score in zip(raw_lines, scores):
        scored_lines.append(
            {
                "line_id": int(line["line_id"]),
                "text": str(line["text"]),
                "conf": float(line.get("conf", 0.0)),
                "bbox": [int(v) for v in line["bbox"]],
                "score": float(score),
            }
        )

    instances_raw = merge_fn(scored_lines, t, g)
    instances: list[dict[str, Any]] = []
    line_to_instance: dict[int, int] = {}
    for inst in instances_raw:
        inst_id = int(inst["instance_id"])
        line_ids = [int(lid) for lid in inst["line_ids"]]
        for lid in line_ids:
            line_to_instance[lid] = inst_id
        instances.append(
            {
                "instance_id": inst_id,
                "line_ids": line_ids,
                "bbox": [int(v) for v in inst["bbox"]],
                "score": float(inst["score"]),
                "text": str(inst["text"]),
            }
        )

    all_lines_out: list[dict[str, Any]] = []
    flagged_lines_out: list[dict[str, Any]] = []
    for line in scored_lines:
        lid = line["line_id"]
        is_flagged = line["score"] >= t
        inst_id = line_to_instance.get(lid) if is_flagged else None
        line_entry = {
            **line,
            "flagged": bool(is_flagged),
            "instance_id": inst_id,
        }
        all_lines_out.append(line_entry)
        if is_flagged:
            flagged_lines_out.append(
                {
                    "line_id": lid,
                    "text": line["text"],
                    "score": line["score"],
                    "bbox": line["bbox"],
                    "instance_id": inst_id,
                }
            )

    stem = image_path.stem
    json_path = out_dir / f"{stem}.json"
    annotated_path = out_dir / f"{stem}_annotated.png"

    payload = {
        "image": image_path.name,
        "image_path": str(image_path),
        "width": int(ocr_res["width"]),
        "height": int(ocr_res["height"]),
        "tier": tier,
        "model_id": model_id,
        "thresholds": {"t": float(t), "g": float(g)},
        "count": len(instances),
        "flagged_lines": flagged_lines_out,
        "instances": instances,
        "lines": all_lines_out,
    }
    _atomic_write_json(json_path, payload)
    render_annotated_image(
        image_path=image_path,
        flagged_lines=flagged_lines_out,
        instances=instances,
        model_id=model_id,
        t=t,
        g=g,
        out_path=annotated_path,
    )

    flagged_texts_joined = " | ".join(inst["text"] for inst in instances)
    return {
        "image": image_path.name,
        "count": len(instances),
        "flagged_texts_joined": flagged_texts_joined,
        "json_path": str(json_path),
        "annotated_path": str(annotated_path),
    }


def _truncate(text: str, max_len: int = 56) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def run_detection(
    input_path: Path,
    out_dir: Path,
    model_choice: str = "best",
    ocr_config_path: Path | None = None,
    frozen_config_path: Path = DEFAULT_FROZEN_PIPELINE,
    models_dir: Path = DEFAULT_MODELS_DIR,
    threshold: float | None = None,
    gap: float | None = None,
) -> list[dict[str, Any]]:
    """Run end-to-end DarkLens detection over one image or a folder of images."""
    images = collect_images(input_path)
    if ocr_config_path is None:
        ocr_cfg = DEFAULT_OCR_CONFIG if DEFAULT_OCR_CONFIG.exists() else DEFAULT_FALLBACK_OCR_CONFIG
    else:
        ocr_cfg = ocr_config_path

    tier, t_val, g_val = resolve_pipeline_settings(
        requested_model=model_choice,
        frozen_path=frozen_config_path,
        models_dir=models_dir,
        override_t=threshold,
        override_g=gap,
    )
    model_id, predict_fn = load_detector_model(tier=tier, models_dir=models_dir)

    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    for img_path in images:
        row = detect_image(
            image_path=img_path,
            out_dir=out_dir,
            tier=tier,
            model_id=model_id,
            predict_fn=predict_fn,
            ocr_config_path=ocr_cfg,
            t=t_val,
            g=g_val,
        )
        summary_rows.append(row)

    _atomic_write_summary_csv(out_dir / "summary.csv", summary_rows)

    print(f"DarkLens Detection | model={model_id} (tier={tier}) | t={t_val:g} g={g_val:g}")
    print("-" * 78)
    print(f"{'Image':<34} {'Count':>5}  {'Flagged Texts'}")
    print("-" * 78)
    total_count = 0
    for row in summary_rows:
        total_count += int(row["count"])
        preview = _truncate(row["flagged_texts_joined"]) if row["flagged_texts_joined"] else "-"
        print(f"{_truncate(row['image'], 34):<34} {row['count']:>5}  {preview}")
    print("-" * 78)
    print(f"Processed {len(summary_rows)} image(s); total instances={total_count}; out={out_dir}")
    return summary_rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m darklens.detect",
        description="Detect and count dark-pattern text instances in UI screenshots.",
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a single screenshot image or a directory of screenshots.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory for <stem>_annotated.png, <stem>.json, and summary.csv.",
    )
    parser.add_argument(
        "--model",
        choices=("best", "classical", "charcnn", "transformer"),
        default="best",
        help="Model tier to run (default: best, resolved from config/frozen_pipeline.json).",
    )
    parser.add_argument(
        "--ocr-config",
        type=Path,
        default=None,
        help="Optional OCR config JSON (default: config/ocr_frozen.json).",
    )
    parser.add_argument(
        "--frozen-config",
        type=Path,
        default=DEFAULT_FROZEN_PIPELINE,
        help="Optional frozen pipeline JSON (default: config/frozen_pipeline.json).",
    )
    parser.add_argument(
        "--threshold",
        "-t",
        type=float,
        default=None,
        help="Optional line score threshold override t.",
    )
    parser.add_argument(
        "--gap",
        "-g",
        type=float,
        default=None,
        help="Optional vertical box-merge gap multiplier override g.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run_detection(
            input_path=args.input_path,
            out_dir=args.out,
            model_choice=args.model,
            ocr_config_path=args.ocr_config,
            frozen_config_path=args.frozen_config,
            threshold=args.threshold,
            gap=args.gap,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
