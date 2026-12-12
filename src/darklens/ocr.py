"""OCR preprocessing, Tesseract extraction, normalization, and coverage helpers."""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pytesseract
from PIL import Image, ImageOps

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RULES_PATH = REPO_ROOT / "config" / "ocr_rules.json"

DEFAULT_OCR_CONFIG: dict[str, Any] = {
    "lang": "eng",
    "word_conf_min": 30,
    "line_min_chars": 4,
    "max_non_ascii_letter_ratio": 0.5,
    "upscale_if_width_lt": 1200,
    "upscale_factor": 2,
    "invert_if_mean_luminance_lt": 0.4,
    "rupee_replacement": "Rs",
    "preprocess": "rule",
    "psm": 6,
}


def load_ocr_config(config: dict[str, Any] | str | Path | None = None) -> dict[str, Any]:
    """Load OCR config merged with defaults from config/ocr_rules.json."""
    merged = dict(DEFAULT_OCR_CONFIG)
    if DEFAULT_RULES_PATH.exists():
        merged.update(json.loads(DEFAULT_RULES_PATH.read_text(encoding="utf-8")))

    if config is None:
        return merged
    if isinstance(config, (str, Path)):
        loaded = json.loads(Path(config).read_text(encoding="utf-8"))
        merged.update(loaded)
        return merged
    if isinstance(config, dict):
        merged.update(config)
        return merged
    raise TypeError(f"Unsupported config type: {type(config)!r}")


def preprocess_image(
    img: Image.Image, preprocess: str, cfg: dict[str, Any]
) -> tuple[Image.Image, float]:
    """Convert image to grayscale and apply configured preprocessing rule."""
    gray = img.convert("L")
    if preprocess == "none":
        return gray, 1.0
    if preprocess != "rule":
        raise ValueError(f"Unknown preprocess mode: {preprocess!r}")

    scale = 1.0
    orig_w, orig_h = gray.size
    upscale_lt = int(cfg["upscale_if_width_lt"])
    if orig_w < upscale_lt:
        factor = float(cfg["upscale_factor"])
        new_w = int(round(orig_w * factor))
        new_h = int(round(orig_h * factor))
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        gray = gray.resize((new_w, new_h), resampling)
        scale = factor

    mean_lum = float(np.asarray(gray, dtype=np.float32).mean()) / 255.0
    if mean_lum < float(cfg["invert_if_mean_luminance_lt"]):
        gray = ImageOps.invert(gray)

    return gray, scale


def normalize_ocr_text(text: str, rupee_replacement: str = "Rs") -> str:
    """Replace rupee symbol with 'Rs' and collapse consecutive whitespace."""
    normalized = text.replace("\u20b9", rupee_replacement)
    return re.sub(r"\s+", " ", normalized).strip()


def non_ascii_letter_ratio(text: str) -> float:
    """Return fraction of alphabetic characters in text that are non-ASCII."""
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    non_ascii = sum(1 for ch in letters if not ch.isascii())
    return non_ascii / len(letters)


def _scale_bbox_to_original(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    scale: float,
    orig_width: int,
    orig_height: int,
) -> list[int]:
    """Scale processed-image [x1, y1, x2, y2] box back to original [x, y, w, h] pixels."""
    bx = max(0, min(orig_width - 1, int(round(x1 / scale))))
    by = max(0, min(orig_height - 1, int(round(y1 / scale))))
    bx2 = max(bx + 1, min(orig_width, int(round(x2 / scale))))
    by2 = max(by + 1, min(orig_height, int(round(y2 / scale))))
    return [bx, by, bx2 - bx, by2 - by]


def ocr_image(
    path: str | Path,
    config: dict[str, Any] | str | Path | None = None,
    *,
    image_label: str | None = None,
) -> dict[str, Any]:
    """Run OCR on an image and return filtered, grouped lines in original-image pixels."""
    img_path = Path(path)
    cfg = load_ocr_config(config)
    preprocess = str(cfg.get("preprocess", "rule"))
    psm = int(cfg.get("psm", 6))
    lang = str(cfg.get("lang", "eng"))
    word_conf_min = float(cfg.get("word_conf_min", 30))
    line_min_chars = int(cfg.get("line_min_chars", 4))
    max_non_ascii = float(cfg.get("max_non_ascii_letter_ratio", 0.5))
    rupee_rep = str(cfg.get("rupee_replacement", "Rs"))

    with Image.open(img_path) as im:
        orig_w, orig_h = im.size
        processed, scale = preprocess_image(im, preprocess, cfg)

    tsv_data = pytesseract.image_to_data(
        processed,
        lang=lang,
        config=f"--psm {psm}",
        output_type=pytesseract.Output.DICT,
    )

    grouped: dict[tuple[int, int, int], list[tuple[str, float, int, int, int, int]]] = defaultdict(list)
    n_items = len(tsv_data.get("text", []))
    for i in range(n_items):
        word = str(tsv_data["text"][i]).strip()
        if not word:
            continue
        conf = float(tsv_data["conf"][i])
        if conf < word_conf_min:
            continue
        wx = int(tsv_data["left"][i])
        wy = int(tsv_data["top"][i])
        ww = int(tsv_data["width"][i])
        wh = int(tsv_data["height"][i])
        key = (
            int(tsv_data["block_num"][i]),
            int(tsv_data["par_num"][i]),
            int(tsv_data["line_num"][i]),
        )
        grouped[key].append((word, conf, wx, wy, wx + ww, wy + wh))

    lines: list[dict[str, Any]] = []
    dropped_non_ascii = 0

    for words in grouped.values():
        raw_line = " ".join(w[0] for w in words)
        text = normalize_ocr_text(raw_line, rupee_replacement=rupee_rep)
        if len(text) < line_min_chars:
            continue
        if non_ascii_letter_ratio(text) >= max_non_ascii:
            dropped_non_ascii += 1
            continue

        x1 = min(w[2] for w in words)
        y1 = min(w[3] for w in words)
        x2 = max(w[4] for w in words)
        y2 = max(w[5] for w in words)
        bbox = _scale_bbox_to_original(x1, y1, x2, y2, scale, orig_w, orig_h)
        line_conf = round(sum(w[1] for w in words) / len(words), 2)
        lines.append(
            {
                "line_id": len(lines),
                "text": text,
                "conf": line_conf,
                "bbox": bbox,
            }
        )

    return {
        "image": image_label if image_label is not None else str(img_path),
        "width": orig_w,
        "height": orig_h,
        "preprocess": preprocess,
        "psm": psm,
        "lines": lines,
        "dropped_non_ascii": dropped_non_ascii,
    }


def box_contains_center(
    gt_box_xywh: list[float] | tuple[float, ...],
    line_bbox_xywh: list[float] | tuple[float, ...],
) -> bool:
    """Return True if the center of line_bbox lies inside gt_box (both [x, y, w, h])."""
    gx, gy, gw, gh = gt_box_xywh
    lx, ly, lw, lh = line_bbox_xywh
    cx = lx + lw / 2.0
    cy = ly + lh / 2.0
    return (gx <= cx <= gx + gw) and (gy <= cy <= gy + gh)


def compute_box_coverage(
    ocr_lines: list[dict[str, Any]],
    gt_boxes_xywh: list[list[float] | tuple[float, ...]],
) -> tuple[int, int]:
    """Count how many GT boxes contain the center of at least one OCR line."""
    if not gt_boxes_xywh:
        return 0, 0
    covered = 0
    for gt_box in gt_boxes_xywh:
        if any(box_contains_center(gt_box, line["bbox"]) for line in ocr_lines):
            covered += 1
    return covered, len(gt_boxes_xywh)
