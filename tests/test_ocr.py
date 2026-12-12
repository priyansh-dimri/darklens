"""Unit and integration tests for OCR module and restartable OCR cache."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from darklens.ocr import (
    box_contains_center,
    compute_box_coverage,
    non_ascii_letter_ratio,
    normalize_ocr_text,
    ocr_image,
)

LIBERATION_SANS = Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf")


def _load_font(size: int = 44) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    if LIBERATION_SANS.exists():
        return ImageFont.truetype(str(LIBERATION_SANS), size=size)
    return ImageFont.load_default(size=size)


def _draw_text_image(
    path: Path,
    size: tuple[int, int],
    text: str,
    xy: tuple[int, int],
    bg: tuple[int, int, int] = (255, 255, 255),
    fg: tuple[int, int, int] = (0, 0, 0),
    font_size: int = 44,
) -> tuple[int, int, int, int]:
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)
    draw.text(xy, text, fill=fg, font=font)
    left, top, right, bottom = draw.textbbox(xy, text, font=font)
    img.save(path)
    return left, top, right - left, bottom - top


def test_ocr_bbox_without_upscale(tmp_path: Path) -> None:
    img_path = tmp_path / "wide.png"
    gt_x, gt_y, gt_w, gt_h = _draw_text_image(
        img_path, size=(1400, 300), text="Only 2 left!", xy=(250, 100)
    )

    res = ocr_image(img_path, {"preprocess": "rule", "psm": 6})
    assert res["width"] == 1400
    assert res["height"] == 300
    assert res["preprocess"] == "rule"
    assert res["psm"] == 6
    assert len(res["lines"]) >= 1

    matched = [ln for ln in res["lines"] if "only" in ln["text"].lower() and "left" in ln["text"].lower()]
    assert matched, f"Expected 'Only 2 left!' in OCR output, got {res['lines']}"

    bx, by, bw, bh = matched[0]["bbox"]
    assert abs(bx - gt_x) <= 20
    assert abs(by - gt_y) <= 20
    assert abs((bx + bw) - (gt_x + gt_w)) <= 25
    assert abs((by + bh) - (gt_y + gt_h)) <= 20


def test_ocr_bbox_with_2x_upscale(tmp_path: Path) -> None:
    img_path = tmp_path / "narrow.png"
    gt_x, gt_y, gt_w, gt_h = _draw_text_image(
        img_path, size=(800, 250), text="Limited time offer", xy=(140, 85)
    )

    res_rule = ocr_image(img_path, {"preprocess": "rule", "psm": 6})
    assert res_rule["width"] == 800
    assert res_rule["height"] == 250
    matched = [ln for ln in res_rule["lines"] if "limited" in ln["text"].lower()]
    assert matched, f"Expected 'Limited time offer' in OCR output, got {res_rule['lines']}"

    bx, by, bw, bh = matched[0]["bbox"]
    # Verify coordinates were divided back by 2x upscale factor into original 800x250 pixels
    assert 0 <= bx < 800 and bx + bw <= 800
    assert 0 <= by < 250 and by + bh <= 250
    assert abs(bx - gt_x) <= 20
    assert abs(by - gt_y) <= 20
    assert abs((bx + bw) - (gt_x + gt_w)) <= 25
    assert abs((by + bh) - (gt_y + gt_h)) <= 20


def test_ocr_dark_background_inversion(tmp_path: Path) -> None:
    img_path = tmp_path / "dark.png"
    _draw_text_image(
        img_path,
        size=(800, 220),
        text="Hurry sale ends soon",
        xy=(110, 75),
        bg=(15, 15, 15),
        fg=(245, 245, 245),
    )

    res = ocr_image(img_path, {"preprocess": "rule", "psm": 6})
    joined = " ".join(ln["text"].lower() for ln in res["lines"])
    assert "hurry" in joined and "sale" in joined


def test_rupee_normalization_and_non_ascii_helpers() -> None:
    assert normalize_ocr_text("Only   ₹499\t today") == "Only Rs499 today"
    assert non_ascii_letter_ratio("Hello world") == 0.0
    assert non_ascii_letter_ratio("00:12:45") == 0.0
    assert non_ascii_letter_ratio("अरे वाह") == 1.0
    assert non_ascii_letter_ratio("ab αβ") == pytest.approx(0.5)


def test_ocr_filters_rupee_conf_and_non_ascii(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    img_path = tmp_path / "mocked.png"
    Image.new("RGB", (800, 400), (255, 255, 255)).save(img_path)

    # 800px wide -> 2x upscale in preprocess='rule', so boxes in processed space are 2x original.
    fake_tsv = {
        "block_num": [1, 1, 1, 2, 3, 4, 5],
        "par_num": [1, 1, 1, 1, 1, 1, 1],
        "line_num": [1, 1, 1, 1, 1, 1, 1],
        "left": [100, 200, 300, 100, 100, 100, 100],
        "top": [40, 40, 40, 120, 200, 280, 340],
        "width": [80, 60, 80, 120, 40, 140, 120],
        "height": [30, 30, 30, 30, 30, 30, 30],
        "conf": [90, 20, 85, 88, 92, 95, 91],
        "text": ["₹499", "bad", "only", "अरे वाह", "ok", "00:15:30", "ab αβ"],
    }

    monkeypatch.setattr("darklens.ocr.pytesseract.image_to_data", lambda *a, **kw: fake_tsv)

    res = ocr_image(img_path, {"preprocess": "rule", "psm": 6})
    # Line 1: '₹499 only' (word 'bad' conf=20 filtered out), bbox union [100,40,380,70] / 2 -> [50,20,140,15]
    # Line 2: 'अरे वाह' -> 100% non-ASCII -> dropped
    # Line 3: 'ok' -> len 2 < 4 -> skipped (not counted in dropped_non_ascii)
    # Line 4: '00:15:30' -> 0 letters -> kept
    # Line 5: 'ab αβ' -> 2/4 = 0.5 >= 0.5 -> dropped
    assert res["dropped_non_ascii"] == 2
    assert len(res["lines"]) == 2
    assert res["lines"][0]["text"] == "Rs499 only"
    assert res["lines"][0]["bbox"] == [50, 20, 140, 15]
    assert res["lines"][0]["conf"] == pytest.approx(87.5)
    assert res["lines"][1]["text"] == "00:15:30"


def test_box_coverage() -> None:
    lines = [
        {"line_id": 0, "text": "Only 2 left", "conf": 90.0, "bbox": [100, 100, 80, 20]},
        {"line_id": 1, "text": "Free shipping", "conf": 88.0, "bbox": [300, 300, 100, 20]},
    ]
    gt_boxes = [
        [90, 90, 100, 40],   # center (140, 110) inside
        [500, 500, 80, 30],  # uncovered
    ]
    assert box_contains_center(gt_boxes[0], lines[0]["bbox"]) is True
    assert box_contains_center(gt_boxes[1], lines[0]["bbox"]) is False
    assert compute_box_coverage(lines, gt_boxes) == (1, 2)


def test_ocr_cache_restartable(tmp_path: Path) -> None:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import ocr_cache  # noqa: E402

    in_dir = tmp_path / "raw"
    in_dir.mkdir()
    _draw_text_image(in_dir / "img_a.png", (800, 200), "Only 1 left", (100, 70))
    _draw_text_image(in_dir / "img_b.png", (800, 200), "Offer ends soon", (100, 70))

    cfg_path = tmp_path / "ocr_cfg.json"
    cfg_path.write_text(json.dumps({"preprocess": "rule", "psm": 6}), encoding="utf-8")
    out_dir = tmp_path / "cache"

    s1 = ocr_cache.run_cache(
        dataset="contextdp",
        config_path=cfg_path,
        out_dir=out_dir,
        input_dir=in_dir,
    )
    assert s1["total"] == 2
    assert s1["processed"] == 2
    assert s1["skipped"] == 0
    assert (out_dir / "img_a.json").exists()
    assert (out_dir / "img_b.json").exists()
    assert (out_dir / "DONE").exists()

    cached_a = json.loads((out_dir / "img_a.json").read_text(encoding="utf-8"))
    assert set(["image", "width", "height", "preprocess", "psm", "lines"]).issubset(cached_a.keys())

    # Second run must skip all existing JSONs
    s2 = ocr_cache.run_cache(
        dataset="contextdp",
        config_path=cfg_path,
        out_dir=out_dir,
        input_dir=in_dir,
    )
    assert s2["processed"] == 0
    assert s2["skipped"] == 2
