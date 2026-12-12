"""Leakage, schema, and data-pipeline tests for DarkLens."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image

from darklens.data import (
    DEFAULT_CTX_SPLIT,
    DEFAULT_D1_SPLIT,
    DEFAULT_SPLITS_CONFIG,
    build_training_table,
    load_splits_config,
)

ROOT = Path(__file__).resolve().parent.parent


def _assert_disjoint_across_splits(df: pd.DataFrame, key_col: str) -> None:
    splits = ["train", "val", "test"]
    sets = {s: set(df.loc[df["split"] == s, key_col].tolist()) for s in splits}
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            overlap = sets[s1] & sets[s2]
            assert not overlap, f"Leakage on {key_col} between {s1} and {s2}: {list(overlap)[:5]}"


def test_d1_split_no_leakage_and_print_balance() -> None:
    d1 = pd.read_csv(DEFAULT_D1_SPLIT, encoding="utf-8")
    assert len(d1) == 2356
    assert set(d1["split"]) == {"train", "val", "test"}

    # Fold mapping matches config/splits.json
    assert set(d1.loc[d1["fold"] == 0, "split"]) == {"test"}
    assert set(d1.loc[d1["fold"] == 1, "split"]) == {"val"}
    assert set(d1.loc[d1["fold"].isin([2, 3, 4, 5, 6]), "split"]) == {"train"}

    # Merged rare categories into Other
    for rare in ("Obstruction", "Sneaking", "Forced Action"):
        assert rare not in set(d1["category_merged"])
    assert "Other" in set(d1["category_merged"])

    # Leakage assertions: group_id, page_id, and digit-masked template
    _assert_disjoint_across_splits(d1, "group_id")
    _assert_disjoint_across_splits(d1, "page_id")
    d1["recomputed_template"] = d1["text"].astype(str).apply(
        lambda s: re.sub(r"\d+", "0", s.lower()).strip()
    )
    _assert_disjoint_across_splits(d1, "recomputed_template")

    bal = d1.groupby(["split", "label"]).size().unstack(fill_value=0)
    print("\nD1 class balance per split:\n", bal)
    assert int(bal.loc["train"].sum()) > int(bal.loc["val"].sum())
    assert int(bal.loc["val", 1]) > 0 and int(bal.loc["test", 1]) > 0


def test_contextdp_split_no_leakage_and_print_balance() -> None:
    cfg = load_splits_config(DEFAULT_SPLITS_CONFIG)
    ctx = pd.read_csv(DEFAULT_CTX_SPLIT, encoding="utf-8")
    assert len(ctx) == 162
    assert int(ctx["has_target"].sum()) == 71
    assert set(ctx["split"]) == {"train", "val", "test"}

    # No site / image leakage across splits
    _assert_disjoint_across_splits(ctx, "site")
    _assert_disjoint_across_splits(ctx, "image_id")
    _assert_disjoint_across_splits(ctx, "coco_image_id")

    # Verify visual categories are excluded from target_categories
    ignore_cats = set(cfg["contextdp"]["ignore_categories"])
    for tc in ctx["target_categories"].dropna():
        for cat in str(tc).split(";"):
            if cat:
                assert cat not in ignore_cats

    bal = ctx.groupby(["split", "has_target"]).size().unstack(fill_value=0)
    print("\nContextDP class balance per split:\n", bal)
    assert len(ctx[ctx["split"] == "train"]) == 97
    assert len(ctx[ctx["split"] == "val"]) == 32
    assert len(ctx[ctx["split"] == "test"]) == 33


def test_build_training_table_d1_and_synthetic_ctx(tmp_path: Path) -> None:
    # 1. D1 only
    d1_tbl = build_training_table({"include_d1": True, "include_contextdp": False})
    assert list(d1_tbl.columns) == ["text", "label", "source"]
    assert set(d1_tbl["source"]) == {"d1"}
    assert set(d1_tbl["label"]) == {0, 1}
    d1_df = pd.read_csv(DEFAULT_D1_SPLIT, encoding="utf-8")
    assert len(d1_tbl) == int((d1_df["split"] == "train").sum())

    # 2. Synthetic OCR cache for one train, one val, and one test ContextDP image
    ctx_df = pd.read_csv(DEFAULT_CTX_SPLIT, encoding="utf-8")
    coco = json.loads((ROOT / "data" / "raw" / "contextdp" / "web" / "bounding-boxes.json").read_text(encoding="utf-8"))
    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    cfg = load_splits_config(DEFAULT_SPLITS_CONFIG)
    target_cats = set(cfg["contextdp"]["target_categories"])
    ignore_cats = set(cfg["contextdp"]["ignore_categories"])

    # Pick a train image that has a target box, plus one val and one test image
    train_pos_row = ctx_df[(ctx_df["split"] == "train") & (ctx_df["has_target"] == 1)].iloc[0]
    val_row = ctx_df[ctx_df["split"] == "val"].iloc[0]
    test_row = ctx_df[ctx_df["split"] == "test"].iloc[0]

    train_anns = [a for a in coco["annotations"] if a["image_id"] == int(train_pos_row["coco_image_id"])]
    target_ann = next(a for a in train_anns if cat_map[a["category_id"]] in target_cats)

    # Also locate an image with an ignore category in train, or add synthetic ignore box
    ocr_dir = tmp_path / "ocr"
    ocr_dir.mkdir(parents=True, exist_ok=True)

    # Write synthetic OCR for train image: one overlapping target box, one far negative box
    train_ocr = {
        "image": train_pos_row["file_name"],
        "width": int(train_pos_row["width"]),
        "height": int(train_pos_row["height"]),
        "preprocess": "none",
        "psm": 6,
        "lines": [
            {"line_id": 0, "text": "Only 2 left!", "conf": 90.0, "bbox": target_ann["bbox"]},
            {"line_id": 1, "text": "Privacy Policy", "conf": 92.0, "bbox": [1, 1, 20, 10]},
        ],
    }
    (ocr_dir / f"{train_pos_row['image_id']}.json").write_text(json.dumps(train_ocr), encoding="utf-8")

    # Write synthetic OCR for val & test with sentinel text that MUST NOT appear in training table
    for r, tag in [(val_row, "SENTINEL_VAL_LEAK"), (test_row, "SENTINEL_TEST_LEAK")]:
        payload = {
            "image": r["file_name"],
            "width": int(r["width"]),
            "height": int(r["height"]),
            "preprocess": "none",
            "psm": 6,
            "lines": [{"line_id": 0, "text": tag, "conf": 90.0, "bbox": [10, 10, 100, 20]}],
        }
        (ocr_dir / f"{r['image_id']}.json").write_text(json.dumps(payload), encoding="utf-8")

    combined = build_training_table(
        {"include_d1": True, "include_contextdp": True, "ctx_ocr_dir": str(ocr_dir)}
    )
    assert list(combined.columns) == ["text", "label", "source"]
    assert not combined["text"].str.contains("SENTINEL_VAL_LEAK|SENTINEL_TEST_LEAK").any()
    ctx_sub = combined[combined["source"].isin(["ctx_pos", "ctx_neg"])]
    assert len(ctx_sub) >= 1
    assert any((ctx_sub["text"] == "Only 2 left!") & (ctx_sub["label"] == 1) & (ctx_sub["source"] == "ctx_pos"))
    # Ignore-category exclusion check: pick a train image with ignore box if available
    ignore_rows = ctx_df[(ctx_df["split"] == "train") & (ctx_df["n_ignore_boxes"] > 0)]
    if not ignore_rows.empty:
        ir = ignore_rows.iloc[0]
        iann = next(
            a for a in coco["annotations"]
            if a["image_id"] == int(ir["coco_image_id"]) and cat_map[a["category_id"]] in ignore_cats
        )
        (ocr_dir / f"{ir['image_id']}.json").write_text(
            json.dumps(
                {
                    "image": ir["file_name"],
                    "width": int(ir["width"]),
                    "height": int(ir["height"]),
                    "preprocess": "none",
                    "psm": 6,
                    "lines": [{"line_id": 0, "text": "IGNORED_VISUAL_BOX", "conf": 95.0, "bbox": iann["bbox"]}],
                }
            ),
            encoding="utf-8",
        )
        combined2 = build_training_table(
            {"include_d1": False, "include_contextdp": True, "ctx_ocr_dir": str(ocr_dir)}
        )
        assert not (combined2["text"] == "IGNORED_VISUAL_BOX").any()


def test_manifest_and_eda_figures() -> None:
    cfg = load_splits_config(DEFAULT_SPLITS_CONFIG)
    manifest = json.loads((ROOT / "data" / "raw" / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["contextdp_sha256"] == cfg["contextdp"]["sha256"]

    fig_dir = ROOT / "results" / "figures"
    pngs = sorted(fig_dir.glob("fig_01_*.png"))
    assert len(pngs) == 4
    for png in pngs:
        assert png.with_suffix(".csv").exists(), f"Missing CSV for {png.name}"
        with Image.open(png) as im:
            dpi = im.info.get("dpi", (0, 0))
            assert dpi[0] >= 200 and dpi[1] >= 200, f"{png.name} DPI {dpi} < 200"
