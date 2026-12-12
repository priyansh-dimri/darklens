"""Dataset loading, leakage-safe splitting, and training-table construction for DarkLens."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SPLITS_CONFIG = ROOT / "config" / "splits.json"
DEFAULT_D1_RAW = ROOT / "data" / "raw" / "d1" / "dataset.tsv"
DEFAULT_CTX_WEB = ROOT / "data" / "raw" / "contextdp" / "web"
DEFAULT_D1_SPLIT = ROOT / "data" / "splits" / "d1_split.csv"
DEFAULT_CTX_SPLIT = ROOT / "data" / "splits" / "contextdp_split.csv"
DEFAULT_CTX_OCR_DIR = ROOT / "data" / "interim" / "ocr" / "contextdp"


def load_splits_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load split configuration JSON."""
    path = Path(config_path) if config_path is not None else DEFAULT_SPLITS_CONFIG
    return json.loads(path.read_text(encoding="utf-8"))


def normalize_template(text: Any) -> str:
    """Digit-mask and lowercase text for near-duplicate template grouping."""
    return re.sub(r"\d+", "0", str(text).lower()).strip()


def compute_d1_groups(df: pd.DataFrame) -> list[int]:
    """Union-find group assignment linking rows by page_id OR digit-masked template."""
    n = len(df)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    seen_page: dict[Any, int] = {}
    seen_tmpl: dict[str, int] = {}
    templates = df["text"].map(normalize_template)

    for idx, (page_id, tmpl) in enumerate(zip(df["page_id"], templates)):
        if page_id in seen_page:
            union(idx, seen_page[page_id])
        else:
            seen_page[page_id] = idx

        if tmpl in seen_tmpl:
            union(idx, seen_tmpl[tmpl])
        else:
            seen_tmpl[tmpl] = idx

    roots = [find(i) for i in range(n)]
    remap: dict[int, int] = {}
    group_ids: list[int] = []
    for r in roots:
        if r not in remap:
            remap[r] = len(remap)
        group_ids.append(remap[r])
    return group_ids


def build_d1_splits(
    d1_raw_path: Path | str = DEFAULT_D1_RAW,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build leakage-safe StratifiedGroupKFold splits for D1 (ec-darkpattern)."""
    cfg = cfg if cfg is not None else load_splits_config()
    d1_cfg = cfg["d1"]
    seed = int(cfg["seed"])
    n_splits = int(d1_cfg["n_splits"])
    test_fold = int(d1_cfg["test_fold"])
    val_fold = int(d1_cfg["val_fold"])
    train_folds = {int(f) for f in d1_cfg["train_folds"]}
    merge_map: dict[str, str] = d1_cfg["merge_categories"]

    df = pd.read_csv(Path(d1_raw_path), sep="\t", encoding="utf-8")
    out = pd.DataFrame(
        {
            "row_id": range(len(df)),
            "page_id": df["page_id"],
            "text": df["text"].astype(str),
            "template": df["text"].map(normalize_template),
            "label": df["label"].astype(int),
            "pattern_category": df["Pattern Category"].astype(str),
        }
    )
    out["category_merged"] = out["pattern_category"].replace(merge_map)
    out["group_id"] = compute_d1_groups(out)

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [-1] * len(out)
    for fold_idx, (_, hold_idx) in enumerate(
        sgkf.split(out, out["category_merged"], out["group_id"])
    ):
        for i in hold_idx:
            folds[i] = fold_idx

    if any(f < 0 for f in folds):
        raise RuntimeError("Some D1 rows were not assigned a fold")

    def fold_to_split(f: int) -> str:
        if f == test_fold:
            return "test"
        if f == val_fold:
            return "val"
        if f in train_folds:
            return "train"
        raise ValueError(f"Unexpected fold index {f}")

    out["fold"] = folds
    out["split"] = [fold_to_split(f) for f in folds]
    return out


def load_contextdp_web_metadata(
    ctx_web_dir: Path | str = DEFAULT_CTX_WEB,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Load ContextDP web screenshot metadata and target counts from COCO JSON."""
    cfg = cfg if cfg is not None else load_splits_config()
    ctx_cfg = cfg["contextdp"]
    target_cats = set(ctx_cfg["target_categories"])
    ignore_cats = set(ctx_cfg["ignore_categories"])

    bbox_path = Path(ctx_web_dir) / "bounding-boxes.json"
    coco = json.loads(bbox_path.read_text(encoding="utf-8"))
    cat_map = {c["id"]: c["name"] for c in coco["categories"]}

    anns_by_img: dict[int, list[dict[str, Any]]] = {im["id"]: [] for im in coco["images"]}
    for ann in coco["annotations"]:
        anns_by_img[ann["image_id"]].append(ann)

    rows = []
    for im in coco["images"]:
        file_name = str(im["file_name"])
        stem = Path(file_name).stem
        site = stem.removeprefix("www.")
        img_anns = anns_by_img.get(im["id"], [])
        cat_names = [cat_map[a["category_id"]] for a in img_anns]
        targets = [c for c in cat_names if c in target_cats]
        ignores = [c for c in cat_names if c in ignore_cats]
        rows.append(
            {
                "image_id": stem,
                "coco_image_id": int(im["id"]),
                "file_name": file_name,
                "site": site,
                "width": int(im["width"]),
                "height": int(im["height"]),
                "has_target": int(len(targets) > 0),
                "n_target_boxes": len(targets),
                "n_ignore_boxes": len(ignores),
                "target_categories": ";".join(sorted(set(targets))),
                "all_categories": ";".join(sorted(set(cat_names))),
            }
        )
    return pd.DataFrame(rows)


def build_contextdp_splits(
    ctx_web_dir: Path | str = DEFAULT_CTX_WEB,
    cfg: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build 60/20/20 site-level stratified splits for ContextDP web screenshots."""
    cfg = cfg if cfg is not None else load_splits_config()
    ctx_cfg = cfg["contextdp"]
    seed = int(cfg["seed"])
    train_frac = float(ctx_cfg["train_frac"])
    val_frac = float(ctx_cfg["val_frac"])
    test_frac = float(ctx_cfg["test_frac"])

    if abs((train_frac + val_frac + test_frac) - 1.0) > 1e-6:
        raise ValueError("ContextDP split fractions must sum to 1.0")

    meta = load_contextdp_web_metadata(ctx_web_dir, cfg)
    if meta["site"].nunique() != len(meta):
        raise RuntimeError("Duplicate site detected in ContextDP web metadata")

    train_idx, temp_idx = train_test_split(
        meta.index.to_numpy(),
        test_size=1.0 - train_frac,
        stratify=meta["has_target"],
        random_state=seed,
    )
    temp_df = meta.loc[temp_idx]
    val_ratio_in_temp = val_frac / (val_frac + test_frac)
    val_idx, test_idx = train_test_split(
        temp_df.index.to_numpy(),
        test_size=1.0 - val_ratio_in_temp,
        stratify=temp_df["has_target"],
        random_state=seed,
    )

    split_col = pd.Series(index=meta.index, dtype="object")
    split_col.loc[train_idx] = "train"
    split_col.loc[val_idx] = "val"
    split_col.loc[test_idx] = "test"
    meta["split"] = split_col
    return meta


def box_overlap_ios(box_a: list[float] | tuple[float, ...], box_b: list[float] | tuple[float, ...]) -> float:
    """Intersection over smaller box area for [x, y, w, h] boxes."""
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    if aw <= 0 or ah <= 0 or bw <= 0 or bh <= 0:
        return 0.0
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    smaller = min(aw * ah, bw * bh)
    return float(inter / smaller)


def label_ocr_lines_with_boxes(
    lines: list[dict[str, Any]],
    annotations: list[dict[str, Any]],
    cat_map: dict[int, str],
    target_categories: set[str],
    ignore_categories: set[str],
    overlap_threshold: float = 0.3,
) -> list[dict[str, Any]]:
    """Assign binary label (1 target, 0 non-target) or ignore (None) to OCR lines."""
    target_boxes = [a["bbox"] for a in annotations if cat_map.get(a["category_id"]) in target_categories]
    ignore_boxes = [a["bbox"] for a in annotations if cat_map.get(a["category_id"]) in ignore_categories]

    labeled: list[dict[str, Any]] = []
    for line in lines:
        lbox = line.get("bbox")
        if not lbox or len(lbox) != 4:
            continue
        is_target = any(box_overlap_ios(lbox, tb) >= overlap_threshold for tb in target_boxes)
        if is_target:
            labeled.append({**line, "y_true": 1, "ignore": False})
            continue
        is_ignore = any(box_overlap_ios(lbox, ib) >= overlap_threshold for ib in ignore_boxes)
        if is_ignore:
            labeled.append({**line, "y_true": None, "ignore": True})
            continue
        labeled.append({**line, "y_true": 0, "ignore": False})
    return labeled


def _resolve_config(config: dict[str, Any] | Path | str | None) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, (str, Path)):
        return json.loads(Path(config).read_text(encoding="utf-8"))
    return dict(config)


def build_training_table(config: dict[str, Any] | Path | str | None = None) -> pd.DataFrame:
    """Build combined training table with columns ['text', 'label', 'source'].

    Sources:
      - 'd1': D1 train split from data/splits/d1_split.csv
      - 'ctx_pos': ContextDP train OCR lines overlapping target categories
      - 'ctx_neg': ContextDP train OCR lines outside target and ignore categories
    """
    cfg = _resolve_config(config)
    splits_cfg = load_splits_config(cfg.get("splits_config_path", DEFAULT_SPLITS_CONFIG))

    d1_split_path = Path(cfg.get("d1_split_path", DEFAULT_D1_SPLIT))
    ctx_split_path = Path(cfg.get("ctx_split_path", DEFAULT_CTX_SPLIT))
    ctx_bbox_path = Path(cfg.get("ctx_bbox_path", DEFAULT_CTX_WEB / "bounding-boxes.json"))
    ctx_ocr_dir = Path(cfg.get("ctx_ocr_dir", DEFAULT_CTX_OCR_DIR))

    include_d1 = bool(cfg.get("include_d1", True))
    include_ctx_opt = cfg.get("include_contextdp", None)
    overlap_threshold = float(cfg.get("box_overlap_threshold", 0.3))
    seed = int(cfg.get("seed", splits_cfg["seed"]))

    frames: list[pd.DataFrame] = []

    if include_d1:
        d1_df = pd.read_csv(d1_split_path, encoding="utf-8")
        d1_train = d1_df[d1_df["split"] == "train"].copy()
        frames.append(
            pd.DataFrame(
                {
                    "text": d1_train["text"].astype(str).str.strip(),
                    "label": d1_train["label"].astype(int),
                    "source": "d1",
                }
            )
        )

    ocr_files_exist = ctx_ocr_dir.exists() and any(ctx_ocr_dir.glob("*.json"))
    if include_ctx_opt is True and not ocr_files_exist:
        raise FileNotFoundError(
            f"include_contextdp=True requested, but no OCR cache JSONs found in {ctx_ocr_dir}"
        )
    include_ctx = bool(include_ctx_opt) if include_ctx_opt is not None else ocr_files_exist

    if include_ctx:
        ctx_splits = pd.read_csv(ctx_split_path, encoding="utf-8")
        ctx_train = ctx_splits[ctx_splits["split"] == "train"]
        coco = json.loads(ctx_bbox_path.read_text(encoding="utf-8"))
        cat_map = {c["id"]: c["name"] for c in coco["categories"]}
        target_cats = set(splits_cfg["contextdp"]["target_categories"])
        ignore_cats = set(splits_cfg["contextdp"]["ignore_categories"])

        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for ann in coco["annotations"]:
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

        ctx_rows: list[dict[str, Any]] = []
        for _, row in ctx_train.iterrows():
            stem = str(row["image_id"])
            ocr_path = ctx_ocr_dir / f"{stem}.json"
            if not ocr_path.exists():
                continue
            ocr_data = json.loads(ocr_path.read_text(encoding="utf-8"))
            anns = anns_by_img.get(int(row["coco_image_id"]), [])
            labeled_lines = label_ocr_lines_with_boxes(
                ocr_data.get("lines", []),
                anns,
                cat_map,
                target_cats,
                ignore_cats,
                overlap_threshold=overlap_threshold,
            )
            for item in labeled_lines:
                if item["ignore"]:
                    continue
                txt = str(item.get("text", "")).strip()
                if not txt:
                    continue
                y = int(item["y_true"])
                ctx_rows.append(
                    {
                        "text": txt,
                        "label": y,
                        "source": "ctx_pos" if y == 1 else "ctx_neg",
                    }
                )

        if ctx_rows:
            ctx_df = pd.DataFrame(ctx_rows)
            max_neg_ratio = cfg.get("ctx_neg_max_ratio")
            if max_neg_ratio is not None:
                pos_df = ctx_df[ctx_df["source"] == "ctx_pos"]
                neg_df = ctx_df[ctx_df["source"] == "ctx_neg"]
                max_neg = int(len(pos_df) * float(max_neg_ratio))
                if len(neg_df) > max_neg:
                    neg_df = neg_df.sample(n=max_neg, random_state=seed)
                ctx_df = pd.concat([pos_df, neg_df], ignore_index=True)
            frames.append(ctx_df)

    if not frames:
        return pd.DataFrame(columns=["text", "label", "source"])

    combined = pd.concat(frames, ignore_index=True)
    combined = combined[combined["text"].str.len() > 0].reset_index(drop=True)
    if "sources" in cfg and cfg["sources"] is not None:
        allowed = set(cfg["sources"])
        combined = combined[combined["source"].isin(allowed)].reset_index(drop=True)
    return combined[["text", "label", "source"]]


def load_contextdp_eval_lines(
    split: str,
    cfg: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Load ContextDP OCR lines with ground-truth labels and true target box counts for one split.

    Ignore boxes (DEFAULT CHOICE, ATTENTION DISTRACTION) are excluded from line evaluation.
    Returns (lines_df, true_counts_by_image_id).
    """
    splits_cfg = cfg if cfg is not None else load_splits_config()
    ctx_splits = pd.read_csv(DEFAULT_CTX_SPLIT, encoding="utf-8")
    sub = ctx_splits[ctx_splits["split"] == split].copy()
    coco = json.loads((DEFAULT_CTX_WEB / "bounding-boxes.json").read_text(encoding="utf-8"))
    cat_map = {c["id"]: c["name"] for c in coco["categories"]}
    target_cats = set(splits_cfg["contextdp"]["target_categories"])
    ignore_cats = set(splits_cfg["contextdp"]["ignore_categories"])

    anns_by_img: dict[int, list[dict[str, Any]]] = {}
    for ann in coco["annotations"]:
        anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    rows: list[dict[str, Any]] = []
    true_counts: dict[str, int] = {}
    for _, srow in sub.iterrows():
        img_id = str(srow["image_id"])
        coco_id = int(srow["coco_image_id"])
        anns = anns_by_img.get(coco_id, [])
        target_anns = [a for a in anns if cat_map.get(a["category_id"]) in target_cats]
        ignore_anns = [a for a in anns if cat_map.get(a["category_id"]) in ignore_cats]
        true_counts[img_id] = len(target_anns)

        ocr_path = DEFAULT_CTX_OCR_DIR / f"{img_id}.json"
        ocr_data = json.loads(ocr_path.read_text(encoding="utf-8"))
        for line in ocr_data.get("lines", []):
            lbox = line["bbox"]
            # Check center inside any target box first, falling back to IoS >= 0.3 for consistency
            lx, ly, lw, lh = lbox
            cx, cy = lx + lw / 2.0, ly + lh / 2.0
            matched_cat = None
            for a in target_anns:
                gx, gy, gw, gh = a["bbox"]
                if (gx <= cx <= gx + gw) and (gy <= cy <= gy + gh):
                    matched_cat = cat_map[a["category_id"]]
                    break
            if matched_cat is None:
                for a in target_anns:
                    if box_overlap_ios(lbox, a["bbox"]) >= 0.3:
                        matched_cat = cat_map[a["category_id"]]
                        break
            if matched_cat is not None:
                y_true = 1
                cat = matched_cat
            elif any(box_overlap_ios(lbox, a["bbox"]) >= 0.3 for a in ignore_anns):
                continue
            else:
                y_true = 0
                cat = "NONE"

            rows.append(
                {
                    "image_id": img_id,
                    "split": split,
                    "line_id": int(line["line_id"]),
                    "text": str(line["text"]),
                    "conf": float(line["conf"]),
                    "bbox_x": int(lbox[0]),
                    "bbox_y": int(lbox[1]),
                    "bbox_w": int(lbox[2]),
                    "bbox_h": int(lbox[3]),
                    "y_true": y_true,
                    "category": cat,
                }
            )
    return pd.DataFrame(rows), true_counts

