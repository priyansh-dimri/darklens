"""Line-merging counting layer and (t, g) calibration on ContextDP-val for DarkLens."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from darklens.data import ROOT, load_contextdp_eval_lines
from darklens.metrics import count_metrics, line_metrics

DEFAULT_T_GRID: list[float] = [round(0.30 + 0.02 * i, 4) for i in range(35)] + [
    0.985,
    0.99,
    0.995,
    0.999,
]
EXTENDED_T_TAIL: list[float] = [
    0.9995,
    0.9999,
    0.99995,
    0.99999,
    0.999995,
    0.999999,
    0.9999995,
    0.9999999,
    0.99999999,
    0.999999999,
]
DEFAULT_G_GRID: list[float] = [0.0, 0.5, 1.0, 1.5, 2.0]

DEFAULT_TIER_RUNS: dict[str, Path] = {
    "tier_a": Path("results/runs/tierA_noise0_ctxneg1_ctxpos1/predictions.csv"),
    "tier_b": Path("results/runs/tierB_ocr_noise_ctx_neg_pos_s1/predictions.csv"),
    "tier_c": Path("results/runs/tierC_ocr_noise_ctx_neg_pos_s0/predictions.csv"),
}


def _extract_bbox(line: dict[str, Any]) -> tuple[float, float, float, float]:
    if "bbox" in line and line["bbox"] is not None:
        bbox = line["bbox"]
        if len(bbox) != 4:
            raise ValueError(f"Expected bbox of length 4, got {bbox!r}")
        return float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
    return (
        float(line["bbox_x"]),
        float(line["bbox_y"]),
        float(line["bbox_w"]),
        float(line["bbox_h"]),
    )


def _format_bbox(coords: Sequence[tuple[float, float, float, float]], raw_lines: list[dict[str, Any]]) -> list[int | float]:
    x_min = min(c[0] for c in coords)
    y_min = min(c[1] for c in coords)
    x_max = max(c[0] + c[2] for c in coords)
    y_max = max(c[1] + c[3] for c in coords)
    vals = [x_min, y_min, x_max - x_min, y_max - y_min]

    all_int = True
    for line in raw_lines:
        raw = line.get("bbox")
        items = raw if raw is not None else [line["bbox_x"], line["bbox_y"], line["bbox_w"], line["bbox_h"]]
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in items):
            all_int = False
            break
    if all_int:
        return [int(v) for v in vals]
    return [float(v) for v in vals]


def _should_merge(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
    g: float,
) -> bool:
    x1, y1, w1, h1 = box_a
    x2, y2, w2, h2 = box_b
    max_h = max(h1, h2)
    v_gap = max(0.0, max(y1, y2) - min(y1 + h1, y2 + h2))
    if v_gap > g * max_h:
        return False
    h_overlap = max(x1, x2) <= min(x1 + w1, x2 + w2)
    h_gap = max(0.0, max(x1, x2) - min(x1 + w1, x2 + w2))
    return h_overlap or (h_gap <= 1.0 * max_h)


def merge_flagged_lines(
    lines: Sequence[dict[str, Any]],
    t: float,
    g: float,
) -> list[dict[str, Any]]:
    """Filter lines with score >= t and merge spatially close boxes into dark-pattern instances.

    Two flagged lines merge (via connected components / union-find) when:
      - vertical_gap <= g * max(h1, h2), AND
      - horizontal ranges overlap OR horizontal_gap <= 1.0 * max(h1, h2).
    """
    flagged: list[dict[str, Any]] = [ln for ln in lines if float(ln["score"]) >= float(t)]
    n = len(flagged)
    if n == 0:
        return []

    boxes = [_extract_bbox(ln) for ln in flagged]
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

    for i in range(n):
        for j in range(i + 1, n):
            if _should_merge(boxes[i], boxes[j], g):
                union(i, j)

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    instances: list[dict[str, Any]] = []
    for idxs in groups.values():
        idxs_sorted = sorted(idxs, key=lambda idx: (boxes[idx][1], boxes[idx][0], int(flagged[idx]["line_id"])))
        comp_lines = [flagged[idx] for idx in idxs_sorted]
        comp_boxes = [boxes[idx] for idx in idxs_sorted]
        merged_bbox = _format_bbox(comp_boxes, comp_lines)
        text_parts = [str(ln.get("text", "")).strip() for ln in comp_lines]
        merged_text = " ".join(part for part in text_parts if part)
        instances.append(
            {
                "instance_id": -1,
                "line_ids": [int(ln["line_id"]) for ln in comp_lines],
                "bbox": merged_bbox,
                "score": max(float(ln["score"]) for ln in comp_lines),
                "text": merged_text,
            }
        )

    instances.sort(key=lambda inst: (inst["bbox"][1], inst["bbox"][0], min(inst["line_ids"])))
    for inst_id, inst in enumerate(instances):
        inst["instance_id"] = inst_id
    return instances


def _df_to_lines_by_image(lines_df: pd.DataFrame) -> dict[Any, list[dict[str, Any]]]:
    if lines_df.empty:
        return {}
    has_bbox_col = "bbox" in lines_df.columns
    by_img: dict[Any, list[dict[str, Any]]] = {}
    for row in lines_df.to_dict(orient="records"):
        img_id = row["image_id"]
        if has_bbox_col and row.get("bbox") is not None:
            bbox = list(row["bbox"])
        else:
            bbox = [
                float(row["bbox_x"]),
                float(row["bbox_y"]),
                float(row["bbox_w"]),
                float(row["bbox_h"]),
            ]
        by_img.setdefault(img_id, []).append(
            {
                "line_id": int(row["line_id"]),
                "text": "" if pd.isna(row.get("text", "")) else str(row.get("text", "")),
                "score": float(row["score"]),
                "bbox": bbox,
            }
        )
    return by_img


def count_per_screenshot(
    lines_df: pd.DataFrame,
    t: float,
    g: float,
    image_ids: Sequence[Any] | None = None,
) -> dict[Any, int]:
    """Return predicted dark-pattern instance count per image_id."""
    if image_ids is not None:
        counts: dict[Any, int] = {img_id: 0 for img_id in image_ids}
    elif not lines_df.empty:
        counts = {img_id: 0 for img_id in lines_df["image_id"].unique()}
    else:
        counts = {}

    by_img = _df_to_lines_by_image(lines_df)
    for img_id, img_lines in by_img.items():
        counts[img_id] = len(merge_flagged_lines(img_lines, t=t, g=g))
    return counts


def _evaluate_grid(
    by_img: dict[Any, list[dict[str, Any]]],
    image_ids: list[Any],
    y_true_counts: list[int],
    y_true_lines: Any,
    scores_lines: Any,
    zero_baseline_mae: float,
    t_values: Sequence[float],
    g_values: Sequence[float],
) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    for t in t_values:
        t_f = float(t)
        lm = line_metrics(y_true_lines, scores_lines, threshold=t_f)
        nm_counts = [
            sum(1 for ln in by_img.get(img_id, ()) if float(ln["score"]) >= t_f)
            for img_id in image_ids
        ]
        nm_mae = float(count_metrics(y_true_counts, nm_counts)["mae"])
        for g in g_values:
            g_f = float(g)
            pred_counts = [
                len(merge_flagged_lines(by_img.get(img_id, ()), t=t_f, g=g_f))
                for img_id in image_ids
            ]
            cm = count_metrics(y_true_counts, pred_counts)
            rows.append(
                {
                    "t": t_f,
                    "g": g_f,
                    "mae": float(cm["mae"]),
                    "rmse": float(cm["rmse"]),
                    "exact_accuracy": float(cm["exact_accuracy"]),
                    "within_one_accuracy": float(cm["within_one_accuracy"]),
                    "line_f1": float(lm["f1"]),
                    "precision": float(lm["precision"]),
                    "recall": float(lm["recall"]),
                    "no_merge_mae": nm_mae,
                    "zero_baseline_mae": zero_baseline_mae,
                }
            )
    return rows


def _select_best_row(grid_df: pd.DataFrame) -> pd.Series:
    # Primary: minimum count MAE; tie-break: higher line F1, then larger t, then g closest to 1.0.
    ranked = grid_df.assign(_g_dist=(grid_df["g"] - 1.0).abs()).sort_values(
        by=["mae", "line_f1", "t", "_g_dist", "g"],
        ascending=[True, False, False, True, True],
    )
    return ranked.iloc[0]


def calibrate_t_g(
    lines_df: pd.DataFrame,
    true_counts: dict[Any, int],
    t_grid: Sequence[float] | None = None,
    g_grid: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Grid-search (t, g) on ContextDP-val minimising count MAE (tie-break F1, larger t)."""
    if not true_counts:
        raise ValueError("true_counts must be non-empty.")
    if lines_df.empty:
        raise ValueError("lines_df must be non-empty.")

    t_values = list(DEFAULT_T_GRID if t_grid is None else t_grid)
    g_values = list(DEFAULT_G_GRID if g_grid is None else g_grid)

    image_ids = list(true_counts.keys())
    y_true_counts = [int(true_counts[k]) for k in image_ids]
    y_true_lines = lines_df["y_true"].to_numpy(dtype=int)
    scores_lines = lines_df["score"].to_numpy(dtype=float)
    zero_baseline_mae = float(count_metrics(y_true_counts, [0] * len(y_true_counts))["mae"])
    by_img = _df_to_lines_by_image(lines_df)

    rows = _evaluate_grid(
        by_img,
        image_ids,
        y_true_counts,
        y_true_lines,
        scores_lines,
        zero_baseline_mae,
        t_values,
        g_values,
    )
    grid_df = pd.DataFrame(rows)
    best = _select_best_row(grid_df)

    extended_used = False
    if t_grid is None and float(best["t"]) >= 0.999 - 1e-12:
        extended_used = True
        ext_rows = _evaluate_grid(
            by_img,
            image_ids,
            y_true_counts,
            y_true_lines,
            scores_lines,
            zero_baseline_mae,
            EXTENDED_T_TAIL,
            g_values,
        )
        grid_df = pd.concat([grid_df, pd.DataFrame(ext_rows)], ignore_index=True)
        best = _select_best_row(grid_df)

    nm_df = (
        grid_df[["t", "no_merge_mae", "line_f1"]]
        .drop_duplicates()
        .sort_values(by=["no_merge_mae", "line_f1", "t"], ascending=[True, False, False])
    )
    best_nm = nm_df.iloc[0]

    return {
        "best_t": float(best["t"]),
        "best_g": float(best["g"]),
        "best_mae": float(best["mae"]),
        "best_f1": float(best["line_f1"]),
        "best_precision": float(best["precision"]),
        "best_recall": float(best["recall"]),
        "zero_baseline_mae": zero_baseline_mae,
        "no_merge_mae": float(best["no_merge_mae"]),
        "best_no_merge_mae": float(best_nm["no_merge_mae"]),
        "best_no_merge_t": float(best_nm["t"]),
        "extended_grid_used": extended_used,
        "grid_results": grid_df,
    }


def calibrate_all_tiers(
    runs: dict[str, Path | str] | None = None,
    out_path: Path | str | None = None,
) -> dict[str, Any]:
    """Calibrate (t, g) on ContextDP-val for each tier's best predictions CSV."""
    run_map = runs if runs is not None else DEFAULT_TIER_RUNS
    _, true_counts = load_contextdp_eval_lines("val")

    tiers_out: dict[str, dict[str, Any]] = {}
    for tier_name, rel_or_abs in run_map.items():
        pred_path = Path(rel_or_abs)
        if not pred_path.is_absolute():
            pred_path = ROOT / pred_path
        df = pd.read_csv(pred_path, encoding="utf-8")
        ctx_val = df[(df["dataset"] == "contextdp") & (df["split"] == "val")].copy()
        res = calibrate_t_g(ctx_val, true_counts)
        tiers_out[tier_name] = {
            "predictions_csv": str(rel_or_abs),
            "run_id": str(ctx_val["run_id"].iloc[0]) if "run_id" in ctx_val.columns and not ctx_val.empty else "",
            "model": str(ctx_val["model"].iloc[0]) if "model" in ctx_val.columns and not ctx_val.empty else "",
            "n_images": len(true_counts),
            "n_lines": len(ctx_val),
            "best_t": res["best_t"],
            "best_g": res["best_g"],
            "best_mae": res["best_mae"],
            "best_f1": res["best_f1"],
            "best_precision": res["best_precision"],
            "best_recall": res["best_recall"],
            "zero_baseline_mae": res["zero_baseline_mae"],
            "no_merge_mae": res["no_merge_mae"],
            "best_no_merge_mae": res["best_no_merge_mae"],
            "best_no_merge_t": res["best_no_merge_t"],
            "extended_grid_used": res["extended_grid_used"],
        }

    summary = {"dataset": "contextdp", "split": "val", "tiers": tiers_out}
    if out_path is not None:
        target = Path(out_path)
        if not target.is_absolute():
            target = ROOT / target
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(f".{target.name}.tmp")
        tmp.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        tmp.replace(target)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate (t, g) on ContextDP-val for DarkLens tiers.")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON path to save calibration summary.")
    args = parser.parse_args()

    summary = calibrate_all_tiers(out_path=args.out)
    print(
        f"{'tier':<8} {'run_id':<34} {'best_t':<10} {'best_g':<6} "
        f"{'best_mae':<8} {'zero_mae':<8} {'nomerge_mae':<11} {'best_f1':<8}"
    )
    for tier, m in summary["tiers"].items():
        print(
            f"{tier:<8} {m['run_id']:<34} {m['best_t']:<10g} {m['best_g']:<6g} "
            f"{m['best_mae']:<8.4f} {m['zero_baseline_mae']:<8.4f} "
            f"{m['no_merge_mae']:<11.4f} {m['best_f1']:<8.4f}"
        )


if __name__ == "__main__":
    main()
