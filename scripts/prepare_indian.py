#!/usr/bin/env python3
"""Run frozen OCR over indian_screens/ (and indian_screens_web/ if present) and report per-app stats."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from darklens.ocr import load_ocr_config, ocr_image  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def atomic_write_text(path: Path, text: str) -> None:
    """Write text to a temporary file and atomically replace the target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Serialize JSON and atomically write it to disk."""
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def collect_indian_targets(
    input_dirs: list[Path],
    out_dir: Path,
) -> list[tuple[Path, Path, str]]:
    """Collect sorted (image_path, json_path, app_name) tuples from existing input directories."""
    targets: list[tuple[Path, Path, str]] = []
    seen_out: set[Path] = set()

    for src_dir in input_dirs:
        if not src_dir.exists():
            continue
        images = sorted(
            p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in images:
            rel = img_path.relative_to(src_dir)
            app = rel.parts[0] if len(rel.parts) > 1 else "_root"
            out_path = out_dir / rel.with_suffix(".json")
            # Disambiguate rare stem collisions across indian_screens and indian_screens_web.
            if out_path in seen_out:
                out_path = out_dir / app / f"{src_dir.name}_{rel.stem}.json"
            seen_out.add(out_path)
            targets.append((img_path, out_path, app))

    return targets


def prepare_indian(
    config_path: Path = REPO_ROOT / "config" / "ocr_frozen.json",
    input_dirs: list[Path] | None = None,
    out_dir: Path = REPO_ROOT / "data" / "interim" / "ocr" / "indian",
    overwrite: bool = False,
    limit: int | None = None,
) -> dict[str, Any]:
    """Cache frozen OCR outputs for Indian screenshots and print per-app summary stats."""
    if not config_path.exists():
        raise FileNotFoundError(f"OCR config not found: {config_path}")
    cfg = load_ocr_config(config_path)

    dirs = (
        input_dirs
        if input_dirs is not None
        else [REPO_ROOT / "indian_screens", REPO_ROOT / "indian_screens_web"]
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = collect_indian_targets(dirs, out_dir)
    if limit is not None:
        targets = targets[:limit]

    t0 = time.perf_counter()
    processed = 0
    skipped = 0
    per_app: dict[str, dict[str, int]] = defaultdict(
        lambda: {"screenshots": 0, "kept_lines": 0, "dropped_non_ascii": 0}
    )

    for img_path, json_path, app in targets:
        if json_path.exists() and not overwrite:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            skipped += 1
        else:
            try:
                rel_label = img_path.relative_to(REPO_ROOT).as_posix()
            except ValueError:
                rel_label = img_path.name
            payload = ocr_image(img_path, cfg, image_label=rel_label)
            atomic_write_json(json_path, payload)
            processed += 1
            if processed % 25 == 0:
                elapsed = time.perf_counter() - t0
                print(
                    f"[prepare_indian] processed={processed} skipped={skipped}/{len(targets)} "
                    f"elapsed={elapsed:.2f}s",
                    flush=True,
                )

        stats = per_app[app]
        stats["screenshots"] += 1
        stats["kept_lines"] += len(payload.get("lines", []))
        stats["dropped_non_ascii"] += int(payload.get("dropped_non_ascii", 0))

    elapsed = time.perf_counter() - t0
    per_app_summary: dict[str, dict[str, float | int]] = {}
    total_screens = 0
    total_kept = 0
    total_dropped = 0

    for app in sorted(per_app):
        st = per_app[app]
        n = st["screenshots"]
        kept = st["kept_lines"]
        dropped = st["dropped_non_ascii"]
        denom = kept + dropped
        lines_per_screen = round(kept / n, 2) if n else 0.0
        drop_share = round(dropped / denom, 4) if denom else 0.0
        per_app_summary[app] = {
            "screenshots": n,
            "kept_lines": kept,
            "dropped_non_ascii": dropped,
            "lines_per_screenshot": lines_per_screen,
            "non_english_drop_share": drop_share,
        }
        total_screens += n
        total_kept += kept
        total_dropped += dropped

    total_denom = total_kept + total_dropped
    overall = {
        "screenshots": total_screens,
        "kept_lines": total_kept,
        "dropped_non_ascii": total_dropped,
        "lines_per_screenshot": round(total_kept / total_screens, 2) if total_screens else 0.0,
        "non_english_drop_share": round(total_dropped / total_denom, 4) if total_denom else 0.0,
        "processed": processed,
        "skipped": skipped,
        "elapsed_s": round(elapsed, 3),
    }

    summary = {"overall": overall, "per_app": per_app_summary}
    atomic_write_json(out_dir / "DONE", summary)

    print(
        f"[prepare_indian] screenshots={total_screens} processed={processed} "
        f"skipped={skipped} elapsed={elapsed:.2f}s"
    )
    if not per_app_summary:
        print("[prepare_indian] No screenshots found in input directories.")
        return summary

    print(
        f"{'App':<22} {'Screens':>8} {'Lines':>8} {'Lines/Scr':>10} "
        f"{'Dropped':>8} {'NonEngShare':>12}"
    )
    for app, row in per_app_summary.items():
        print(
            f"{app:<22} {row['screenshots']:>8d} {row['kept_lines']:>8d} "
            f"{row['lines_per_screenshot']:>10.2f} {row['dropped_non_ascii']:>8d} "
            f"{row['non_english_drop_share']:>11.2%}"
        )
    print(
        f"{'TOTAL':<22} {overall['screenshots']:>8d} {overall['kept_lines']:>8d} "
        f"{overall['lines_per_screenshot']:>10.2f} {overall['dropped_non_ascii']:>8d} "
        f"{overall['non_english_drop_share']:>11.2%}"
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run frozen OCR over indian_screens/ and indian_screens_web/ and print per-app stats."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "ocr_frozen.json",
        help="Path to frozen OCR config JSON (default: config/ocr_frozen.json).",
    )
    parser.add_argument(
        "--input-dirs",
        type=Path,
        nargs="+",
        default=None,
        help="Optional input image directories (default: indian_screens/ and indian_screens_web/).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "data" / "interim" / "ocr" / "indian",
        help="Output directory for cached OCR JSONs (default: data/interim/ocr/indian).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run OCR even if cached JSON already exists.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of screenshots to process.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    prepare_indian(
        config_path=args.config,
        input_dirs=args.input_dirs,
        out_dir=args.out_dir,
        overwrite=args.overwrite,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
