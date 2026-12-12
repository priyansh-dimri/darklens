#!/usr/bin/env python3
"""Restartable OCR caching CLI for ContextDP and Indian screenshot datasets."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from darklens.ocr import load_ocr_config, ocr_image  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def atomic_write_text(path: Path, text: str) -> None:
    """Write text to a temporary file and atomically replace target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def atomic_write_json(path: Path, payload: dict) -> None:
    """Serialize JSON and atomically write to disk."""
    atomic_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def collect_image_targets(
    dataset: str,
    out_dir: Path,
    input_dir: Path | None = None,
) -> list[tuple[Path, Path]]:
    """Return sorted list of (image_path, output_json_path) pairs for a dataset."""
    targets: list[tuple[Path, Path]] = []

    if dataset == "contextdp":
        src_dir = input_dir or (REPO_ROOT / "data" / "raw" / "contextdp" / "web")
        if not src_dir.exists():
            raise FileNotFoundError(f"ContextDP image directory not found: {src_dir}")
        images = sorted(
            p for p in src_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in images:
            targets.append((img_path, out_dir / f"{img_path.stem}.json"))
        return targets

    if dataset == "indian":
        src_dirs = (
            [input_dir]
            if input_dir is not None
            else [REPO_ROOT / "indian_screens", REPO_ROOT / "indian_screens_web"]
        )
        found_any_dir = False
        for src_dir in src_dirs:
            if not src_dir.exists():
                continue
            found_any_dir = True
            images = sorted(
                p
                for p in src_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            for img_path in images:
                rel = img_path.relative_to(src_dir)
                out_path = out_dir / rel.with_suffix(".json")
                targets.append((img_path, out_path))
        if not found_any_dir:
            raise FileNotFoundError("No Indian screenshot directory found (indian_screens/).")
        return targets

    raise ValueError(f"Unsupported dataset: {dataset!r}")


def run_cache(
    dataset: str,
    config_path: Path,
    out_dir: Path | None = None,
    input_dir: Path | None = None,
    overwrite: bool = False,
    limit: int | None = None,
) -> dict[str, float | int]:
    """Run restartable OCR caching and return summary timing statistics."""
    if not config_path.exists():
        raise FileNotFoundError(f"OCR config not found: {config_path}")
    cfg = load_ocr_config(config_path)

    target_out_dir = out_dir or (REPO_ROOT / "data" / "interim" / "ocr" / dataset)
    target_out_dir.mkdir(parents=True, exist_ok=True)
    targets = collect_image_targets(dataset, target_out_dir, input_dir=input_dir)
    if limit is not None:
        targets = targets[:limit]

    total = len(targets)
    skipped = 0
    processed = 0
    t0 = time.perf_counter()

    for img_path, json_path in targets:
        if json_path.exists() and not overwrite:
            skipped += 1
            continue

        try:
            rel_label = img_path.relative_to(REPO_ROOT).as_posix()
        except ValueError:
            rel_label = img_path.name

        result = ocr_image(img_path, cfg, image_label=rel_label)
        atomic_write_json(json_path, result)
        processed += 1

        if processed % 25 == 0:
            elapsed = time.perf_counter() - t0
            print(
                f"[ocr_cache] dataset={dataset} processed={processed} skipped={skipped}/{total} "
                f"elapsed={elapsed:.2f}s ({elapsed / processed:.3f}s/img)",
                flush=True,
            )

    elapsed = time.perf_counter() - t0
    sec_per_image = (elapsed / processed) if processed > 0 else 0.0
    summary = {
        "dataset": dataset,
        "total": total,
        "processed": processed,
        "skipped": skipped,
        "elapsed_s": round(elapsed, 3),
        "sec_per_image": round(sec_per_image, 4),
    }
    atomic_write_text(target_out_dir / "DONE", json.dumps(summary, indent=2) + "\n")
    print(
        f"[ocr_cache] DONE dataset={dataset} total={total} processed={processed} "
        f"skipped={skipped} elapsed={elapsed:.2f}s sec_per_image={sec_per_image:.3f}s",
        flush=True,
    )
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Restartable OCR cache generator for DarkLens.")
    parser.add_argument(
        "--dataset",
        required=True,
        choices=["contextdp", "indian"],
        help="Dataset to OCR and cache.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "config" / "ocr_frozen.json",
        help="Path to frozen OCR config JSON (default: config/ocr_frozen.json).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional output directory override.",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=None,
        help="Optional input image directory override.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run OCR even if output JSON already exists.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of images to process.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_cache(
        dataset=args.dataset,
        config_path=args.config,
        out_dir=args.out_dir,
        input_dir=args.input_dir,
        overwrite=args.overwrite,
        limit=args.limit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
