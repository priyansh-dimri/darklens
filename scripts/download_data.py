#!/usr/bin/env python3
"""Restartable dataset downloader and verifier for DarkLens (D1 and D2)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tarfile
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
SPLITS_CONFIG = ROOT / "config" / "splits.json"
D1_PATH = ROOT / "data" / "raw" / "d1" / "dataset.tsv"
CTX_DIR = ROOT / "data" / "raw" / "contextdp"
CTX_ARCHIVE = CTX_DIR / "AidUI-Evaluation-Dataset.tar.gz"
CTX_DONE = CTX_DIR / ".extracted.DONE"
MANIFEST_PATH = ROOT / "data" / "raw" / "MANIFEST.json"

CHUNK_SIZE = 1024 * 256
USER_AGENT = "DarkLens-Downloader/0.1 (Python urllib)"


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str | None = None, resume: bool = True) -> None:
    """Download a URL to dest atomically using a .part file with optional HTTP Range resume."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if expected_sha256 is None:
            print(f"[skip] {dest.relative_to(ROOT)} already exists ({dest.stat().st_size} bytes)")
            return
        actual = sha256_file(dest)
        if actual == expected_sha256:
            print(f"[skip] {dest.relative_to(ROOT)} already exists and sha256 verified")
            return
        print(f"[warn] {dest.relative_to(ROOT)} sha256 mismatch ({actual}); re-downloading")
        dest.unlink()

    part = dest.with_suffix(dest.suffix + ".part")
    existing_bytes = part.stat().st_size if (resume and part.exists()) else 0

    headers = {"User-Agent": USER_AGENT}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"
        print(f"[resume] {url} from byte {existing_bytes}")
    else:
        print(f"[download] {url} -> {dest.relative_to(ROOT)}")

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            status = getattr(resp, "status", 200)
            if existing_bytes > 0 and status == 200:
                # Server ignored Range; restart from byte 0
                existing_bytes = 0
                mode = "wb"
            elif existing_bytes > 0 and status == 206:
                mode = "ab"
            else:
                mode = "wb"

            total_hdr = resp.headers.get("Content-Length")
            total_bytes = int(total_hdr) + existing_bytes if (total_hdr and total_hdr.isdigit()) else None

            downloaded = existing_bytes
            with part.open(mode) as out:
                while chunk := resp.read(CHUNK_SIZE):
                    out.write(chunk)
                    downloaded += len(chunk)
            if total_bytes is not None:
                print(f"[done] {dest.name}: {downloaded}/{total_bytes} bytes")
            else:
                print(f"[done] {dest.name}: {downloaded} bytes")
    except urllib.error.HTTPError as e:
        if e.code == 416 and part.exists() and expected_sha256:
            # Possibly already fully downloaded in .part
            if sha256_file(part) == expected_sha256:
                os.replace(part, dest)
                return
        raise

    if expected_sha256 is not None:
        actual = sha256_file(part)
        if actual != expected_sha256:
            raise RuntimeError(
                f"SHA-256 mismatch for {dest.name}: expected {expected_sha256}, got {actual}. "
                "Stopping per standing rules."
            )

    os.replace(part, dest)


def _count_images(folder: Path) -> int:
    if not folder.exists():
        return 0
    return sum(
        1
        for p in folder.rglob("*")
        if p.is_file()
        and not p.name.startswith("._")
        and p.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )


def extract_contextdp(archive: Path, dest_dir: Path) -> dict[str, int]:
    """Extract evaluation_dataset/web and evaluation_dataset/mobile into dest_dir stripping first component."""
    if CTX_DONE.exists() and (dest_dir / "web").exists() and (dest_dir / "mobile").exists():
        web_imgs = _count_images(dest_dir / "web")
        mobile_imgs = _count_images(dest_dir / "mobile")
        if web_imgs == 162:
            print(f"[skip] ContextDP already extracted (web images={web_imgs}, mobile images={mobile_imgs})")
            return {"web_images": web_imgs, "mobile_images": mobile_imgs}

    print(f"[extract] {archive.relative_to(ROOT)} -> {dest_dir.relative_to(ROOT)}")
    allowed_prefixes = ("evaluation_dataset/web/", "evaluation_dataset/mobile/")
    extracted_files = 0

    with tarfile.open(archive, "r:gz") as tf:
        for member in tf.getmembers():
            posix = PurePosixPath(member.name)
            if posix.is_absolute() or ".." in posix.parts:
                raise RuntimeError(f"Unsafe tar member path: {member.name}")
            if posix.name.startswith("._") or posix.name == ".DS_Store":
                continue
            norm_name = "/".join(posix.parts)
            if not (
                norm_name in ("evaluation_dataset/web", "evaluation_dataset/mobile")
                or norm_name.startswith(allowed_prefixes)
            ):
                continue

            # Strip first component ("evaluation_dataset")
            rel_parts = posix.parts[1:]
            if not rel_parts:
                continue
            target_path = dest_dir.joinpath(*rel_parts)

            if member.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target_path.parent.mkdir(parents=True, exist_ok=True)
                tmp_path = target_path.with_name(target_path.name + ".tmp")
                src = tf.extractfile(member)
                if src is None:
                    continue
                with src, tmp_path.open("wb") as out:
                    while chunk := src.read(CHUNK_SIZE):
                        out.write(chunk)
                os.replace(tmp_path, target_path)
                extracted_files += 1

    # Remove any leftover AppleDouble / .DS_Store files from earlier runs
    for junk in dest_dir.rglob("*"):
        if junk.is_file() and (junk.name.startswith("._") or junk.name == ".DS_Store"):
            junk.unlink()

    web_imgs = _count_images(dest_dir / "web")
    mobile_imgs = _count_images(dest_dir / "mobile")
    if web_imgs == 0:
        raise RuntimeError("Extraction completed but no images found in data/raw/contextdp/web/")

    CTX_DONE.write_text(
        f"extracted_files={extracted_files}\nweb_images={web_imgs}\nmobile_images={mobile_imgs}\n",
        encoding="utf-8",
    )
    print(f"[done] extracted {extracted_files} files (web images={web_imgs}, mobile images={mobile_imgs})")
    return {"web_images": web_imgs, "mobile_images": mobile_imgs}


def write_manifest(cfg: dict, extract_stats: dict[str, int]) -> None:
    """Write data/raw/MANIFEST.json atomically."""
    d1_sha = sha256_file(D1_PATH)
    ctx_archive_sha = sha256_file(CTX_ARCHIVE)
    expected_sha = cfg["contextdp"]["sha256"]
    if ctx_archive_sha != expected_sha:
        raise RuntimeError(f"ContextDP sha256 verification failed: {ctx_archive_sha} != {expected_sha}")

    bbox_path = CTX_DIR / "web" / "bounding-boxes.json"
    bbox_sha = sha256_file(bbox_path) if bbox_path.exists() else None

    manifest = {
        "contextdp_sha256": ctx_archive_sha,
        "d1": {
            "path": str(D1_PATH.relative_to(ROOT)),
            "url": cfg["d1"]["url"],
            "sha256": d1_sha,
            "bytes": D1_PATH.stat().st_size,
        },
        "contextdp": {
            "archive_path": str(CTX_ARCHIVE.relative_to(ROOT)),
            "url": cfg["contextdp"]["url"],
            "sha256": ctx_archive_sha,
            "bytes": CTX_ARCHIVE.stat().st_size,
            "web_bounding_boxes_sha256": bbox_sha,
            "web_images": extract_stats["web_images"],
            "mobile_images": extract_stats["mobile_images"],
        },
    }
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, MANIFEST_PATH)
    print(f"[manifest] wrote {MANIFEST_PATH.relative_to(ROOT)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify D1 and D2 datasets")
    parser.add_argument("--config", type=Path, default=SPLITS_CONFIG)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    download_file(cfg["d1"]["url"], D1_PATH, expected_sha256=None, resume=False)
    download_file(
        cfg["contextdp"]["url"],
        CTX_ARCHIVE,
        expected_sha256=cfg["contextdp"]["sha256"],
        resume=True,
    )
    stats = extract_contextdp(CTX_ARCHIVE, CTX_DIR)
    write_manifest(cfg, stats)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
