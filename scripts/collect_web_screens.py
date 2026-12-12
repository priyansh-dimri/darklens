#!/usr/bin/env python3
"""Collect public mobile-width (390x844) web screenshots into indian_screens_web/."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_ROOT = REPO_ROOT / "indian_screens_web"
HUMAN_SCREENS_DIR = REPO_ROOT / "indian_screens"
MANIFEST_PATH = OUT_ROOT / "collection_manifest.json"
CHROME_EXECUTABLE = "/usr/bin/google-chrome"

MOBILE_VIEWPORT = {"width": 390, "height": 844}
DEVICE_SCALE_FACTOR = 2
MOBILE_USER_AGENT = (
    "Mozilla/5.0 (Linux; Android 13; Pixel 7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36"
)

PAUSE_BETWEEN_LOADS_S = 10.0
DEFAULT_MAX_RUNTIME_S = 18 * 60.0  # Stay safely within the 20-minute cap.
MAX_URLS_PER_SERVICE = 3
PAGE_TIMEOUT_MS = 25000
RENDER_WAIT_MS = 3000

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

SERVICES: dict[str, list[str]] = {
    "amazon_in": [
        "https://www.amazon.in",
        "https://www.amazon.in/gp/goldbox",
        "https://www.amazon.in/gp/bestsellers",
    ],
    "zepto": ["https://www.zeptonow.com"],
    "swiggy": [
        "https://www.swiggy.com",
        "https://www.swiggy.com/instamart",
    ],
    "zomato": ["https://www.zomato.com"],
    "blinkit": ["https://blinkit.com"],
    "eatclub": ["https://eatclub.in"],
    "eatsure": ["https://www.eatsure.com"],
    "flipkart": [
        "https://www.flipkart.com",
        "https://www.flipkart.com/offers-store",
    ],
    "myntra": ["https://www.myntra.com"],
    "nykaa": ["https://www.nykaa.com"],
    "makemytrip": ["https://www.makemytrip.com"],
    "redbus": ["https://www.redbus.in"],
    "bookmyshow": ["https://in.bookmyshow.com"],
}

BLOCK_TITLE_PATTERNS = (
    "captcha",
    "attention required",
    "just a moment",
    "access denied",
    "request blocked",
    "pardon our interruption",
    "robot check",
    "verify you are human",
    "human verification",
    "security check",
    "blocked",
    "403 forbidden",
    "404 not found",
)

BLOCK_BODY_PATTERNS = (
    "enter the characters you see below",
    "type the characters you see",
    "verify you are human",
    "are you a robot",
    "not a robot",
    "cloudflare",
    "cf-browser-verification",
    "checking your browser before accessing",
    "enable javascript and cookies to continue",
    "pardon our interruption",
    "unusual traffic from your computer",
    "automated access to",
    "you have been blocked",
    "sorry, you have been blocked",
    "access to this page has been denied",
    "was denied",
    "http error 403",
    "don't have authorization to view this page",
    "click the button below to continue shopping",
    "perimeterx",
    "datadome",
)

DISALLOWED_LINK_RE = re.compile(
    r"(login|signin|sign-in|signup|sign-up|register|auth|account|profile|"
    r"cart|basket|checkout|payment|orders|wishlist|privacy|terms|policy|"
    r"career|about-us|contact|help|support|faq|blog|investor|press|legal|"
    r"download|app-store|play\.google)",
    re.IGNORECASE,
)

PREFERRED_LINK_RE = re.compile(
    r"(offer|deal|sale|bestseller|category|collection|store|menu|grocery|"
    r"fashion|beauty|food|dining|restaurant|movie|event|bus|flight|hotel|"
    r"goldbox|instamart|fresh|super|trending|top)",
    re.IGNORECASE,
)


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON with UTF-8 encoding."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def url_to_slug(url: str) -> str:
    """Create a filesystem-safe slug for a URL."""
    parsed = urllib.parse.urlparse(url)
    path = parsed.path.strip("/")
    if not path:
        return "home"
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", path).strip("_").lower()
    return (slug[:48] or "page")


def count_human_screens(human_dir: Path = HUMAN_SCREENS_DIR) -> dict[str, int]:
    """Read-only inspection of human screenshots in indian_screens/."""
    if not human_dir.exists():
        return {"total": 0}
    counts: dict[str, int] = {"total": 0}
    for path in sorted(human_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            rel = path.relative_to(human_dir)
            app = rel.parts[0] if len(rel.parts) > 1 else "_root"
            counts[app] = counts.get(app, 0) + 1
            counts["total"] += 1
    return counts


class RobotsCache:
    """Fetch and cache robots.txt per origin using urllib.robotparser."""

    def __init__(self, user_agent: str, timeout_s: float = 10.0) -> None:
        self.user_agent = user_agent
        self.timeout_s = timeout_s
        self._cache: dict[str, tuple[urllib.robotparser.RobotFileParser | None, str]] = {}

    def can_fetch(self, url: str) -> tuple[bool, str]:
        """Return (allowed, note) for URL according to robots.txt."""
        parsed = urllib.parse.urlparse(url)
        origin = f"{parsed.scheme}://{parsed.netloc}"
        if origin not in self._cache:
            self._cache[origin] = self._load_robots(origin)

        rp, status_note = self._cache[origin]
        if rp is None:
            return False, status_note
        allowed_star = rp.can_fetch("*", url)
        allowed_ua = rp.can_fetch(self.user_agent, url)
        if not (allowed_star and allowed_ua):
            return False, f"disallowed by robots.txt ({status_note})"
        return True, status_note

    def _load_robots(self, origin: str) -> tuple[urllib.robotparser.RobotFileParser | None, str]:
        robots_url = f"{origin}/robots.txt"
        rp = urllib.robotparser.RobotFileParser()
        rp.set_url(robots_url)
        req = urllib.request.Request(robots_url, headers={"User-Agent": self.user_agent})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                status = getattr(resp, "status", 200)
                raw = resp.read().decode("utf-8", errors="replace")
                if status in (401, 403):
                    return None, f"robots.txt HTTP {status}"
                rp.parse(raw.splitlines())
                return rp, f"robots.txt HTTP {status}"
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                rp.allow_all = True
                return rp, "robots.txt HTTP 404 (allow_all)"
            return None, f"robots.txt HTTP {exc.code}"
        except Exception as exc:  # noqa: BLE001
            return None, f"robots.txt fetch error: {type(exc).__name__}: {exc}"


def is_valid_nonblank_png(path: Path) -> bool:
    """Verify file exists, is a valid PNG, and is not a uniform/blank image."""
    if not path.exists() or path.stat().st_size < 1024:
        return False
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb, dtype=np.float32)
            if arr.shape[0] < 100 or arr.shape[1] < 100:
                return False
            if float(arr.std()) < 2.0:
                return False
        return True
    except Exception:  # noqa: BLE001
        return False


def detect_block_or_empty(status: int | None, title: str, body_text: str) -> str | None:
    """Return block/error reason if response or page text looks blocked or empty."""
    if status is None:
        return "no HTTP response"
    if status >= 400:
        return f"HTTP {status}"

    title_l = title.strip().lower()
    body_l = body_text.strip().lower()

    for pat in BLOCK_TITLE_PATTERNS:
        if pat in title_l:
            return f"blocked title ({pat})"

    for pat in BLOCK_BODY_PATTERNS:
        if pat in body_l:
            return f"blocked content ({pat})"

    # Catch short interstitial pages mentioning captcha/cloudflare without false positives on huge pages.
    if len(body_l) < 1500 and ("captcha" in body_l or "robot" in body_l or "bot check" in body_l):
        return "short challenge/captcha page"

    if len(re.sub(r"\s+", "", body_text)) < 20:
        return "empty page body"

    return None


def _base_domain(netloc: str) -> str:
    host = netloc.split(":")[0].lower()
    parts = host.split(".")
    if len(parts) >= 2:
        return ".".join(parts[-2:])
    return host


def discover_public_links(page: Any, current_url: str, existing_urls: list[str], limit: int) -> list[str]:
    """Extract up to `limit` clean public same-domain non-login links from loaded page."""
    if limit <= 0:
        return []
    try:
        hrefs: list[dict[str, str]] = page.evaluate(
            """() => Array.from(document.querySelectorAll('a[href]')).slice(0, 250).map(a => ({
                href: a.href || '',
                text: (a.innerText || '').trim().slice(0, 80)
            }))"""
        )
    except Exception:  # noqa: BLE001
        return []

    cur_parsed = urllib.parse.urlparse(current_url)
    cur_domain = _base_domain(cur_parsed.netloc)
    seen = {u.rstrip("/") for u in existing_urls}
    preferred: list[str] = []
    fallback: list[str] = []

    for item in hrefs:
        raw_href = item.get("href", "").strip()
        if not raw_href:
            continue
        parsed = urllib.parse.urlparse(raw_href)
        if parsed.scheme not in ("http", "https"):
            continue
        if _base_domain(parsed.netloc) != cur_domain:
            continue
        if not parsed.path or parsed.path == "/":
            continue
        if len(parsed.path) > 90:
            continue
        if parsed.path.lower().endswith((".jpg", ".jpeg", ".png", ".svg", ".pdf", ".xml", ".json")):
            continue

        clean_url = urllib.parse.urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", "", ""))
        if clean_url.rstrip("/") in seen:
            continue
        if DISALLOWED_LINK_RE.search(clean_url) or DISALLOWED_LINK_RE.search(item.get("text", "")):
            continue

        seen.add(clean_url.rstrip("/"))
        if PREFERRED_LINK_RE.search(clean_url) or PREFERRED_LINK_RE.search(item.get("text", "")):
            preferred.append(clean_url)
        else:
            fallback.append(clean_url)

    return (preferred + fallback)[:limit]


def load_manifest() -> dict[str, Any]:
    """Load existing manifest if present, or initialize a new one."""
    if MANIFEST_PATH.exists():
        try:
            data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "services" in data:
                return data
        except Exception:  # noqa: BLE001
            pass
    return {"services": {}, "human_screens": {}, "runs": []}


def _service_already_done(svc_entry: dict[str, Any], svc_dir: Path, force: bool) -> bool:
    if force or not svc_entry:
        return False
    status = svc_entry.get("status")
    if status in {"blocked", "robots_blocked", "partial_blocked"}:
        return True
    if status == "done":
        saved = svc_entry.get("saved_files", [])
        if saved and all((REPO_ROOT / rel).exists() for rel in saved):
            return True
    if svc_dir.exists() and any(svc_dir.glob("*.png")) and status in {"done", "partial"}:
        saved = svc_entry.get("saved_files", [])
        if len(saved) >= MAX_URLS_PER_SERVICE:
            return True
    return False


def run_collection(max_runtime_s: float = DEFAULT_MAX_RUNTIME_S, force: bool = False) -> dict[str, Any]:
    """Execute restartable, robots-respecting mobile-web screenshot collection."""
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    manifest["human_screens"] = count_human_screens()

    start_ts = time.monotonic()
    robots = RobotsCache(MOBILE_USER_AGENT)
    last_load_ts: float | None = None
    stopped_reason: str | None = None

    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=CHROME_EXECUTABLE,
            headless=True,
            args=["--no-sandbox", "--disable-dev-shm-usage"],
        )
        context = browser.new_context(
            viewport=MOBILE_VIEWPORT,
            device_scale_factor=DEVICE_SCALE_FACTOR,
            is_mobile=True,
            has_touch=True,
            user_agent=MOBILE_USER_AGENT,
            locale="en-IN",
        )
        page = context.new_page()

        try:
            for service, seed_urls in SERVICES.items():
                if (REPO_ROOT / "STOP").exists():
                    stopped_reason = "STOP file detected"
                    break
                if time.monotonic() - start_ts >= max_runtime_s:
                    stopped_reason = f"time-box reached ({max_runtime_s:.0f}s)"
                    break

                svc_dir = OUT_ROOT / service
                svc_dir.mkdir(parents=True, exist_ok=True)
                svc_entry = manifest["services"].get(service, {})
                if _service_already_done(svc_entry, svc_dir, force):
                    print(f"[skip] {service}: already recorded ({svc_entry.get('status')})", flush=True)
                    continue

                saved_files: list[str] = [] if force else [
                    f for f in svc_entry.get("saved_files", []) if (REPO_ROOT / f).exists()
                ]
                captured_urls: list[str] = [] if force else list(svc_entry.get("captured_urls", []))
                robots_skipped: list[dict[str, str]] = [] if force else list(svc_entry.get("robots_skipped", []))
                blocked_reason: str | None = None
                queue = [u for u in seed_urls if u not in captured_urls]
                idx_counter = len(saved_files)

                while queue and len(saved_files) < MAX_URLS_PER_SERVICE:
                    if (REPO_ROOT / "STOP").exists():
                        stopped_reason = "STOP file detected"
                        break
                    if time.monotonic() - start_ts >= max_runtime_s:
                        stopped_reason = f"time-box reached ({max_runtime_s:.0f}s)"
                        break

                    url = queue.pop(0)
                    allowed, robots_note = robots.can_fetch(url)
                    if not allowed:
                        print(f"[robots-skip] {service}: {url} -> {robots_note}", flush=True)
                        robots_skipped.append({"url": url, "reason": robots_note})
                        continue

                    if last_load_ts is not None:
                        elapsed_since = time.monotonic() - last_load_ts
                        if elapsed_since < PAUSE_BETWEEN_LOADS_S:
                            sleep_s = PAUSE_BETWEEN_LOADS_S - elapsed_since
                            time.sleep(sleep_s)

                    if time.monotonic() - start_ts >= max_runtime_s:
                        stopped_reason = f"time-box reached ({max_runtime_s:.0f}s)"
                        break

                    idx_counter += 1
                    slug = url_to_slug(url)
                    out_path = svc_dir / f"{idx_counter:02d}_{slug}.png"
                    tmp_path = svc_dir / f"{idx_counter:02d}_{slug}.tmp.png"

                    if out_path.exists() and not force and is_valid_nonblank_png(out_path):
                        rel = out_path.relative_to(REPO_ROOT).as_posix()
                        if rel not in saved_files:
                            saved_files.append(rel)
                        if url not in captured_urls:
                            captured_urls.append(url)
                        print(f"[exists] {service}: {rel}", flush=True)
                        continue

                    print(f"[load] {service}: {url}", flush=True)
                    last_load_ts = time.monotonic()
                    try:
                        resp = page.goto(url, wait_until="domcontentloaded", timeout=PAGE_TIMEOUT_MS)
                        status = resp.status if resp is not None else None
                        page.wait_for_timeout(RENDER_WAIT_MS)
                        title = page.title()
                        body_text = page.inner_text("body")[:6000]
                    except PlaywrightTimeoutError as exc:
                        blocked_reason = f"timeout on {url}: {exc}"
                        print(f"[stop-site] {service}: {blocked_reason}", flush=True)
                        break
                    except Exception as exc:  # noqa: BLE001
                        blocked_reason = f"navigation error on {url}: {type(exc).__name__}: {exc}"
                        print(f"[stop-site] {service}: {blocked_reason}", flush=True)
                        break

                    reason = detect_block_or_empty(status, title, body_text)
                    if reason is not None:
                        blocked_reason = f"{url}: {reason} (title={title[:60]!r})"
                        print(f"[blocked] {service}: {blocked_reason}", flush=True)
                        if tmp_path.exists():
                            tmp_path.unlink()
                        break

                    page.screenshot(path=str(tmp_path), full_page=False)
                    if not is_valid_nonblank_png(tmp_path):
                        if tmp_path.exists():
                            tmp_path.unlink()
                        blocked_reason = f"{url}: blank or invalid screenshot"
                        print(f"[blocked] {service}: {blocked_reason}", flush=True)
                        break

                    os.replace(tmp_path, out_path)
                    rel = out_path.relative_to(REPO_ROOT).as_posix()
                    saved_files.append(rel)
                    captured_urls.append(url)
                    print(f"[saved] {service}: {rel} (HTTP {status}, title={title[:50]!r})", flush=True)

                    # Discover up to remaining slots from homepage if service started with <3 URLs.
                    remaining_slots = MAX_URLS_PER_SERVICE - (len(saved_files) + len(queue))
                    if len(captured_urls) == 1 and remaining_slots > 0:
                        extra = discover_public_links(
                            page,
                            page.url or url,
                            captured_urls + queue,
                            limit=remaining_slots,
                        )
                        if extra:
                            print(f"[discover] {service}: queued {len(extra)} public links: {extra}", flush=True)
                            queue.extend(extra)

                if stopped_reason:
                    svc_status = "partial" if saved_files else "interrupted"
                elif blocked_reason and not saved_files:
                    svc_status = "blocked"
                elif blocked_reason and saved_files:
                    svc_status = "partial_blocked"
                elif not saved_files and robots_skipped:
                    svc_status = "robots_blocked"
                else:
                    svc_status = "done"

                manifest["services"][service] = {
                    "status": svc_status,
                    "saved_files": saved_files,
                    "captured_urls": captured_urls,
                    "robots_skipped": robots_skipped,
                    "blocked_reason": blocked_reason,
                }
                atomic_write_json(MANIFEST_PATH, manifest)

                if stopped_reason:
                    break
        finally:
            context.close()
            browser.close()

    total_saved = sum(len(v.get("saved_files", [])) for v in manifest["services"].values())
    manifest["runs"].append(
        {
            "elapsed_s": round(time.monotonic() - start_ts, 2),
            "total_saved": total_saved,
            "stopped_reason": stopped_reason,
        }
    )
    atomic_write_json(MANIFEST_PATH, manifest)
    print(
        f"[done] total_saved={total_saved} elapsed={time.monotonic() - start_ts:.1f}s "
        f"stopped_reason={stopped_reason}",
        flush=True,
    )
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect public mobile web screenshots into indian_screens_web/.")
    parser.add_argument(
        "--max-runtime-s",
        type=float,
        default=DEFAULT_MAX_RUNTIME_S,
        help="Maximum runtime in seconds (default: 1080s = 18m).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run even for services already recorded in collection_manifest.json.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_collection(max_runtime_s=args.max_runtime_s, force=args.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
