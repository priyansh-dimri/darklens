"""Offline Python stdlib HTTP server for DarkLens human screenshot labelling."""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import threading
import webbrowser
from dataclasses import dataclass
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGES_DIR = REPO_ROOT / "indian_screens"
DEFAULT_OCR_DIR = REPO_ROOT / "data" / "interim" / "ocr" / "indian"
DEFAULT_OCR_CONFIG = REPO_ROOT / "config" / "ocr_frozen.json"
DEFAULT_SCHEMA_PATH = REPO_ROOT / "config" / "label_schema.json"
DEFAULT_CODEBOOK_PATH = REPO_ROOT / "config" / "codebook.md"
DEFAULT_HTML_PATH = REPO_ROOT / "labeling" / "index.html"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VALID_LABELLER_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write JSON payload to disk using a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def resolve_labels_root(labeller: str, labels_dir: Path | None = None) -> Path:
    """Resolve output directory for labels based on labeller name."""
    if not VALID_LABELLER_RE.match(labeller):
        raise ValueError(f"Invalid labeller name {labeller!r}; use only letters, digits, '_' or '-'.")
    if labels_dir is not None:
        return labels_dir
    if labeller == "default":
        return REPO_ROOT / "labeling" / "labels"
    return REPO_ROOT / "labeling" / f"labels_{labeller}"


def load_label_schema(schema_path: Path = DEFAULT_SCHEMA_PATH) -> dict[str, Any]:
    """Load label schema JSON (categories and screen_types)."""
    return json.loads(schema_path.read_text(encoding="utf-8"))


def is_record_labelled(record: dict[str, Any] | None) -> bool:
    """Return True if a label record represents a completed annotation."""
    if not record:
        return False
    return bool(record.get("no_dp_confirmed", False)) or len(record.get("instances", [])) > 0


def empty_label_record(image_id: str, labeller: str) -> dict[str, Any]:
    """Create a blank label record matching the canonical schema."""
    return {
        "image": image_id,
        "labeller": labeller,
        "screen_type": "",
        "no_dp_confirmed": False,
        "instances": [],
    }


def validate_label_payload(
    raw: dict[str, Any],
    image_id: str,
    labeller: str,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Validate and normalize a label JSON payload to the canonical DarkLens schema."""
    categories = set(schema.get("categories", []))
    screen_types = set(schema.get("screen_types", []))

    screen_type = str(raw.get("screen_type", "") or "").strip()
    if screen_type and screen_type not in screen_types:
        raise ValueError(f"Invalid screen_type {screen_type!r}; expected one of {sorted(screen_types)}")

    no_dp_confirmed = bool(raw.get("no_dp_confirmed", False))
    raw_instances = raw.get("instances", [])
    if not isinstance(raw_instances, list):
        raise ValueError("'instances' must be a list")

    instances: list[dict[str, Any]] = []
    for idx, inst in enumerate(raw_instances, start=1):
        if not isinstance(inst, dict):
            raise ValueError(f"Instance at index {idx - 1} must be an object")

        category = str(inst.get("category", "")).strip()
        if category not in categories:
            raise ValueError(f"Invalid category {category!r}; expected one of {sorted(categories)}")

        raw_id = inst.get("instance_id", idx)
        try:
            instance_id = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid instance_id {raw_id!r}") from exc

        raw_line_ids = inst.get("line_ids", [])
        if not isinstance(raw_line_ids, list):
            raise ValueError("'line_ids' must be a list")
        line_ids = sorted({int(lid) for lid in raw_line_ids})

        raw_extra_boxes = inst.get("extra_boxes", [])
        if not isinstance(raw_extra_boxes, list):
            raise ValueError("'extra_boxes' must be a list")
        extra_boxes: list[dict[str, Any]] = []
        for eb in raw_extra_boxes:
            if not isinstance(eb, dict):
                raise ValueError("Each extra_box must be an object")
            bbox = eb.get("bbox")
            if not isinstance(bbox, list) or len(bbox) != 4:
                raise ValueError("extra_box 'bbox' must be [x, y, w, h]")
            norm_bbox = [int(round(float(v))) for v in bbox]
            if norm_bbox[2] <= 0 or norm_bbox[3] <= 0:
                raise ValueError("extra_box width and height must be positive")
            text = str(eb.get("text", "")).strip()
            extra_boxes.append({"bbox": norm_bbox, "text": text})

        if not line_ids and not extra_boxes:
            raise ValueError("Each instance must reference at least one OCR line_id or extra_box")

        instances.append(
            {
                "instance_id": instance_id,
                "category": category,
                "uncertain": bool(inst.get("uncertain", False)),
                "line_ids": line_ids,
                "extra_boxes": extra_boxes,
                "note": str(inst.get("note", "") or ""),
            }
        )

    if no_dp_confirmed and instances:
        raise ValueError("no_dp_confirmed cannot be true when instances are present")

    return {
        "image": image_id,
        "labeller": labeller,
        "screen_type": screen_type,
        "no_dp_confirmed": no_dp_confirmed,
        "instances": instances,
    }


@dataclass(frozen=True)
class ScreenItem:
    """Metadata and file paths for one screenshot in the labelling queue."""

    item_id: str
    app: str
    filename: str
    stem: str
    image_path: Path
    ocr_path: Path
    label_path: Path


class LabelingStore:
    """Thread-safe repository of screenshots, cached OCR lines, and label JSON files."""

    def __init__(
        self,
        images_dir: Path,
        labeller: str = "default",
        ocr_dir: Path = DEFAULT_OCR_DIR,
        ocr_config: Path = DEFAULT_OCR_CONFIG,
        labels_dir: Path | None = None,
        schema_path: Path = DEFAULT_SCHEMA_PATH,
        codebook_path: Path = DEFAULT_CODEBOOK_PATH,
        html_path: Path = DEFAULT_HTML_PATH,
    ) -> None:
        self.images_dir = Path(images_dir).resolve()
        self.labeller = labeller
        self.ocr_dir = Path(ocr_dir)
        self.ocr_config = Path(ocr_config)
        self.labels_root = resolve_labels_root(labeller, labels_dir)
        self.schema = load_label_schema(schema_path)
        self.codebook_text = (
            codebook_path.read_text(encoding="utf-8") if codebook_path.exists() else ""
        )
        self.html_path = Path(html_path)
        self._lock = threading.Lock()
        self.items, self.items_by_id = self._scan_items()

    def _scan_items(self) -> tuple[list[ScreenItem], dict[str, ScreenItem]]:
        if not self.images_dir.exists():
            return [], {}
        images = sorted(
            p
            for p in self.images_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        items: list[ScreenItem] = []
        by_id: dict[str, ScreenItem] = {}
        for img_path in images:
            rel = img_path.relative_to(self.images_dir)
            app = rel.parts[0] if len(rel.parts) > 1 else "_root"
            if len(rel.parts) <= 2:
                stem = rel.stem
            else:
                stem = "__".join(rel.with_suffix("").parts[1:])
            item_id = rel.as_posix()
            ocr_path = self.ocr_dir / rel.with_suffix(".json")
            label_path = self.labels_root / app / f"{stem}.json"
            item = ScreenItem(
                item_id=item_id,
                app=app,
                filename=img_path.name,
                stem=stem,
                image_path=img_path,
                ocr_path=ocr_path,
                label_path=label_path,
            )
            items.append(item)
            by_id[item_id] = item
        return items, by_id

    def _read_label(self, item: ScreenItem) -> dict[str, Any]:
        if item.label_path.exists():
            data = json.loads(item.label_path.read_text(encoding="utf-8"))
            data.setdefault("image", item.item_id)
            data.setdefault("labeller", self.labeller)
            data.setdefault("screen_type", "")
            data.setdefault("no_dp_confirmed", False)
            data.setdefault("instances", [])
            return data
        return empty_label_record(item.item_id, self.labeller)

    def _read_or_compute_ocr(self, item: ScreenItem) -> dict[str, Any]:
        if item.ocr_path.exists():
            return json.loads(item.ocr_path.read_text(encoding="utf-8"))
        # Lazy import keeps normal cached serving strictly stdlib.
        from darklens.ocr import ocr_image

        payload = ocr_image(item.image_path, self.ocr_config, image_label=item.item_id)
        try:
            atomic_write_json(item.ocr_path, payload)
        except OSError:
            pass
        return payload

    def list_items_summary(self) -> dict[str, Any]:
        """Return item metadata and global/per-app progress counts."""
        with self._lock:
            per_app: dict[str, dict[str, int]] = {}
            summary_items: list[dict[str, Any]] = []
            labelled_total = 0

            for item in self.items:
                label = self._read_label(item)
                labelled = is_record_labelled(label)
                if labelled:
                    labelled_total += 1
                app_stats = per_app.setdefault(item.app, {"total": 0, "labelled": 0})
                app_stats["total"] += 1
                if labelled:
                    app_stats["labelled"] += 1

                summary_items.append(
                    {
                        "id": item.item_id,
                        "app": item.app,
                        "filename": item.filename,
                        "stem": item.stem,
                        "labelled": labelled,
                        "screen_type": label.get("screen_type", ""),
                        "no_dp_confirmed": bool(label.get("no_dp_confirmed", False)),
                        "n_instances": len(label.get("instances", [])),
                    }
                )

            return {
                "labeller": self.labeller,
                "images_dir": str(self.images_dir),
                "labels_dir": str(self.labels_root),
                "total": len(self.items),
                "labelled": labelled_total,
                "per_app": per_app,
                "items": summary_items,
            }

    def get_item_detail(self, item_id: str) -> dict[str, Any]:
        """Return OCR lines and current saved label for one screenshot."""
        item = self.items_by_id.get(item_id)
        if item is None:
            raise KeyError(item_id)
        ocr_data = self._read_or_compute_ocr(item)
        with self._lock:
            label_data = self._read_label(item)
        return {
            "id": item.item_id,
            "app": item.app,
            "filename": item.filename,
            "width": ocr_data.get("width", 0),
            "height": ocr_data.get("height", 0),
            "ocr": ocr_data,
            "label": label_data,
            "labelled": is_record_labelled(label_data),
        }

    def save_label(self, item_id: str, raw_payload: dict[str, Any]) -> dict[str, Any]:
        """Validate and atomically persist a screenshot's label JSON."""
        item = self.items_by_id.get(item_id)
        if item is None:
            raise KeyError(item_id)
        normalized = validate_label_payload(raw_payload, item.item_id, self.labeller, self.schema)
        with self._lock:
            atomic_write_json(item.label_path, normalized)
        summary = self.list_items_summary()
        return {
            "ok": True,
            "path": str(item.label_path),
            "label": normalized,
            "progress": {
                "total": summary["total"],
                "labelled": summary["labelled"],
                "per_app": summary["per_app"],
            },
        }


class LabelingHTTPHandler(BaseHTTPRequestHandler):
    """Stdlib HTTP request handler for the DarkLens labelling UI and JSON API."""

    server_version = "DarkLensLabeling/1.0"

    def __init__(self, *args: Any, store: LabelingStore, **kwargs: Any) -> None:
        self.store = store
        super().__init__(*args, **kwargs)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: HTTPStatus, message: str) -> None:
        self._send_json(status, {"ok": False, "error": message})

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            if not self.store.html_path.exists():
                self._send_error_json(HTTPStatus.NOT_FOUND, "labeling/index.html not found")
                return
            html_bytes = self.store.html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(html_bytes)
            return

        if path == "/api/schema":
            self._send_json(
                HTTPStatus.OK,
                {
                    "categories": self.store.schema.get("categories", []),
                    "screen_types": self.store.schema.get("screen_types", []),
                    "codebook_md": self.store.codebook_text,
                },
            )
            return

        if path == "/api/items":
            self._send_json(HTTPStatus.OK, self.store.list_items_summary())
            return

        if path == "/api/item":
            item_id = (qs.get("id") or [""])[0]
            if not item_id:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing 'id' query parameter")
                return
            try:
                detail = self.store.get_item_detail(item_id)
            except KeyError:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown item id: {item_id}")
                return
            self._send_json(HTTPStatus.OK, detail)
            return

        if path == "/api/image":
            item_id = (qs.get("id") or [""])[0]
            item = self.store.items_by_id.get(item_id)
            if item is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown item id: {item_id}")
                return
            resolved = item.image_path.resolve()
            if not resolved.is_relative_to(self.store.images_dir):
                self._send_error_json(HTTPStatus.FORBIDDEN, "Path outside images root")
                return
            mime, _ = mimetypes.guess_type(str(resolved))
            img_bytes = resolved.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime or "application/octet-stream")
            self.send_header("Content-Length", str(len(img_bytes)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(img_bytes)
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {path}")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path != "/api/label":
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown route: {parsed.path}")
            return

        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0 or length > 5_000_000:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid Content-Length")
            return

        try:
            body = self.rfile.read(length)
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, f"Invalid JSON body: {exc}")
            return

        if not isinstance(payload, dict):
            self._send_error_json(HTTPStatus.BAD_REQUEST, "JSON body must be an object")
            return

        item_id = str(payload.get("id") or payload.get("image") or "").strip()
        if not item_id:
            self._send_error_json(HTTPStatus.BAD_REQUEST, "Missing 'id' or 'image' field")
            return

        label_input = payload.get("label") if isinstance(payload.get("label"), dict) else payload
        try:
            saved = self.store.save_label(item_id, label_input)
        except KeyError:
            self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown item id: {item_id}")
            return
        except ValueError as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            return

        self._send_json(HTTPStatus.OK, saved)


def create_server(
    images_dir: Path = DEFAULT_IMAGES_DIR,
    port: int = 8765,
    host: str = "127.0.0.1",
    labeller: str = "default",
    ocr_dir: Path = DEFAULT_OCR_DIR,
    ocr_config: Path = DEFAULT_OCR_CONFIG,
    labels_dir: Path | None = None,
) -> tuple[ThreadingHTTPServer, LabelingStore]:
    """Instantiate the ThreadingHTTPServer and its backing LabelingStore."""
    store = LabelingStore(
        images_dir=images_dir,
        labeller=labeller,
        ocr_dir=ocr_dir,
        ocr_config=ocr_config,
        labels_dir=labels_dir,
    )
    handler = partial(LabelingHTTPHandler, store=store)
    httpd = ThreadingHTTPServer((host, port), handler)
    return httpd, store


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="DarkLens offline human labelling server (stdlib http.server)."
    )
    parser.add_argument(
        "--images",
        type=Path,
        default=DEFAULT_IMAGES_DIR,
        help="Root directory of app screenshot folders (default: indian_screens).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Port to bind the local HTTP server (default: 8765).",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind (default: 127.0.0.1).",
    )
    parser.add_argument(
        "--labeller",
        type=str,
        default="default",
        help="Labeller name; 'default' saves to labeling/labels/, else labeling/labels_<name>/.",
    )
    parser.add_argument(
        "--ocr-dir",
        type=Path,
        default=DEFAULT_OCR_DIR,
        help="Cached OCR JSON root directory (default: data/interim/ocr/indian).",
    )
    parser.add_argument(
        "--ocr-config",
        type=Path,
        default=DEFAULT_OCR_CONFIG,
        help="Frozen OCR config JSON for uncached images (default: config/ocr_frozen.json).",
    )
    parser.add_argument(
        "--labels-dir",
        type=Path,
        default=None,
        help="Optional explicit override for saved labels output directory.",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open a browser tab on startup.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    httpd, store = create_server(
        images_dir=args.images,
        port=args.port,
        host=args.host,
        labeller=args.labeller,
        ocr_dir=args.ocr_dir,
        ocr_config=args.ocr_config,
        labels_dir=args.labels_dir,
    )
    url = f"http://{args.host}:{httpd.server_port}/"
    print(
        f"[labeling_server] Serving {len(store.items)} screenshots from {store.images_dir} "
        f"(labeller={store.labeller}, labels={store.labels_root}) at {url}",
        flush=True,
    )
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[labeling_server] Shutting down.", flush=True)
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
