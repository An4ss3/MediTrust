"""Local-only settings, dedicated temporary folder and log hygiene.

- Gradio telemetry is disabled before Gradio is imported.
- Gradio's cache folder (``GRADIO_TEMP_DIR``) is a dedicated folder, emptied at start-up and at exit, and cleaned by
  ``delete_cache`` while the application runs.
- Images selected by the user are sent to a server function as an in-memory payload: they are decoded in memory and
  never written to disk by the application; no image, pixel, file name or EXIF field is logged.
"""

from __future__ import annotations

import atexit
import logging
import os
import shutil
from pathlib import Path

LOG = logging.getLogger("meditrust")


def configure_environment(temp_dir: Path) -> None:
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ["GRADIO_TEMP_DIR"] = str(temp_dir)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")          # never reach the Hugging Face Hub (no timm download)
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    empty_dir(temp_dir)
    atexit.register(empty_dir, temp_dir)


def empty_dir(path: Path) -> int:
    """Remove every file below ``path`` (the folder itself is kept). Returns the number of files removed."""
    path = Path(path)
    n = 0
    if path.is_dir():
        for p in path.rglob("*"):
            if p.is_file() or p.is_symlink():
                try:
                    p.unlink(); n += 1
                except OSError:
                    pass
        for p in sorted(path.rglob("*"), reverse=True):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
    path.mkdir(parents=True, exist_ok=True)
    return n


def files_in(path: Path) -> list[Path]:
    path = Path(path)
    return [p for p in path.rglob("*") if p.is_file()] if path.is_dir() else []


def configure_logging() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    for noisy in ("httpx", "gradio", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def log_event(kind: str, **fields) -> None:
    """Only event types, durations and counters: never image content, file names or pixel statistics."""
    safe = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in fields.items()
            if isinstance(v, (int, float, bool, str)) and k not in ("data", "image", "filename", "name")}
    LOG.info("%s %s", kind, " ".join(f"{k}={v}" for k, v in safe.items()))
