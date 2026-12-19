"""The validation examples built by ``scripts/build_examples.py`` (validation split only, deterministic rule).

Each PNG is checked against its SHA-256 in the manifest before use; the images are decoded once and kept in memory.
"""

from __future__ import annotations

import hashlib
import json
import threading
from io import BytesIO

import numpy as np
from PIL import Image

from app.config import AppConfig
from app.errors import ArtifactError
from app.preprocessing import png_data_url

REASONS = {"typical": "Typical example", "near_threshold": "Near the review threshold",
           "expert_review": "Flagged for expert review", "disagreement": "FP32 / INT8 disagreement"}


class ExampleStore:
    def __init__(self, config: AppConfig):
        self.dir = config.cache_dir / "examples"
        self._items = None
        self._lock = threading.Lock()

    def _load(self) -> list[dict]:
        with self._lock:
            if self._items is None:
                mp = self.dir / "manifest.json"
                if not mp.exists():
                    raise ArtifactError("The validation examples are not built yet. Run: "
                                        "python scripts/build_examples.py", str(mp))
                man = json.loads(mp.read_text(encoding="utf-8"))
                if man.get("split") != "validation" or man.get("test_read") is not False:
                    raise ArtifactError("The example manifest is not a validation manifest.")
                items = []
                for e in man["examples"]:
                    raw = (self.dir / e["file"]).read_bytes()
                    if hashlib.sha256(raw).hexdigest() != e["png_sha256"]:
                        raise ArtifactError(f"Example {e['file']} differs from its manifest.")
                    arr = np.asarray(Image.open(BytesIO(raw)).convert("RGB"), dtype=np.uint8)
                    if hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest() != e["array_sha256"]:
                        raise ArtifactError(f"Example {e['file']} decodes to other pixels than in its manifest.")
                    items.append({**e, "array": arr, "data_url": png_data_url(arr)})
                self._items = items
                self.manifest = {k: v for k, v in man.items() if k != "examples"}
            return self._items

    def __len__(self) -> int:
        return len(self._load())

    def array(self, position: int) -> np.ndarray:
        items = self._load()
        if not 0 <= position < len(items):
            raise ArtifactError("Unknown example.")
        return items[position]["array"]

    def public(self) -> list[dict]:
        """What the browser receives: thumbnail, validation index, label, reason, archived predictions."""
        return [{"position": e["position"], "index": e["index"], "label": e["label"], "label_short": e["label_short"],
                 "label_full": e["label_full"], "reason": e["reason"], "reason_text": REASONS[e["reason"]],
                 "archived": e["archived"], "src": e["data_url"]} for e in self._load()]
