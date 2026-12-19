"""Central configuration of the application: paths, network and privacy settings, model identifiers.

No scientific value is defined here: temperatures, threshold, metrics and hashes are read from the frozen register
(``results/freeze.json``) and the archived results. Paths can be overridden with environment variables:

- ``MEDITRUST_ARTIFACTS``: folder holding the files kept outside Git (default ``<repo>/runs``), laid out as on Drive:
  ``results/E5/onnx/*.onnx``, ``checkpoints/<run>/last.pt``.
- ``MEDITRUST_DATA``: folder holding ``pathmnist_64.npz`` (default ``<repo>/data``); only the validation split is read.
- ``MEDITRUST_VAL_LOGITS``: archived validation logits of E5_REPORT (default ``<artifacts>/E5_report/E5_val_logits.npz``).
- ``MEDITRUST_PORT``: local port (default 7860).
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

M_STAR = "E2-DIR05-s0"
VARIANTS = {"int8": "E5-E2-DIR05-s0-dynamic", "fp32": "E5-E2-DIR05-s0-fp32"}   # frozen E5 ids of M*
DEFAULT_VARIANT = "int8"                                                    # decision D7-4
EXPLANATION_SOURCE = M_STAR                                                 # PyTorch FP32 checkpoint (D7-5)
BENCHMARK_SESSION = "local-pc_session2"                                     # descriptive local reference (E5)
BENCHMARK_THREADS = "0"                                                     # ONNX Runtime default threads
N_EXAMPLES = 18


@dataclass(frozen=True)
class AppConfig:
    repo_root: Path = REPO_ROOT
    artifacts_root: Path = field(default_factory=lambda: Path(os.environ.get("MEDITRUST_ARTIFACTS", REPO_ROOT / "runs")))
    data_root: Path = field(default_factory=lambda: Path(os.environ.get("MEDITRUST_DATA", REPO_ROOT / "data")))
    val_logits_path: Path | None = field(default_factory=lambda: Path(os.environ["MEDITRUST_VAL_LOGITS"])
                                         if os.environ.get("MEDITRUST_VAL_LOGITS") else None)
    host: str = "127.0.0.1"                      # local only (ENF6)
    port: int = field(default_factory=lambda: int(os.environ.get("MEDITRUST_PORT", "7860")))
    temp_dir: Path = field(default_factory=lambda: Path(tempfile.gettempdir()) / "meditrust_gradio")
    max_file_size: str = "10mb"
    cache_check_seconds: int = 60                # delete_cache = (frequency, age)
    cache_max_age_seconds: int = 300

    @property
    def results_dir(self) -> Path:
        return self.repo_root / "results"

    @property
    def freeze_path(self) -> Path:
        return self.results_dir / "freeze.json"

    @property
    def onnx_dir(self) -> Path:
        return self.artifacts_root / "results" / "E5" / "onnx"

    @property
    def checkpoints_dir(self) -> Path:
        return self.artifacts_root / "checkpoints"

    @property
    def val_logits(self) -> Path:
        return self.val_logits_path or self.artifacts_root / "E5_report" / "E5_val_logits.npz"

    @property
    def dataset(self) -> Path:
        return self.data_root / "pathmnist_64.npz"

    @property
    def cache_dir(self) -> Path:
        return self.artifacts_root / "app_cache"

    @property
    def benchmark_file(self) -> Path:
        return self.results_dir / "E5_benchmark" / BENCHMARK_SESSION / "E5_latency_local-pc.json"
