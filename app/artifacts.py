"""Artefacts used by the application, resolved from the frozen register and verified by SHA-256.

The register (``results/freeze.json``, published E5 freeze) is the only source of the model files, their hashes,
the temperatures and the review threshold. Nothing is copied by hand into the code: a file whose hash differs from
the register is refused, and a missing file is reported with its location on Drive.
"""

from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path

from app.config import EXPLANATION_SOURCE, M_STAR, VARIANTS, AppConfig
from app.errors import ArtifactError

FREEZE_SHA256 = "8ff7b6d680f51662982cfda8047d2277ab12c237323ee87fedbbf13968309596"   # published E5 freeze (75db8f0)
FREEZE_ENTRIES = 45


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class VariantSpec:
    """One ONNX variant of M*, exactly as frozen by E5_REPORT."""
    key: str                    # "int8" | "fp32"
    run_id: str                 # frozen E5 id
    label: str                  # display name
    onnx_path: Path
    onnx_sha256: str
    onnx_bytes: int
    temperature: float          # T_FP32 (E3) for FP32, T_INT8 (E5) for INT8
    temperature_source: str
    tau: dict                   # {"tau", "threshold_bin", "bins", ...} frozen by E3
    method: str
    quantized_ops: dict


@dataclass(frozen=True)
class FileCheck:
    name: str
    path: Path
    expected_sha256: str
    drive_hint: str
    required_for: str


class ArtifactRegistry:
    """Reads the frozen register once; verifies files lazily and caches the result per (path, size, mtime)."""

    def __init__(self, config: AppConfig):
        self.config = config
        if not config.freeze_path.exists():
            raise ArtifactError("The frozen register results/freeze.json is missing.", str(config.freeze_path))
        raw = config.freeze_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        entries = json.loads(raw)
        if digest != FREEZE_SHA256 or len(entries) != FREEZE_ENTRIES:
            raise ArtifactError("results/freeze.json differs from the published E5 freeze: the application stops.",
                                f"sha256 {digest}, {len(entries)} entries")
        self.freeze = {e["run_id"]: e["items"] for e in entries}
        self._verified: dict[tuple, str] = {}
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- frozen values
    @property
    def tau(self) -> dict:
        tau = self.freeze[f"E3-{M_STAR}"]["tau"]
        if tau != self.freeze[VARIANTS["int8"]]["tau"] or tau != self.freeze[VARIANTS["fp32"]]["tau"]:
            raise ArtifactError("Inconsistent review threshold in the frozen register.")
        return tau

    def variant(self, key: str) -> VariantSpec:
        if key not in VARIANTS:
            raise ArtifactError(f"Unknown model variant '{key}'.")
        rid = VARIANTS[key]
        it = self.freeze[rid]
        if it["source_run"] != M_STAR:
            raise ArtifactError("The frozen variant is not built from M*.", rid)
        (name, sha), = it["files"].items()
        if key == "int8":
            temperature, t_src = it["T_int8"], f"freeze.json :: {rid}.T_int8 (E5, fitted on validation)"
        else:
            temperature, t_src = it["T_fp32"], f"freeze.json :: {rid}.T_fp32 (E3 value)"
            if temperature != self.freeze[f"E3-{M_STAR}"]["T"]:
                raise ArtifactError("FP32 temperature differs from the E3 freeze.")
        return VariantSpec(key=key, run_id=rid, label="INT8 dynamic" if key == "int8" else "FP32",
                           onnx_path=self.config.onnx_dir / name, onnx_sha256=sha, onnx_bytes=int(it["graph"]["bytes"]),
                           temperature=float(temperature), temperature_source=t_src, tau=self.tau, method=it["method"],
                           quantized_ops=dict(it["graph"].get("quantized_ops", {})))

    def checks(self) -> list[FileCheck]:
        out = []
        for key in VARIANTS:
            v = self.variant(key)
            out.append(FileCheck(v.onnx_path.name, v.onnx_path, v.onnx_sha256, f"MyDrive/MediTrust/results/E5/onnx/{v.onnx_path.name}",
                                 f"prediction ({v.label})"))
        ck = self.freeze[EXPLANATION_SOURCE]
        out.append(FileCheck("last.pt", self.config.checkpoints_dir / EXPLANATION_SOURCE / "last.pt", ck["checkpoint_sha256"],
                             f"MyDrive/MediTrust/checkpoints/{EXPLANATION_SOURCE}/last.pt", "explanation (PyTorch FP32)"))
        out.append(FileCheck("E5_val_logits.npz", self.config.val_logits, self.freeze["E5-decision"]["val_logits_sha256"],
                             "MyDrive/MediTrust/results/E5/E5_val_logits.npz", "choice of the validation examples"))
        return out

    # ---------------------------------------------------------------- verification
    def verify(self, check: FileCheck) -> Path:
        if not check.path.exists():
            raise ArtifactError(f"Missing file {check.name} ({check.required_for}). Copy it from {check.drive_hint} "
                                f"to {check.path}.", str(check.path))
        st = check.path.stat()
        key = (str(check.path), st.st_size, st.st_mtime_ns)
        with self._lock:
            if self._verified.get(key) == check.expected_sha256:
                return check.path
        got = sha256_file(check.path)
        if got != check.expected_sha256:
            raise ArtifactError(f"{check.name} differs from the frozen file ({check.required_for}): it is not used.",
                                f"{check.path}: sha256 {got}, expected {check.expected_sha256}")
        with self._lock:
            self._verified[key] = got
        return check.path

    def verify_named(self, name: str) -> Path:
        for c in self.checks():
            if c.name == name or c.path.name == name:
                return self.verify(c)
        raise ArtifactError(f"Unknown artefact {name}.")

    def report(self) -> list[dict]:
        """Status of every required file, without raising (used by scripts/verify_artifacts.py and the UI)."""
        rows = []
        for c in self.checks():
            try:
                self.verify(c)
                status, msg = "ok", ""
            except ArtifactError as e:
                status, msg = ("missing" if not c.path.exists() else "mismatch"), e.user_message
            rows.append({"name": c.name, "path": str(c.path), "required_for": c.required_for, "status": status,
                         "message": msg, "drive": c.drive_hint})
        return rows
