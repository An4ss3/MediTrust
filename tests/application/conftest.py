"""Tests of the Gradio application (phase 7.1). They run in the application environment (.venv-app):

    .venv-app\\Scripts\\python.exe -m pytest -q tests/application

In the scientific environment (no Gradio), this folder is skipped as a whole, so the scientific suite is unchanged.
Tests that need the frozen ONNX files, the checkpoint or the examples are skipped when those files are absent.
They use validation images only; no test image or test label is read.
"""

import importlib.util
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_NEEDED = ("gradio", "onnxruntime", "PIL", "matplotlib")
collect_ignore_glob = [] if all(importlib.util.find_spec(m) for m in _NEEDED) else ["test_*.py"]


@pytest.fixture(scope="session")
def config():
    from app.config import AppConfig

    return AppConfig()


@pytest.fixture(scope="session")
def svc():
    from app.api import services

    s = services()
    rows = {r["name"]: r["status"] for r in s.registry.report()}
    if any(rows[n] != "ok" for n in rows if n.endswith(".onnx")):
        pytest.skip("frozen ONNX files not available")
    try:
        len(s.examples)
    except Exception:  # noqa: BLE001
        pytest.skip("validation examples not built (scripts/build_examples.py)")
    return s


@pytest.fixture(scope="session")
def has_checkpoint(svc):
    rows = {r["name"]: r["status"] for r in svc.registry.report()}
    if rows.get("last.pt") != "ok":
        pytest.skip("PyTorch checkpoint not available")
    return True
