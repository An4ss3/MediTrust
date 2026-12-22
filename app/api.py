"""Functions called from the browser (Gradio ``server_functions``). Stateless: every call carries its arguments, no
user data is kept on the server, and every argument is validated. Errors are returned as ``{"error": message}``.
"""

from __future__ import annotations

import threading
import time
from functools import lru_cache

import numpy as np

from app.artifacts import ArtifactRegistry
from app.config import AppConfig, VARIANTS
from app.errors import AppError
from app.examples import ExampleStore
from app.explanation import ExplanationService
from app.inference import InferenceService
from app.labels import FULL, SHORT
from app.preprocessing import MAX_BYTES, png_data_url, prepare_bytes
from app.privacy import LOG, log_event
from app.edge_space import edge_payload
from app.qr0 import QR0Store
from app.research_spaces import federated_payload, trust_payload
from app.results_store import ResultsStore


class Services:
    """Process-wide, read-only services (models and archives are shared; nothing user-specific is stored)."""

    def __init__(self, config: AppConfig | None = None):
        self.config = config or AppConfig()
        self.registry = ArtifactRegistry(self.config)
        self.inference = InferenceService(self.registry)
        self.explanation = ExplanationService(self.registry)
        self.examples = ExampleStore(self.config)
        self.results = ResultsStore(self.config)
        self.qr0 = QR0Store(self.config)
        self._expl_lock = threading.Lock()

    # Overview cards -> QR0 cell (step 7.4): every card value must equal the published QR0 value it corresponds to.
    QR0_OF_CARD = {"accuracy": "performance.accuracy", "macro_f1": "performance.macro_f1", "auroc": "performance.auroc_macro_exact",
                   "ece": "reliability.ece_after_ts", "latency_p50_ms": "efficiency.latency_p50_ms_local",
                   "coverage": "reliability.coverage_at_tau", "n_accepted": "reliability.n_accepted_at_tau",
                   "accuracy_accepted": "reliability.accuracy_accepted_at_tau", "errors_accepted": "reliability.errors_accepted_at_tau"}

    def _link_qr0(self, ov: dict) -> None:
        for key, var in (("int8", "INT8"), ("fp32", "FP32ONNX")):
            for name, ind in self.QR0_OF_CARD.items():
                c = self.qr0.cell(f"{ind}.{var}.seed_0")
                if c["value"] != ov[key][name]["value"]:
                    raise AppError(f"Overview value {name} ({key}) differs from the QR0 table.")
                ov[key][name]["source"]["qr0_cell"] = c["source"]["qr0_cell"]
            size = self.qr0.cell(f"efficiency.onnx_size_mb.{var}.seed_0")["cell"]
            if size["bytes"] != ov[key]["size_bytes"]["value"]:
                raise AppError(f"Overview model size ({key}) differs from the QR0 table.")
            ov[key]["size_bytes"]["source"]["qr0_cell"] = size["id"]

    @lru_cache(maxsize=1)
    def overview_payload(self) -> dict:
        ov = self.results.overview()
        self._link_qr0(ov)
        typical = [e for e in self.examples.public() if e["reason"] == "typical"]
        lat = {k: ov[k]["latency_p50_ms"] for k in VARIANTS}
        n_bench = self.results.freeze_value("E5-decision", ["bench_indices"], note="validation images of the latency benchmark")
        n_bench = {"value": len(n_bench["value"]), "source": n_bench["source"] | {"formula": "len(bench_indices)"}}
        return {"cards": {k: ov[k] for k in VARIANTS}, "tau": ov["tau"], "tau_target_coverage": ov["tau_target_coverage"], "n_bench": n_bench,
                "n_clients": ov["n_clients"], "n_test": ov["n_test"],
                "atlas": [{"position": e["position"], "label_short": e["label_short"], "src": e["src"]} for e in typical],
                "sources": self.results.sources_table(ov), "latency": lat, "n_examples": len(self.examples),
                "classes_short": SHORT, "classes_full": FULL}

    @lru_cache(maxsize=1)
    def trust_payload(self) -> dict:
        return trust_payload(self.qr0, self.results)

    @lru_cache(maxsize=1)
    def federated_payload(self) -> dict:
        return federated_payload(self.qr0, self.results, self.config.artifacts_root / "histories" / "E1E2")

    @lru_cache(maxsize=1)
    def edge_payload(self) -> dict:
        return edge_payload(self.qr0, self.results)

    def model_card(self, key: str) -> dict:
        spec = self.inference.spec(key)
        lat = self.results.latency(spec.run_id)
        return {"key": key, "label": spec.label, "run_id": spec.run_id, "temperature": spec.temperature,
                "temperature_source": spec.temperature_source, "onnx_mb": spec.onnx_bytes / 1e6,
                "latency_p50_ms": lat, "benchmark_scope": self.results.benchmark_scope(spec.run_id),
                "quantized_ops": spec.quantized_ops,
                "n_clients": self.results.overview()["n_clients"]["value"]}

    def explanation_payload(self, image_u8: np.ndarray) -> dict:
        """Rollout of the PyTorch FP32 model, returned as two PNG layers (heat map, heat map blended over the tissue)."""
        from matplotlib import colormaps

        from app.explanation import overlay_rgb

        with self._expl_lock:
            r = self.explanation.explain(image_u8)
        heat = (colormaps["turbo"](np.clip(r["map"], 0, 1))[..., :3] * 255).round().astype(np.uint8)
        return {k: v for k, v in r.items() if k != "map"} | {"heat_src": png_data_url(heat),
                                                            "overlay_src": png_data_url(overlay_rgb(image_u8, r["map"]))}

    @lru_cache(maxsize=64)
    def _explain_example(self, position: int) -> dict:
        # Only the 18 public validation examples are cached; user images are never cached.
        return self.explanation_payload(self.examples.array(position))


_SERVICES: Services | None = None


def services() -> Services:
    global _SERVICES
    if _SERVICES is None:
        _SERVICES = Services()
    return _SERVICES


def _safe(fn):
    import inspect

    n_params = len(inspect.signature(fn).parameters)

    def wrap(*args):
        # Gradio passes one placeholder argument to server functions called without arguments: extra arguments are
        # ignored, missing ones are an error.
        t0 = time.perf_counter()
        try:
            if len(args) < n_params:
                raise AppError("Invalid request.")
            out = fn(*args[:n_params])
            log_event(fn.__name__, ok=True, ms=(time.perf_counter() - t0) * 1e3)
            return out
        except AppError as e:
            log_event(fn.__name__, ok=False, error=type(e).__name__)
            LOG.warning("%s: %s | %s", fn.__name__, e.user_message, getattr(e, "detail", ""))
            return {"error": e.user_message}
        except Exception as e:  # noqa: BLE001 - never expose internals to the browser
            log_event(fn.__name__, ok=False, error=type(e).__name__)
            LOG.error("%s failed", fn.__name__, exc_info=True)       # traceback only: no image content is logged
            return {"error": "Unexpected error. The details were written to the local log."}
    wrap.__name__ = fn.__name__
    return wrap


def _position(p) -> int:
    try:
        p = int(p)
    except (TypeError, ValueError):
        raise AppError("Invalid example.") from None
    if not 0 <= p < len(services().examples):
        raise AppError("Invalid example.")
    return p


def _variant(v) -> str:
    if v not in VARIANTS:
        raise AppError("Invalid model variant.")
    return v


@_safe
def overview_data():
    return services().overview_payload()


@_safe
def examples_data():
    s = services()
    return {"examples": s.examples.public(), "cards": {k: s.model_card(k) for k in VARIANTS}, "tau": s.registry.tau,
            "attention": s.results.attention_facts(), "classes_short": SHORT, "classes_full": FULL}


@_safe
def predict_example(position, variant):
    s = services()
    p = s.inference.predict(s.examples.array(_position(position)), _variant(variant))
    other = s.inference.predict(s.examples.array(int(position)), "fp32" if variant == "int8" else "int8")
    return {"prediction": p.to_dict(), "other": other.to_dict(), "agree_class": p.class_index == other.class_index,
            "agree_status": p.accepted == other.accepted}


def _decode_data_url(data_url) -> bytes:
    """``data:<mime>;base64,<payload>`` -> bytes, in memory. The size is checked before decoding."""
    import base64
    import binascii

    if not isinstance(data_url, str) or not data_url.startswith("data:") or ";base64," not in data_url[:100]:
        raise AppError("The file could not be read by the browser.")
    payload = data_url.split(",", 1)[1]
    if len(payload) * 3 // 4 > MAX_BYTES + 3:
        raise AppError(f"The file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    try:
        return base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise AppError("The file could not be read by the browser.") from None


@_safe
def analyze_upload(data_url):
    """A user image: decoded and prepared in memory, both ONNX variants, input-quality heuristics. Nothing is kept."""
    s = services()
    prep = prepare_bytes(_decode_data_url(data_url))
    w, h = prep.source_size
    return {"compare": s.inference.compare(prep.array), "preview_src": png_data_url(prep.array),
            "warnings": prep.warnings, "source": {"format": prep.source_format, "mode": prep.source_mode,
                                                  "width": w, "height": h, "resized": prep.resized}}


@_safe
def explain_upload(data_url):
    s = services()
    return s.explanation_payload(prepare_bytes(_decode_data_url(data_url)).array)


@_safe
def compare_example(position):
    s = services()
    return s.inference.compare(s.examples.array(_position(position)))


@_safe
def explain_example(position):
    s = services()
    return s._explain_example(_position(position))


@_safe
def edge_data():
    s = services()
    return s.edge_payload()


@_safe
def trust_data():
    return services().trust_payload()


@_safe
def federated_data():
    return services().federated_payload()


@_safe
def artifact_status():
    return services().registry.report()


SERVER_FUNCTIONS = [overview_data, examples_data, predict_example, compare_example, explain_example, analyze_upload,
                    explain_upload, edge_data, trust_data, federated_data, artifact_status]
