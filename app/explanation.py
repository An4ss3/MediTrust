"""Attention rollout of M* computed by the PyTorch FP32 checkpoint (decision D7-5), on request.

The map always describes the FP32 PyTorch model ``E2-DIR05-s0``, never the INT8 ONNX model, and the rollout is not
class-specific (Chefer et al., 2021). The computation reuses ``src.explain.attention_analysis`` (rollout parameters
frozen by E6) and ``src.explain.upsample``; the checkpoint is verified against its frozen SHA-256 before loading.
"""

from __future__ import annotations

import threading
import time

import numpy as np

from app.artifacts import ArtifactRegistry
from app.config import EXPLANATION_SOURCE
from app.errors import InferenceError
from app.labels import FULL, SHORT

OVERLAY_ALPHA = 0.55          # display blend of the heat map over the tissue (interface setting)


class ExplanationService:
    def __init__(self, registry: ArtifactRegistry):
        self.registry = registry
        self._model = None
        self._lock = threading.Lock()
        self.load_seconds = None

    def model(self):
        import torch

        from src.models import build_model

        with self._lock:
            if self._model is None:
                t0 = time.perf_counter()
                path = self.registry.verify_named("last.pt")
                state = torch.load(path, map_location="cpu", weights_only=True)["model"]
                m = build_model("DEIT", pretrained=False)          # no download: weights come from the checkpoint
                m.load_state_dict(state)
                self._model = m.float().eval()
                self.load_seconds = time.perf_counter() - t0
            return self._model

    def explain(self, image_u8: np.ndarray) -> dict:
        import torch

        from src.explain import attention_analysis, calibrated_probs, to_float, upsample

        t_fp32 = float(self.registry.freeze[f"E3-{EXPLANATION_SOURCE}"]["T"])
        model = self.model()
        t0 = time.perf_counter_ns()
        try:
            with self._lock, torch.inference_mode(False):
                out = attention_analysis(model, to_float(np.array(image_u8, dtype=np.uint8, copy=True)[None]))
        except Exception as e:  # noqa: BLE001
            raise InferenceError("The explanation could not be computed for this image.", repr(e)) from None
        t1 = time.perf_counter_ns()
        roll = out["rollout"]                                  # 1 x 14 x 14 (CLS -> patches)
        m64 = upsample(roll)[0]
        lo, hi = float(m64.min()), float(m64.max())
        norm = np.zeros_like(m64) if hi == lo else (m64 - lo) / (hi - lo)
        probs = calibrated_probs(out["logits"], t_fp32)[0]
        k = int(probs.argmax())
        return {"map": norm, "map_raw_range": [lo, hi], "constant": hi == lo, "finite": bool(np.isfinite(m64).all()),
                "fp32_class_index": k, "fp32_class_short": SHORT[k], "fp32_class_full": FULL[k],
                "fp32_confidence": float(probs.max()), "attention_parity_max_abs": float(out["parity_max_abs"]),
                "explanation_ms": (t1 - t0) / 1e6, "source": f"PyTorch FP32 · {EXPLANATION_SOURCE} · attention rollout (E6 parameters)"}


def overlay_rgb(image_u8: np.ndarray, norm_map: np.ndarray, alpha: float = OVERLAY_ALPHA) -> np.ndarray:
    """Heat map (matplotlib 'turbo') blended over the tissue, uint8 64 x 64 x 3."""
    from matplotlib import colormaps

    heat = colormaps["turbo"](np.clip(norm_map, 0, 1))[..., :3] * 255.0
    out = (1 - alpha) * np.asarray(image_u8, np.float64) + alpha * heat
    return np.clip(out.round(), 0, 255).astype(np.uint8)
