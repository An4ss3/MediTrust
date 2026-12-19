"""Prediction with the frozen ONNX files of M* (FP32 and INT8 dynamic), on CPU, batch 1.

Sessions are created once per variant (same session options as the E5 benchmark: ``src.edge.make_session``,
CPUExecutionProvider, default intra-op threads) and shared read-only by every user session. The input follows the
ONNX contract through ``src.edge.to_input``; calibrated probabilities use the frozen temperature of the variant
(``src.calibration``) and the review decision uses the frozen rule ``floor(conf * bins) >= threshold_bin``.
"""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass

import numpy as np

from app.artifacts import ArtifactRegistry, VariantSpec
from app.display import prediction_display
from app.errors import InferenceError
from app.labels import FULL, N_CLASSES, SHORT
from src.calibration import accepted, calibrated_confidence, conf_bin
from src.edge import INPUT_NAME, OUTPUT_NAME, make_session, to_input
from src.evaluate import softmax


@dataclass
class Prediction:
    variant: str
    run_id: str
    label: str
    class_index: int
    class_short: str
    class_full: str
    probabilities: list[float]           # calibrated, softmax(logits / T), 9 classes, official order
    logits: list[float]
    confidence: float                    # max calibrated probability
    confidence_bin: int                  # floor(confidence * bins)
    accepted: bool
    tau: float
    threshold_bin: int
    bins: int
    temperature: float
    inference_ms: float                  # session.run only (same scope as the E5 latency benchmark)
    total_ms: float                      # contract conversion + session.run + calibration (no decoding, no UI)
    confidence_display: str = ""         # display strings (app.display): truncated, anchored on the frozen bin
    confidence_units: int = 0
    probabilities_display: list[str] | None = None
    tau_display: str = ""
    threshold_units: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


class InferenceService:
    def __init__(self, registry: ArtifactRegistry, threads: int = 0):
        self.registry = registry
        self.threads = threads
        self._sessions: dict[str, object] = {}
        self._specs: dict[str, VariantSpec] = {}
        self._lock = threading.Lock()

    def spec(self, key: str) -> VariantSpec:
        if key not in self._specs:
            self._specs[key] = self.registry.variant(key)
        return self._specs[key]

    def session(self, key: str):
        with self._lock:
            if key not in self._sessions:
                spec = self.spec(key)
                path = self.registry.verify_named(spec.onnx_path.name)       # SHA-256 against the freeze
                try:
                    self._sessions[key] = make_session(path, self.threads)
                except Exception as e:  # noqa: BLE001 - report a readable message
                    raise InferenceError(f"The {spec.label} model could not be loaded.", repr(e)) from None
            return self._sessions[key]

    def warm_up(self) -> None:
        for key in ("int8", "fp32"):
            self.predict(np.zeros((64, 64, 3), np.uint8), key)

    def predict(self, image_u8: np.ndarray, key: str) -> Prediction:
        t_start = time.perf_counter_ns()
        spec = self.spec(key)
        sess = self.session(key)
        x = to_input(np.asarray(image_u8, dtype=np.uint8)[None])
        t0 = time.perf_counter_ns()
        try:
            z = sess.run([OUTPUT_NAME], {INPUT_NAME: x})[0]
        except Exception as e:  # noqa: BLE001
            raise InferenceError(f"The {spec.label} model failed on this image.", repr(e)) from None
        t1 = time.perf_counter_ns()
        z = np.asarray(z, dtype=np.float32)
        if z.shape != (1, N_CLASSES) or not np.isfinite(z).all():
            raise InferenceError(f"The {spec.label} model returned an invalid output.", str(z.shape))
        probs = softmax(z.astype(np.float64) / spec.temperature)[0]
        conf = float(calibrated_confidence(z, spec.temperature)[0])
        tau = spec.tau
        b = int(conf_bin(np.array([conf]), tau["bins"])[0])
        ok = bool(accepted(np.array([conf]), tau)[0])
        k = int(probs.argmax())
        t_end = time.perf_counter_ns()
        # Decision first (above), display second: formatting never feeds back into the decision.
        disp = prediction_display([float(p) for p in probs], k, conf, b, int(tau["bins"]), int(tau["threshold_bin"]))
        return Prediction(variant=key, run_id=spec.run_id, label=spec.label, class_index=k, class_short=SHORT[k],
                          class_full=FULL[k], probabilities=[float(p) for p in probs], logits=[float(v) for v in z[0]],
                          confidence=conf, confidence_bin=b, accepted=ok, tau=float(tau["tau"]),
                          threshold_bin=int(tau["threshold_bin"]), bins=int(tau["bins"]), temperature=spec.temperature,
                          inference_ms=(t1 - t0) / 1e6, total_ms=(t_end - t_start) / 1e6, **disp)

    def compare(self, image_u8: np.ndarray) -> dict:
        """Both variants on the same image, with class and status agreement (decision D7-6: information only)."""
        return comparison(self.predict(image_u8, "int8"), self.predict(image_u8, "fp32"))


CASES = {(True, True): "agree", (True, False): "status_differs", (False, True): "class_differs",
         (False, False): "class_and_status_differ"}


def comparison(int8: Prediction, fp32: Prediction) -> dict:
    """Describes how the two individual decisions relate. It creates no combined decision and no combined
    confidence: each variant keeps its own class, calibrated confidence and review status (decision D7-6)."""
    same_class, same_status = int8.class_index == fp32.class_index, int8.accepted == fp32.accepted
    return {"int8": int8.to_dict(), "fp32": fp32.to_dict(), "agree_class": same_class, "agree_status": same_status,
            "case": CASES[(same_class, same_status)]}
