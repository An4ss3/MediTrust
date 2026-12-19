import math

import numpy as np
import pytest

from src.calibration import accepted, conf_bin


def test_review_rule_at_the_bin_edge(svc):
    tau = svc.registry.tau
    t, b = tau["tau"], tau["bins"]
    edge = tau["threshold_bin"] / b
    assert accepted(np.array([edge]), tau)[0]
    assert not accepted(np.array([np.nextafter(edge, 0)]), tau)[0]
    assert int(conf_bin(np.array([edge]), b)[0]) == tau["threshold_bin"]
    assert t == pytest.approx(edge)


def test_temperatures_come_from_the_freeze(svc):
    f = svc.registry.freeze
    int8, fp32 = svc.inference.spec("int8"), svc.inference.spec("fp32")
    assert int8.temperature == f["E5-E2-DIR05-s0-dynamic"]["T_int8"]
    assert fp32.temperature == f["E5-E2-DIR05-s0-fp32"]["T_fp32"] == f["E3-E2-DIR05-s0"]["T"]
    assert int8.tau == fp32.tau == f["E3-E2-DIR05-s0"]["tau"]


def test_prediction_is_consistent(svc):
    p = svc.inference.predict(svc.examples.array(0), "int8")
    assert len(p.probabilities) == 9 and math.isclose(sum(p.probabilities), 1.0, abs_tol=1e-9)
    assert p.class_index == int(np.argmax(p.probabilities))
    assert p.confidence == pytest.approx(max(p.probabilities), abs=1e-12)
    assert p.confidence_bin == math.floor(p.confidence * p.bins)
    assert p.accepted == (p.confidence_bin >= p.threshold_bin)
    assert p.inference_ms > 0 and p.total_ms >= p.inference_ms


def test_sessions_are_created_once(svc):
    assert svc.inference.session("int8") is svc.inference.session("int8")
    assert svc.inference.session("fp32") is not svc.inference.session("int8")


def test_live_fp32_matches_the_archived_validation_logits(svc):
    """FP32 ONNX is deterministic across CPUs here: class, decision and confidence equal the archived E5 values."""
    for e in svc.examples.public():
        p = svc.inference.predict(svc.examples.array(e["position"]), "fp32")
        a = e["archived"]["fp32"]
        assert p.class_index == a["class"] and p.accepted == a["accepted"]
        assert p.confidence == pytest.approx(a["confidence"], abs=1e-5)


def test_live_int8_is_close_to_the_archived_values(svc):
    """INT8 kernels depend on the CPU instruction set (archived: Colab CPU, AVX2; live: this computer). Observed
    on the development PC: no class or decision change on the 18 examples, max |delta confidence| 0.049."""
    diffs = []
    for e in svc.examples.public():
        p = svc.inference.predict(svc.examples.array(e["position"]), "int8")
        diffs.append(abs(p.confidence - e["archived"]["int8"]["confidence"]))
    assert max(diffs) < 0.1


def test_compare_flags(svc):
    pos = next(e["position"] for e in svc.examples.public() if e["reason"] == "disagreement")
    c = svc.inference.compare(svc.examples.array(pos))
    assert c["agree_class"] == (c["int8"]["class_index"] == c["fp32"]["class_index"])
    assert c["agree_status"] == (c["int8"]["accepted"] == c["fp32"]["accepted"])


def test_explanation_is_fp32_and_finite(svc, has_checkpoint):
    r = svc.explanation.explain(svc.examples.array(0))
    m = r["map"]
    assert m.shape == (64, 64) and np.isfinite(m).all() and 0 <= m.min() and m.max() <= 1
    assert r["attention_parity_max_abs"] < 1e-4
    assert "PyTorch FP32" in r["source"]
