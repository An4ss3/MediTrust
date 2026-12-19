"""Display of probabilities (7.2): one truncation rule, anchored on the frozen bin, never feeding the decision."""

import math

import numpy as np
import pytest

from app.display import (UNITS, confidence_units, fmt_probability, fmt_units, prediction_display,
                         threshold_units)
from src.calibration import accepted, conf_bin

TAU = {"tau": 0.9968, "threshold_bin": 9968, "bins": 10000}


def shown(conf: float) -> tuple[str, bool]:
    """What the screen shows for a confidence: (string, accepted), the decision taken first by the frozen rule."""
    b = int(conf_bin(np.array([conf]), TAU["bins"])[0])
    ok = bool(accepted(np.array([conf]), TAU)[0])
    return fmt_units(confidence_units(conf, b, TAU["bins"])), ok


def test_case_453_same_number_same_string():
    # Live INT8 confidence of validation image #453 (example 12): the old screen showed 99.496 % (truncated) as the
    # confidence and 99.497 % (rounded) as the first class probability.
    conf = 0.9949691798241135
    d = prediction_display([0.002, conf, 0.003], 1, conf, 9949, 10000, 9968)
    assert d["confidence_display"] == "99.496%"
    assert d["probabilities_display"][1] == d["confidence_display"]


def test_top_class_string_equals_confidence_string_even_with_one_ulp_difference():
    conf = 0.49342714309192165
    top = 0.4934271430919216                       # softmax vs exp(log_softmax): 5.6e-17 apart (example 15, FP32)
    d = prediction_display([top, 0.3, 0.2], 0, conf, 4934, 10000, 9968)
    assert d["probabilities_display"][0] == d["confidence_display"] == "49.342%"


@pytest.mark.parametrize("conf", [0.9968, np.nextafter(0.9968, 0), np.nextafter(0.9968, 1), 0.99679, 0.996799999,
                                  0.99680001, 0.99689999, 0.9969, 0.9967999999999999, 0.99675, 0.99685])
def test_threshold_neighbourhood_display_never_contradicts_decision(conf):
    s, ok = shown(float(conf))
    assert fmt_units(threshold_units(TAU["threshold_bin"], TAU["bins"])) == "99.680%"
    shown_units = int(s.rstrip("%").replace(".", ""))
    assert ok == (shown_units >= threshold_units(TAU["threshold_bin"], TAU["bins"]))


def test_decision_is_the_frozen_rule_not_the_display():
    # A value whose exact decimal expansion is just below 0.9968 but whose float product reaches bin 9968:
    # the frozen rule decides "accepted"; the display stays inside bin 9968 instead of showing 99.679 %.
    conf = 0.9968
    assert float(conf) * 10000 == 9968.0
    s, ok = shown(conf)
    assert ok and s == "99.680%"


def test_dense_sweep_around_threshold():
    xs = np.linspace(0.99670, 0.99690, 20001)
    for x in xs:
        s, ok = shown(float(x))
        assert ok == (int(s.rstrip("%").replace(".", "")) >= 99680), x
        b = int(conf_bin(np.array([x]), 10000)[0])
        u = confidence_units(float(x), b, 10000)
        assert u // 10 == b


def test_extremes():
    assert shown(1.0) == ("100.000%", True)        # conf_bin caps 1.0 into bin 9999, display may say 100 %
    assert shown(0.0)[0] == "0.000%"
    assert fmt_probability(3e-6) == "<0.001%" and fmt_probability(0.0) == "0.000%"
    assert fmt_probability(0.0000999) == "0.009%"   # truncated, never rounded up
    assert fmt_units(UNITS) == "100.000%"


def test_truncation_everywhere():
    for p in (0.0001234, 0.12345678, 0.999999):
        u = math.floor(p * UNITS)
        assert fmt_probability(p) == f"{u // 1000}.{u % 1000:03d}%"


def test_non_finite_is_refused():
    with pytest.raises(ValueError):
        fmt_probability(float("nan"))


def test_live_predictions_are_consistent(svc):
    for e in svc.examples.public():
        for k in ("int8", "fp32"):
            p = svc.inference.predict(svc.examples.array(e["position"]), k)
            assert p.probabilities_display[p.class_index] == p.confidence_display
            assert p.confidence_units // 10 == p.confidence_bin
            assert p.accepted == (p.confidence_units >= p.threshold_units)
            assert p.tau_display == "99.680%" and p.threshold_units == p.threshold_bin * 10
