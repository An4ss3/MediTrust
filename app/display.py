"""Display formatting of probabilities (interface only; never used for a decision).

One rule for every probability shown: **truncation** to 3 decimals of a percent (units of 1e-5). Truncation is the
same operation as the frozen review rule ``floor(conf * bins)``; with ``bins = 10 000`` the first two decimals of the
displayed confidence are exactly the confidence bin. The decision itself is always taken before formatting, by
``src.calibration.accepted``, and this module only reads its result.

``confidence_units`` is anchored on the frozen bin: the displayed value always lies inside the bin that decided
(``bin * 10 <= units <= bin * 10 + 9``), so the screen can never show a confidence at or above the threshold for a
flagged image, or below it for an accepted one, even when ``conf * bins`` and ``conf * 1e5`` round differently in
floating point.
"""

from __future__ import annotations

import math

DIGITS = 3                          # decimals of the percent shown
UNITS = 10 ** (DIGITS + 2)          # 100 000 display units = probability 1


def _floor_units(p: float) -> int:
    if not math.isfinite(p):
        raise ValueError("probability is not finite")
    return max(0, min(UNITS, math.floor(p * UNITS)))


def confidence_units(conf: float, conf_bin: int, bins: int) -> int:
    """Truncated confidence in display units, kept inside the frozen confidence bin."""
    if UNITS % bins:
        raise ValueError("the display precision must be a multiple of the review bins")
    per_bin = UNITS // bins
    lo = conf_bin * per_bin
    hi = UNITS if conf_bin == bins - 1 else lo + per_bin - 1      # conf_bin caps conf = 1.0 into the last bin
    return min(max(_floor_units(conf), lo), hi)


def threshold_units(threshold_bin: int, bins: int) -> int:
    return threshold_bin * (UNITS // bins)


def fmt_units(u: int) -> str:
    return f"{u // 1000}.{u % 1000:03d}%"


def fmt_probability(p: float) -> str:
    """Any probability: truncated; values below the display precision are shown as '<0.001%'."""
    u = _floor_units(p)
    return "<0.001%" if u == 0 and p > 0 else fmt_units(u)


def prediction_display(probabilities: list[float], class_index: int, confidence: float, conf_bin: int, bins: int,
                       threshold_bin: int) -> dict:
    """Strings shown for one prediction. The top class shows the confidence string itself (same number, same
    rule), so the "Calibrated confidence" and the first line of the class list are always identical."""
    cu = confidence_units(confidence, conf_bin, bins)
    probs = [fmt_probability(p) for p in probabilities]
    probs[class_index] = fmt_units(cu)
    return {"confidence_display": fmt_units(cu), "confidence_units": cu,
            "probabilities_display": probs, "tau_display": fmt_units(threshold_units(threshold_bin, bins)),
            "threshold_units": threshold_units(threshold_bin, bins)}
