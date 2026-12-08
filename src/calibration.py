"""Confidence calibration and expert-review threshold for MediTrust, experiment E3 (protocol E3; D7).

Post-hoc only, no training. Temperature scaling: a single scalar T chosen on a fixed grid of
400 log-spaced values in [0.25, 8] by minimising the validation NLL summed over all validation
images (each client contributes the sum over its own images, so clients are weighted by their
real number of images; with K = 1 this is the centralised case). The expert-review threshold tau
is the 10th percentile of the calibrated confidences (max softmax) of M* on validation, taken on
the aggregated 10,000-bin histogram (protocol 1.3); a prediction is accepted iff its confidence
falls in a bin >= the threshold bin, and the coverage actually obtained is reported (ties inside
the threshold bin make it differ from 90 %). Test metrics are computed only from archived test
logits (`evaluate_frozen_logits`): no model is run on the test set in E3.
"""

from __future__ import annotations

import numpy as np

from src.evaluate import merge_stats, metrics_from_stats, sufficient_stats

T_GRID = np.geomspace(0.25, 8.0, 400)
TAU_BINS = 10_000
COVERAGE_TARGET = 0.90


def _log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def nll_sums(logits: np.ndarray, labels: np.ndarray, grid=T_GRID) -> np.ndarray:
    """Sum (not mean) of the NLL of softmax(logits / T) for every T of the grid: additive over clients."""
    z = logits.astype(np.float64)
    y = np.asarray(labels).reshape(-1)
    return np.array([-_log_softmax(z / t)[np.arange(len(y)), y].sum() for t in grid])


def fit_temperature(logit_parts: list, label_parts: list, grid=T_GRID) -> dict:
    """T minimising the validation NLL summed over all images of all clients (first minimum)."""
    total = sum(nll_sums(z, y, grid) for z, y in zip(logit_parts, label_parts))
    n = sum(len(y) for y in label_parts)
    i = int(np.argmin(total))
    return {"T": float(grid[i]), "grid_index": i, "nll_at_T": float(total[i] / n),
            "nll_at_1": float(sum(nll_sums(z, y, [1.0])[0] for z, y in zip(logit_parts, label_parts)) / n),
            "on_grid_edge": i in (0, len(grid) - 1), "n": n, "n_clients": len(label_parts)}


def calibrated_confidence(logits: np.ndarray, T: float) -> np.ndarray:
    return np.exp(_log_softmax(logits.astype(np.float64) / T)).max(1)


def conf_bin(conf: np.ndarray, bins: int = TAU_BINS) -> np.ndarray:
    return np.minimum((np.asarray(conf) * bins).astype(np.int64), bins - 1)


def fit_tau(conf_parts: list, target: float = COVERAGE_TARGET, bins: int = TAU_BINS) -> dict:
    """10th percentile (target 90 % coverage) on the aggregated confidence histogram.

    Threshold bin q = first bin where the cumulative count reaches (1 - target) * n; tau = q / bins.
    Accepted iff conf_bin(conf) >= q. Coverage obtained = 1 - (count below bin q) / n, reported
    with the number of images inside the threshold bin (ties at the threshold)."""
    hist = sum(np.bincount(conf_bin(c, bins), minlength=bins) for c in conf_parts)
    n = int(hist.sum())
    cum = np.cumsum(hist)
    q = int(np.searchsorted(cum, (1 - target) * n))  # first index with cum >= (1 - target) n
    below = int(cum[q - 1]) if q > 0 else 0
    return {"tau": q / bins, "threshold_bin": q, "bins": bins, "target_coverage": target,
            "coverage_obtained": (n - below) / n, "n": n, "n_accepted": n - below,
            "n_in_threshold_bin": int(hist[q]), "rule": "accept iff floor(conf * bins) >= threshold_bin"}


def accepted(conf: np.ndarray, tau_info: dict) -> np.ndarray:
    return conf_bin(conf, tau_info["bins"]) >= tau_info["threshold_bin"]


def risk_coverage(conf: np.ndarray, correct: np.ndarray) -> dict:
    """Selective risk when keeping the k most confident images, k = 1..n (stable order); AURC = mean risk.
    Temperature scaling keeps each argmax but can reorder max-softmax confidences across images, so AURC
    is reported before and after scaling."""
    order = np.argsort(-np.asarray(conf), kind="stable")
    err = 1.0 - np.asarray(correct, dtype=np.float64)[order]
    k = np.arange(1, len(err) + 1)
    risk = np.cumsum(err) / k
    idx = np.unique(np.linspace(0, len(err) - 1, 101).round().astype(int))  # compact curve for JSON/plots
    return {"aurc": float(risk.mean()), "coverage": (k[idx] / len(err)).tolist(), "risk": risk[idx].tolist()}


def calibration_metrics(logits: np.ndarray, labels: np.ndarray, T: float, tau_info: dict | None = None) -> dict:
    """Accuracy, NLL, Brier, ECE (15 bins), reliability bins, risk-coverage/AURC, and selective
    metrics at tau, for softmax(logits / T). Accuracy does not depend on T."""
    y = np.asarray(labels).reshape(-1)
    z = logits.astype(np.float64) / T
    s = sufficient_stats(z, y)
    m = metrics_from_stats(s)
    out = {k: m[k] for k in ("n", "accuracy", "macro_f1", "nll", "brier", "ece")}
    out["reliability"] = {"count": s["ece_count"].tolist(), "conf_sum": s["ece_conf"].tolist(),
                          "correct_sum": s["ece_correct"].tolist()}
    conf = np.exp(_log_softmax(z)).max(1)
    correct = z.argmax(1) == y
    out["risk_coverage"] = risk_coverage(conf, correct)
    if tau_info is not None:
        a = accepted(conf, tau_info)
        out["selective"] = {"coverage": float(a.mean()), "n_accepted": int(a.sum()), "n_flagged": int((~a).sum()),
                            "accuracy_accepted": float(correct[a].mean()) if a.any() else None,
                            "error_accepted": float(1 - correct[a].mean()) if a.any() else None,
                            "error_flagged": float(1 - correct[~a].mean()) if (~a).any() else None}
    return out


def federated_calibration_metrics(logit_parts, label_parts, T: float, tau_info: dict | None = None) -> dict:
    """Validation metrics of a federated model from summed client statistics (exact for accuracy,
    NLL, Brier, ECE, coverage); risk-coverage from the pooled ranking (descriptive, not a decision)."""
    stats = [sufficient_stats(z.astype(np.float64) / T, y) for z, y in zip(logit_parts, label_parts)]
    pooled = calibration_metrics(np.concatenate(logit_parts), np.concatenate(label_parts), T, tau_info)
    m = metrics_from_stats(merge_stats(stats))
    for k in ("n", "accuracy", "macro_f1", "nll", "brier", "ece"):
        assert abs(m[k] - pooled[k]) < 1e-9, k
    return pooled


def evaluate_frozen_logits(run_id: str, logits_path: str, key: str, labels_key: str, commit: str,
                           freeze_path, log_path) -> dict:
    """E3_TEST: metrics from archived test logits only, through the test lock.

    Requires `run_id` frozen with `test_logits_sha256` (SHA-256 of `logits_path`), `T` and, for M*,
    `tau`; refuses a second access. One log line per variant (the SHA-256 field holds the logits hash)."""
    from src.evaluate import append_test_log, check_test_access, frozen_items, sha256_file

    items = frozen_items(run_id, freeze_path)
    if items is None:
        raise PermissionError(f"test evaluation refused: {run_id} is not in {freeze_path}")
    sha = sha256_file(logits_path)
    if sha != items.get("test_logits_sha256"):
        raise PermissionError(f"test evaluation refused: {logits_path} differs from the frozen test logits")
    check_test_access(run_id, freeze_path, log_path)  # frozen + not already logged
    with np.load(logits_path) as zf:
        logits, labels = zf[key], zf[labels_key]
    res = {"T=1": calibration_metrics(logits, labels, 1.0, items.get("tau")),
           "T": calibration_metrics(logits, labels, items["T"], items.get("tau"))}
    append_test_log(log_path, run_id, commit, res["T"]["accuracy"], res["T"]["macro_f1"], None, sha)
    return res
