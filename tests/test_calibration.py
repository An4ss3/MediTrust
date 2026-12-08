"""Tests for src/calibration.py (CPU, NumPy only, synthetic logits)."""

import numpy as np
import pytest

from src import calibration as C
from src import evaluate as Ev

rng = np.random.default_rng(0)


def synthetic(n=4000, t_true=2.0, seed=0):
    r = np.random.default_rng(seed)
    z = r.normal(size=(n, 9)) * 3
    p = np.exp(z / t_true); p /= p.sum(1, keepdims=True)
    y = np.array([r.choice(9, p=pi) for pi in p])
    return z.astype(np.float32), y


Z, Y = synthetic()


def test_grid():
    assert len(C.T_GRID) == 400 and C.T_GRID[0] == pytest.approx(0.25) and C.T_GRID[-1] == pytest.approx(8.0)
    assert np.allclose(np.diff(np.log(C.T_GRID)), np.log(32) / 399)


def test_fit_recovers_temperature_and_improves_nll():
    f = C.fit_temperature([Z], [Y])
    assert f["T"] == pytest.approx(2.0, rel=0.1) and not f["on_grid_edge"]
    assert f["nll_at_T"] < f["nll_at_1"]
    nll = Ev.metrics_from_stats(Ev.sufficient_stats(Z / f["T"], Y))["nll"]
    assert nll == pytest.approx(f["nll_at_T"], rel=1e-6)


def test_federated_fit_weights_clients_by_images():
    """Unequal clients: summing NLL over all images equals pooled; averaging per-client means does not."""
    order = np.argsort(Y + rng.random(len(Y)) * 4)
    parts = [order[:300], order[300:1000], order[1000:]]
    fed = C.fit_temperature([Z[p] for p in parts], [Y[p] for p in parts])
    pooled = C.fit_temperature([Z], [Y])
    assert fed["T"] == pooled["T"] and fed["nll_at_T"] == pytest.approx(pooled["nll_at_T"], rel=1e-12)
    assert fed["n"] == len(Y) and fed["n_clients"] == 3
    means = np.mean([C.nll_sums(Z[p], Y[p]) / len(p) for p in parts], axis=0)
    assert C.T_GRID[int(np.argmin(means))] != pooled["T"]  # counter-example: unweighted mean of client NLLs


def test_accuracy_invariant_to_temperature():
    a = C.calibration_metrics(Z, Y, 1.0)
    b = C.calibration_metrics(Z, Y, 3.7)
    assert a["accuracy"] == b["accuracy"] and a["macro_f1"] == b["macro_f1"]
    # The confidence ranking (hence AURC) may change with T: only the argmax is invariant.
    assert 0 <= a["risk_coverage"]["aurc"] <= 1 and 0 <= b["risk_coverage"]["aurc"] <= 1


def test_tau_tenth_percentile_coverage_and_federation():
    conf = C.calibrated_confidence(Z, 2.0)
    t = C.fit_tau([conf])
    a = C.accepted(conf, t)
    assert a.mean() == pytest.approx(t["coverage_obtained"]) and a.sum() == t["n_accepted"]
    assert t["coverage_obtained"] >= 0.9 and t["coverage_obtained"] - 0.9 <= t["n_in_threshold_bin"] / len(conf) + 1e-12
    parts = [conf[:1234], conf[1234:]]
    assert C.fit_tau(parts) == t  # aggregated histogram = pooled
    assert t["tau"] == t["threshold_bin"] / 10_000
    # Exact 10th percentile within the bin width.
    assert abs(np.quantile(conf, 0.1) - t["tau"]) <= 1e-4


def test_tau_with_ties_reports_actual_coverage():
    conf = np.concatenate([np.full(950, 0.99995), np.linspace(0.5, 0.9, 50)])  # 95 % tied in one bin
    t = C.fit_tau([conf])
    assert t["threshold_bin"] == 9999 and t["n_in_threshold_bin"] == 950
    assert t["coverage_obtained"] == pytest.approx(0.95)  # not 90 %: ties at the threshold are all accepted
    allsame = C.fit_tau([np.full(100, 0.7)])
    assert allsame["coverage_obtained"] == 1.0 and allsame["n_in_threshold_bin"] == 100


def test_selective_metrics_and_aurc():
    z = np.array([[5, 0], [4, 0], [0, 3], [1, 0]], dtype=float)
    z = np.pad(z, ((0, 0), (0, 7)), constant_values=-50)
    y = np.array([0, 0, 0, 0])  # third image wrong, the lowest-confidence one correct
    rc = C.risk_coverage(C.calibrated_confidence(z, 1.0), z.argmax(1) == y)
    conf = C.calibrated_confidence(z, 1.0)  # order: 0 (5), 1 (4), 2 (3, wrong), 3 (1)
    assert rc["aurc"] == pytest.approx(np.mean([0, 0, 1 / 3, 1 / 4]))
    t = {"threshold_bin": int(C.conf_bin(np.array([conf[2]]))[0]), "bins": 10_000}
    m = C.calibration_metrics(z, y, 1.0, t)["selective"]
    assert m["n_accepted"] == 3 and m["n_flagged"] == 1 and m["error_flagged"] == 0.0
    assert m["error_accepted"] == pytest.approx(1 / 3)


def test_federated_metrics_equal_pooled():
    parts = [np.arange(0, 4000, 3), np.setdiff1d(np.arange(4000), np.arange(0, 4000, 3))]
    t = C.fit_tau([C.calibrated_confidence(Z, 2.0)])
    fed = C.federated_calibration_metrics([Z[p] for p in parts], [Y[p] for p in parts], 2.0, t)
    pooled = C.calibration_metrics(np.concatenate([Z[p] for p in parts]), np.concatenate([Y[p] for p in parts]), 2.0, t)
    assert fed["ece"] == pooled["ece"] and fed["selective"]["coverage"] == pooled["selective"]["coverage"]


def test_evaluate_frozen_logits_lock(tmp_path):
    path = tmp_path / "test_logits.npz"
    np.savez_compressed(path, labels=Y, **{"E2-DIR05-s0": Z})
    freeze, log = tmp_path / "freeze.json", tmp_path / "log.csv"
    tau = C.fit_tau([C.calibrated_confidence(Z, 2.0)])
    with pytest.raises(PermissionError):  # not frozen
        C.evaluate_frozen_logits("E3-E2-DIR05-s0", str(path), "E2-DIR05-s0", "labels", "c", freeze, log)
    Ev.freeze("E3-E2-DIR05-s0", {"T": 2.0, "tau": tau, "test_logits_sha256": "0" * 64}, "c", freeze)
    with pytest.raises(PermissionError):  # logits differ from the freeze
        C.evaluate_frozen_logits("E3-E2-DIR05-s0", str(path), "E2-DIR05-s0", "labels", "c", freeze, log)
    Ev.freeze("E3-ok", {"T": 2.0, "tau": tau, "test_logits_sha256": Ev.sha256_file(path)}, "c", freeze)
    assert not log.exists()
    r = C.evaluate_frozen_logits("E3-ok", str(path), "E2-DIR05-s0", "labels", "c", freeze, log)
    assert r["T"]["nll"] < r["T=1"]["nll"] and r["T"]["accuracy"] == r["T=1"]["accuracy"]
    assert "selective" in r["T"] and len(log.read_text().strip().splitlines()) == 2
    with pytest.raises(PermissionError):  # single access
        C.evaluate_frozen_logits("E3-ok", str(path), "E2-DIR05-s0", "labels", "c", freeze, log)
