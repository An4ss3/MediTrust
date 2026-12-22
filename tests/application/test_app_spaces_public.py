"""Steps 7.5 and 7.6, public part: payloads of the Trust & robustness and Federated learning spaces, from the public
JSON files of results/ only (no ONNX file, no checkpoint, no local examples needed). The learning curves need the
verified run summaries kept outside Git (D7-10): without them the payload has no curve and says why."""

import pytest

from app import api
from app.qr0 import QR0Store
from app.research_spaces import federated_payload, trust_payload
from app.results_store import ResultsStore

A = pytest.approx


@pytest.fixture(scope="module")
def trust(config):
    return trust_payload(QR0Store(config), ResultsStore(config))


@pytest.fixture(scope="module")
def fed(config, tmp_path_factory):
    return federated_payload(QR0Store(config), ResultsStore(config), tmp_path_factory.mktemp("no_histories"))


# ---------------------------------------------------------------- Trust & robustness (E3, E4, E6)
def test_selective_prediction_counts(trust):
    c = trust["calibration"]
    s = c["selective"]
    assert c["n"] == 7180 and c["tau"]["tau"] == A(0.9968, abs=5e-5)
    assert (s["n_accepted"], s["errors_accepted"]) == (5697, 46)
    assert (s["n_flagged"], s["errors_flagged"]) == (1483, 216)
    assert s["errors_all"] == 262 == s["errors_accepted"] + s["errors_flagged"]


def test_coverage_gaps_match_the_displayed_wording(trust):
    c = trust["calibration"]
    pp = lambda x: round(100 * x, 2)  # noqa: E731  (the interface rounds the displayed percentages, then subtracts)
    assert pp(c["selective"]["coverage"]) == 79.35 and pp(c["tau"]["coverage_obtained"]) == 90.13
    assert round(pp(c["tau"]["target_coverage"]) - pp(c["selective"]["coverage"]), 2) == 10.65
    assert round(pp(c["tau"]["coverage_obtained"]) - pp(c["selective"]["coverage"]), 2) == 10.78
    assert 100 * c["coverage_gap_to_target"] == A(10.65, abs=0.01)
    assert 100 * c["coverage_gap_to_validation"] == A(10.789, abs=0.001)


def test_three_evaluations_come_from_qr0(trust):
    rows = {r["qr0"]: (r["n_accepted"], r["errors_accepted"]) for r in trust["calibration"]["three_rows"]}
    assert rows == {"DIR05": (5697, 46), "FP32ONNX": (5696, 46), "INT8": (5697, 47)}


def test_reliability_bins_are_valid(trust):
    bins = trust["calibration"]["reliability"]
    assert sum(b["count"] for b in bins) == 7180
    assert all(0 <= b["acc"] <= 1 and 0 <= b["conf"] <= 1 for b in bins)


def test_robustness_values(trust):
    cv = trust["robustness"]["curves"]
    at = lambda k, m, e: dict(map(tuple, cv[k][m]))[e]  # noqa: E731
    assert at("m_fl", "pgd10x1", 4) == 0.0
    assert at("m_fl_at", "pgd10x1", 4) == A(0.6419, abs=5e-5)
    assert cv["m_fl"]["clean"]["accuracy"] == A(0.9635, abs=5e-5) and cv["m_fl_at"]["clean"]["accuracy"] == A(0.8876, abs=5e-5)
    assert trust["robustness"]["m_star"] == "E2-DIR05-s0"


def test_explanation_values(trust):
    rows = {r["run_id"]: r for r in trust["explanations"]["rows"]}
    p25 = lambda rid: rows[rid]["deletion"]["25"]["paired_guided_minus_random"]["mean"]  # noqa: E731
    assert p25("E6-E2-DIR05-s0") == A(-0.1274, abs=5e-5) and rows["E6-E2-DIR05-s0"]["H6a"] is False
    assert p25("E6-E4-FLAT-DIR05-s0") == A(0.1126, abs=5e-5) and rows["E6-E4-FLAT-DIR05-s0"]["H6a"] is True
    r18 = rows["E6-E1-R18-s0"]["sanity"]
    assert (r18["n_used"], r18["n"], r18["status"]) == (73, 100, "insufficient_pairs")


# ---------------------------------------------------------------- Federated learning (E1, E2)
def test_regimes_and_bootstrap(fed):
    means = {r["key"]: r["macro_f1"]["mean"] for r in fed["regimes"]}
    assert means == A({"DIR05": 0.9490, "IID": 0.9470, "CENT": 0.9422, "LOCAL": 0.8980}, abs=5e-5)
    loc, iid = fed["bootstrap"]["DIR05 - LOCAL"]["macro_f1"], fed["bootstrap"]["IID - DIR05"]["macro_f1"]
    assert loc["diff"] == A(0.0510, abs=5e-5) and loc["ci95"] == A([0.0476, 0.0544], abs=5e-5)
    assert iid["ci95"][0] < 0 < iid["ci95"][1] and iid["ci95"] == A([-0.0040, 0.0002], abs=5e-5)


def test_setup_and_communication(fed):
    st = fed["setup"]
    assert (st["k"], st["alpha"], st["rounds"], st["images_transferred"]) == (4, 0.5, 10, 0)
    assert st["communication_bytes_total"] == 2 * st["k"] * st["model_transfer_bytes"] * st["rounds"] == 1_768_370_880
    assert st["model_transfer_bytes"] == 22_104_636


def test_clients(fed):
    cl = fed["clients"]
    assert [c["n_train"] for c in cl] == [32289, 12034, 21126, 24547]
    assert all(sum(c["class_counts"]) == c["n_train"] and len(c["class_counts"]) == len(fed["classes"]) == 9 for c in cl)
    assert all(len(c["local_test"]["recall_per_class"]) == 9 for c in cl)


def test_no_curves_without_private_histories(fed):
    assert fed["curves"] is None and "outside the public repository" in fed["curves_note"]
    assert fed["sources"]["curves"] is None


# ---------------------------------------------------------------- Server functions (need the local artefacts)
def test_space_server_functions(svc):
    for fn in (api.trust_data, api.federated_data):
        r = fn(None)
        assert "error" not in r
