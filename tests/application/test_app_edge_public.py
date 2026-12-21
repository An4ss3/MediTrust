"""Step 7.4, public part: QR0 integrity in the application and the Edge AI payload, from the public JSON files of
results/ only (no ONNX file, no checkpoint, no local examples needed)."""

import hashlib
import json
import shutil
from dataclasses import replace

import pytest

from app.edge_space import edge_payload, short_cpu
from app.errors import ArtifactError
from app.qr0 import PUBLISHED_QR0_SHA256, QR0Store
from app.results_store import ResultsStore


@pytest.fixture()
def repo_copy(config, tmp_path):
    root = tmp_path / "repo"
    shutil.copytree(config.results_dir, root / "results", ignore=shutil.ignore_patterns("figures", "*.png"))
    return root, replace(config, repo_root=root)


def _table_path(root):
    return root / "results" / "QR0" / "QR0_table.json"


def _edit_table(root, fn):
    p = _table_path(root)
    t = json.loads(p.read_bytes())
    fn(t)
    p.write_bytes((json.dumps(t, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def payload(config):
    return edge_payload(QR0Store(config), ResultsStore(config))


# ---------------------------------------------------------------- QR0 integrity
def test_published_table_is_accepted(config):
    assert hashlib.sha256((config.results_dir / "QR0" / "QR0_table.json").read_bytes()).hexdigest() == PUBLISHED_QR0_SHA256
    assert QR0Store(config).stability()["status_changes"]["value"] == 139


def test_edited_count_is_refused(repo_copy):
    root, cfg = repo_copy
    new = _edit_table(root, lambda t: t["decision_stability_E5"]["status_changes"].update(value=140))
    with pytest.raises(ArtifactError, match="differs from the published version"):
        QR0Store(cfg).table()
    # even with a matching reference, the counts no longer add up
    with pytest.raises(ArtifactError, match="decision-stability counts"):
        QR0Store(cfg, expected_sha256=new).table()


def test_source_removed_from_inputs_is_refused(repo_copy):
    root, cfg = repo_copy
    new = _edit_table(root, lambda t: t["inputs"].pop("results/E5_test_summary.json"))
    with pytest.raises(ArtifactError, match="differs from the published version"):
        QR0Store(cfg).table()
    with pytest.raises(ArtifactError, match="cites sources that it does not list"):
        QR0Store(cfg, expected_sha256=new).table()


def test_stale_source_is_refused(repo_copy):
    root, cfg = repo_copy
    src = root / "results" / "E5_test_summary.json"
    src.write_bytes(src.read_bytes() + b"\n")
    with pytest.raises(ArtifactError, match="older than its source results/E5_test_summary.json"):
        QR0Store(cfg).table()


def test_review_mode_is_refused(repo_copy):
    root, cfg = repo_copy
    new = _edit_table(root, lambda t: t.update(mode="review"))
    with pytest.raises(ArtifactError, match="differs from the published version"):
        QR0Store(cfg).table()
    with pytest.raises(ArtifactError, match="publication mode"):
        QR0Store(cfg, expected_sha256=new).table()


def test_missing_table_gives_a_usable_message(repo_copy):
    root, cfg = repo_copy
    _table_path(root).unlink()
    with pytest.raises(ArtifactError, match="QR0 table is missing") as e:
        QR0Store(cfg).table()
    assert "results/QR0/QR0_table.json" in e.value.user_message


def test_stability_counts_match_accepted_images(config):
    q = QR0Store(config)
    s = q.stability()
    n8 = q.cell("reliability.n_accepted_at_tau.INT8.seed_0")["value"]
    n32 = q.cell("reliability.n_accepted_at_tau.FP32ONNX.seed_0")["value"]
    a2f, f2a = s["accepted_to_flagged"]["value"], s["flagged_to_accepted"]["value"]
    assert a2f + f2a == s["status_changes"]["value"] == 139
    assert f2a - a2f == n8 - n32 == s["net_change_accepted"]["value"] == 1
    assert (a2f, f2a, n32, n8) == (69, 70, 5696, 5697)


# ---------------------------------------------------------------- Edge AI payload
def test_bench_size_read_from_the_freeze(payload, config):
    fz = {e["run_id"]: e["items"] for e in json.loads((config.results_dir / "freeze.json").read_bytes())}
    assert payload["bench"]["n_images"] == len(fz["E5-decision"]["bench_indices"]) == 50
    assert payload["bench"]["n_images_source"]["field"] == "E5-decision.bench_indices"


@pytest.mark.parametrize("session", ["local-pc_session2", "local-pc_session1", "colab-cpu"])
@pytest.mark.parametrize("threads", ["0", "1"])
def test_six_session_thread_combinations(payload, config, session, threads):
    f = "colab-cpu/E5_latency_colab-cpu.json" if session == "colab-cpu" else f"{session}/E5_latency_local-pc.json"
    raw = json.loads((config.results_dir / "E5_benchmark" / f).read_bytes())
    s = next(x for x in payload["sessions"] if x["key"] == session)
    for m, rid in (("fp32", "E5-E2-DIR05-s0-fp32"), ("int8", "E5-E2-DIR05-s0-dynamic")):
        d = s["latency"][m][f"t{threads}"]
        assert d["p50_ms"] == raw["latency"][rid][threads]["p50_ms"] and d["p95_ms"] == raw["latency"][rid][threads]["p95_ms"]
        assert d["source_p50"]["field"] == f"latency.{rid}.{threads}.p50_ms"
        assert d["source_p95"]["field"] == f"latency.{rid}.{threads}.p95_ms"
    assert s["speedup"][f"t{threads}"]["value"] == raw["speedup_p50_fp32_over_int8"]["E5-E2-DIR05-s0-dynamic"][threads]


def test_reference_values_for_the_demo(payload):
    s2 = next(x for x in payload["sessions"] if x["key"] == "local-pc_session2")
    assert round(s2["latency"]["int8"]["t0"]["p50_ms"], 2) == 5.23 and round(s2["latency"]["int8"]["t1"]["p50_ms"], 2) == 12.34


def test_test_metrics_do_not_depend_on_the_selection(payload):
    for r in payload["performance"]:
        for m in ("fp32", "int8"):
            assert r[m]["source"]["split"].startswith("test (7,180 images")
    assert all("performance" not in s and "size" not in s for s in payload["sessions"])
    cells = [r[m]["source"]["qr0_cell"] for r in payload["performance"] for m in ("fp32", "int8")]
    assert all(c.split(".")[0] in ("performance", "reliability") for c in cells)
    assert not any(k in payload for k in ("robustness", "interpretability", "attacks", "deletion", "sanity"))


def test_session_names_and_statuses(payload):
    assert [s["label"] for s in payload["sessions"]] == ["Local · Session 2", "Local · Session 1", "Colab CPU"]
    assert [s["status"] for s in payload["sessions"]] == ["reference", "sensitivity", "separate"]
    assert "after the measurements" in payload["sessions"][0]["status_text"]


def test_short_cpu_names(payload):
    assert short_cpu("13th Gen Intel(R) Core(TM) i7-13650HX") == "i7-13650HX"
    assert short_cpu("Intel(R) Xeon(R) CPU @ 2.20GHz") == "Xeon 2.20 GHz"
    assert {s["hardware"]["cpu_short"] for s in payload["sessions"]} == {"i7-13650HX", "Xeon 2.20 GHz"}


def test_r18_dynamic_quantisation_share(payload):
    v = next(x for x in payload["variants"] if x["run_id"] == "E5-E1-R18-s0-dynamic")
    assert v["quantized_ops"] == {"MatMulInteger": 1} and v["int8_weight_share"] < 0.001
    assert round(v["bytes"] / 1e6, 2) == 44.71


def test_interface_wording():
    from app.ui import renderer

    js = renderer()
    assert "Predicted class changed for" in js and "classes changed" not in js
    assert "95% CI [" in js and "pp" in js and "(point estimate)" in js
    assert "edge-threads" in js and "saveEdge" in js
    assert "ONNX only · Batch 1 · " in js and "validation images" in js
    assert "end-to-end latency of the application was not benchmarked" in js
    assert "they say nothing about the INT8 graph" in js
    assert "only covers MatMul and Gemm" in js
