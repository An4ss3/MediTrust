"""CPU tests of src/edge.py (E5). Random-weight models and synthetic images only: no checkpoint, no real data."""

import csv
import json

import numpy as np
import pytest
import torch

pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

from src import edge as E
from src.evaluate import freeze, logged_runs
from src.models import build_model


def _images(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 64, 64, 3), dtype=np.uint8)


@pytest.fixture(scope="module", params=["R18", "DEIT"])
def exported(request, tmp_path_factory):
    d = tmp_path_factory.mktemp(request.param)
    torch.manual_seed(0)
    model = build_model(request.param, pretrained=False).eval()
    raw, pre = d / "raw.onnx", d / "fp32.onnx"
    io = E.export_fp32(model, raw, pre)
    return request.param, model, raw, pre, io, d


def test_input_contract():
    x = E.to_input(_images(2))
    assert x.dtype == np.float32 and x.shape == (2, 3, 64, 64) and x.flags["C_CONTIGUOUS"]
    assert 0.0 <= x.min() and x.max() <= 1.0
    u = _images(1)
    assert np.allclose(x[:1, 0], E.to_input(u)[:, 0]) and np.isclose(E.to_input(u)[0, 2, 5, 7], u[0, 5, 7, 2] / 255.0)


def test_export_contract_parity_and_hashes(exported):
    name, model, raw, pre, io, d = exported
    assert io["pre"]["input"] == ["image", ["batch", 3, 64, 64]] and io["pre"]["output"] == ["logits", ["batch", 9]]
    assert ("", 17) in [tuple(o) for o in io["pre"]["opset"]] or ("ai.onnx", 17) in [tuple(o) for o in io["pre"]["opset"]]
    info = E.graph_info(pre)
    assert info["ops"].get("Resize") == 1 and info["external_data"] == []          # Resize and normalisation inside
    imgs = _images(6)
    ref = E.torch_logits(model, imgs)
    p = E.parity(ref, E.onnx_logits(pre, imgs))
    assert p["passed"] and p["max_abs_logit_diff"] < 1e-3 and p["argmax_agreement"] == 1.0
    assert E.model_files_sha256(pre) == {"fp32.onnx": E.file_sha256(pre)}
    assert E.make_session(pre).get_providers() == ["CPUExecutionProvider"]
    seven = E.onnx_logits(pre, _images(7, 9))
    one = E.onnx_logits(pre, _images(7, 9)[3:4])
    assert seven.shape == (7, 9) and np.allclose(seven[3], one[0], atol=1e-5)   # batch dimension really dynamic


def test_parity_detects_failures():
    a = np.zeros((4, 9), np.float32); a[:, 0] = 1
    b = a.copy(); b[0, 0] += 2e-3
    assert not E.parity(a, b)["passed"]
    c = a.copy(); c[1] = 0; c[1, 3] = 1
    assert not E.parity(a, c)["passed"] and E.parity(a, a)["passed"]


def test_static_and_dynamic_quantization(exported):
    name, model, raw, pre, io, d = exported
    train, y = _images(90, 1), np.arange(90) % 9
    idx = E.calibration_indices(y, n=36)
    out = {}
    for method in ("static", "dynamic"):
        q = d / f"{method}.onnx"
        r = E.quantize(pre, q, method, train, idx)
        info = E.graph_info(q, fp32_reference=pre)
        out[method] = info
        z = E.onnx_logits(q, _images(4))
        assert z.shape == (4, 9) and np.isfinite(z).all()
        assert r["params"]["op_types"] == (E.STATIC_OPS if method == "static" else E.DYNAMIC_OPS)
    assert out["static"]["quantized_ops"] and out["static"]["ops"].get("QuantizeLinear", 0) > 0
    assert out["static"]["share_of_fp32_weight_elements_in_int8"] > 0.9
    assert out["dynamic"]["ops"].get("MatMulInteger", 0) >= 1 and "Softmax" not in str(out["dynamic"]["quantized_ops"])
    note = E.dynamic_coverage_note(out["dynamic"])
    if name == "R18":   # only the classifier is quantized: flagged, not presented as a full quantization
        assert note is not None and out["dynamic"]["share_of_fp32_weight_elements_in_int8"] < 0.01
    else:
        assert note is None and out["dynamic"]["share_of_fp32_weight_elements_in_int8"] > 0.9
        assert out["dynamic"]["ops"].get("LayerNormalization", 0) > 0 and out["dynamic"]["ops"].get("Softmax", 0) > 0


def test_percentile_option_runs(exported):
    name, model, raw, pre, io, d = exported
    r = E.quantize(pre, d / "pct.onnx", "static", _images(18, 2), np.arange(18), calibration="Percentile")
    assert r["params"]["calibration"] == "Percentile" and r["params"]["percentile"] == 99.999


def test_calibration_indices_stratified_and_reproducible():
    y = np.random.default_rng(3).choice(9, 5000, p=np.r_[np.full(8, 0.1), 0.2])
    a, b = E.calibration_indices(y), E.calibration_indices(y)
    assert np.array_equal(a, b) and len(a) == 512 and len(set(a)) == 512 and np.all(np.diff(a) > 0)
    counts = np.bincount(y[a], minlength=9)
    expected = np.bincount(y, minlength=9) / len(y) * 512
    assert counts.sum() == 512 and np.all(np.abs(counts - expected) < 1)


def test_choose_static_rule():
    assert E.choose_static(0.95, 0.945)["chosen"] == "MinMax"
    r = E.choose_static(0.95, 0.93)
    assert r["chosen"] is None and r["needs"] == "Percentile"
    assert E.choose_static(0.95, 0.93, 0.94)["chosen"] == "Percentile"
    assert E.choose_static(0.95, 0.93, 0.93)["chosen"] == "MinMax"        # tie keeps MinMax
    assert E.choose_static(0.95, 0.93, 0.92)["chosen"] == "MinMax"


def test_paired_bootstrap_and_hypotheses():
    rng = np.random.default_rng(0)
    y = np.arange(900) % 9
    z = rng.normal(size=(900, 9)); z[np.arange(900), y] += 3
    z2 = z.copy(); z2[:5] = z2[:5, ::-1]                                    # 5 changed predictions
    b = E.paired_bootstrap(y, z, z2)
    assert b == E.paired_bootstrap(y, z, z2) and b["n_boot"] == 1000 and b["seed"] == 0
    assert b["agreement"]["point"] <= 1 and b["agreement"]["ci95"][0] <= b["agreement"]["point"] <= b["agreement"]["ci95"][1]
    same = E.paired_bootstrap(y, z, z)
    assert same["agreement"]["point"] == 1.0 and same["macro_f1_loss"]["point"] == 0.0
    h = E.hypotheses(4000, 1000, same, "E5-E1-R18-s0-static")
    assert h["H5a"]["supported"] and h["H5b"]["supported"] and h["H5b"]["ci_upper_below"] and h["H5d"]["supported"]
    h2 = E.hypotheses(4000, 1500, b, "E5-E1-DEIT-s0-dynamic")
    assert not h2["H5a"]["supported"] and "H5b" not in h2
    edge = {"agreement": {"point": 0.99, "ci95": [0.98, 1.0]}, "macro_f1_loss": {"point": 0.01, "ci95": [0, 0.02]}}
    h3 = E.hypotheses(3000, 1000, edge, "E5-E1-R18-s0-static")
    assert h3["H5a"]["supported"] and not h3["H5d"]["supported"] and not h3["H5b"]["supported"]   # strict inequalities


def test_metrics_with_temperatures_and_selective():
    rng = np.random.default_rng(1)
    y = np.arange(90) % 9
    z = rng.normal(size=(90, 9)); z[np.arange(90), y] += 4
    m = E.classification_metrics(z, y, 1.2, 0.9, {"tau": 0.9, "threshold_bin": 9000, "bins": 10000})
    assert {"accuracy", "macro_f1", "auroc_macro", "calibration_T_fp32", "calibration_T_int8"} <= set(m)
    assert m["calibration_T_fp32"]["ece"] != m["calibration_T_int8"]["ece"]
    s = E.selective_detail(z, y, 1.2, {"tau": 0.9, "threshold_bin": 9000, "bins": 10000})
    assert s["n_accepted"] + s["n_flagged"] == 90 and s["errors_accepted"] + s["errors_flagged"] == int((z.argmax(1) != y).sum())


def test_latency_protocol(exported):
    name, model, raw, pre, io, d = exported
    r = E.latency(pre, _images(3), threads=1, warmup=2, runs=5)
    assert r["runs"] == 5 and len(r["durations_ns"]) == 5 and all(t > 0 for t in r["durations_ns"])
    assert r["p50_ms"] <= r["p95_ms"]
    assert np.array_equal(E.bench_indices(10004), E.bench_indices(10004)) and len(E.bench_indices(10004)) == 50


def test_cpu_report_separates_vnni_flags():
    rep = E.cpu_report()
    assert rep["onnxruntime"] and rep["logical_cores"] >= 1
    f = rep["cpuid_flags"]
    assert "error" in f or {"avx2", "avx512f", "avx_vnni", "avx512_vnni"} <= set(f)


def test_config_hash_stable():
    assert E.config_sha256() == E.config_sha256(json.loads(json.dumps(E.E5_CONFIG)))
    assert len(E.VARIANTS) == 8 and sum(v[3] == "fp32" for v in E.VARIANTS) == 3
    assert [v[3] for v in E.VARIANTS if v[1] == "E2-DIR05-s0"] == ["fp32", "dynamic"]


# --------------------------------------------------------------------------- #
# Locked, resumable test evaluation
# --------------------------------------------------------------------------- #

@pytest.fixture
def test_env(exported, tmp_path):
    name, model, raw, pre, io, d = exported
    fz, log = tmp_path / "freeze.json", tmp_path / "test_log.csv"
    sha = E.file_sha256(pre)
    freeze("E5-X-fp32", {"checkpoint_sha256": sha}, "abc", fz)
    frozen = {"onnx_sha256": sha, "config_sha256": E.config_sha256(), "T_fp32": 1.1, "T_int8": None,
              "tau": {"tau": 0.9, "threshold_bin": 9000, "bins": 10000}}
    kw = dict(onnx_path=pre, frozen=frozen, images_u8=_images(12, 4), labels=np.arange(12) % 9, out_dir=tmp_path / "out",
              commit="abc", platform_label="colab-cpu", freeze_path=fz, log_path=log)
    return kw, tmp_path


def _rows(p):
    return list(csv.DictReader(open(p, newline="", encoding="utf-8")))


def test_run_test_variant_locked_once(test_env):
    kw, tmp = test_env
    r = ex = E.run_test_variant("E5-X-fp32", **kw)
    assert r["metrics"]["n"] == 12 and "selective_T_fp32" in r
    rows = _rows(kw["log_path"])
    assert [x["run_id"] for x in rows] == ["E5-X-fp32"] and rows[0]["checkpoint_sha256"] == kw["frozen"]["onnx_sha256"]
    with np.load(tmp / "out" / "E5-X-fp32" / "logits.npz") as z:
        assert z["logits"].shape == (12, 9) and np.array_equal(z["labels"], np.arange(12) % 9)
    calls = []
    again = E.run_test_variant("E5-X-fp32", **{**kw, "hook": calls.append})
    assert again == json.loads(json.dumps(ex)) and calls == [] and len(_rows(kw["log_path"])) == 1
    (tmp / "out" / "E5-X-fp32" / "result.json").unlink()
    with pytest.raises(PermissionError):
        E.run_test_variant("E5-X-fp32", **kw)


def test_run_test_variant_refusals(test_env, tmp_path):
    kw, tmp = test_env
    with pytest.raises(PermissionError):
        E.run_test_variant("E5-NOT-FROZEN", **kw)                                   # not in the freeze
    other = tmp / "other.onnx"; other.write_bytes(b"x")
    with pytest.raises(PermissionError):
        E.run_test_variant("E5-X-fp32", **{**kw, "onnx_path": other})               # file differs from the freeze
    assert not kw["log_path"].exists() or "E5-X-fp32" not in logged_runs(kw["log_path"])
    assert not (tmp / "out" / "E5-X-fp32" / "logits.npz").exists()


def test_run_test_variant_resume_and_tamper(test_env):
    kw, tmp = test_env

    def stop(stage):
        if stage == "metrics":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        E.run_test_variant("E5-X-fp32", **{**kw, "hook": stop})
    d = tmp / "out" / "E5-X-fp32"
    assert (d / "logits.npz").exists() and not (d / "result.json").exists() and not kw["log_path"].exists()
    sha = E.file_sha256(d / "logits.npz")
    with pytest.raises(PermissionError):
        E.run_test_variant("E5-X-fp32", **{**kw, "platform_label": "local-pc"})       # other platform: refused
    calls = []
    E.run_test_variant("E5-X-fp32", **{**kw, "hook": calls.append})
    assert calls == ["metrics"] and E.file_sha256(d / "logits.npz") == sha            # logits not recomputed
    assert len(_rows(kw["log_path"])) == 1


def test_run_test_variant_tampered_logits_refused(test_env):
    kw, tmp = test_env
    with pytest.raises(KeyboardInterrupt):
        E.run_test_variant("E5-X-fp32", **{**kw, "hook": lambda s: (_ for _ in ()).throw(KeyboardInterrupt) if s == "metrics" else None})
    p = tmp / "out" / "E5-X-fp32" / "logits.npz"
    with np.load(p) as z:
        a = {k: z[k] for k in z.files}
    a["logits"][0, 0] += 1
    np.savez_compressed(p, **a)
    with pytest.raises(PermissionError):
        E.run_test_variant("E5-X-fp32", **kw)
    assert not kw["log_path"].exists()


def test_run_test_variant_saved_not_logged(test_env):
    kw, tmp = test_env
    res = E.run_test_variant("E5-X-fp32", **{**kw, "locked": False})
    assert not kw["log_path"].exists()
    calls = []
    again = E.run_test_variant("E5-X-fp32", **{**kw, "hook": calls.append})
    assert calls == [] and again == json.loads(json.dumps(res)) and [r["run_id"] for r in _rows(kw["log_path"])] == ["E5-X-fp32"]


# --------------------------------------------------------------------------- #
# Memory-saving paths: identical results
# --------------------------------------------------------------------------- #

def test_read_npz_member_rows_identical(tmp_path):
    a = np.random.default_rng(0).integers(0, 256, (37, 4, 4, 3), dtype=np.uint8)
    y = np.arange(37, dtype=np.int64)
    for compressed in (True, False):
        p = tmp_path / f"d{compressed}.npz"
        (np.savez_compressed if compressed else np.savez)(p, train_images=a, train_labels=y)
        rows = np.array([0, 3, 4, 20, 36])
        assert np.array_equal(E.read_npz_member(p, "train_images", rows, chunk_rows=4), a[rows])
        assert np.array_equal(E.read_npz_member(p, "train_images"), a)
        assert np.array_equal(E.read_npz_member(p, "train_labels"), y)
        assert E.npz_member_shape(p, "train_images")[0] == (37, 4, 4, 3)
        with pytest.raises(ValueError):
            E.read_npz_member(p, "train_images", np.array([3, 1]))


def _digest(path):
    import hashlib
    import onnx
    m = onnx.load(str(path))
    return hashlib.sha256(repr((sorted((i.name, onnx.numpy_helper.to_array(i).tobytes()) for i in m.graph.initializer),
                                [(n.op_type, list(n.input)) for n in m.graph.node])).encode()).hexdigest()


def test_percentile_low_memory_identical_to_onnxruntime(exported):
    from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType, quantize_static
    name, model, raw, pre, io, d = exported

    class R(E.CalibrationReader, CalibrationDataReader):
        pass

    cal = _images(24, 7)
    stock = d / "stock_pct.onnx"
    quantize_static(str(pre), str(stock), R(cal, np.arange(24), batch=8), quant_format=QuantFormat.QDQ,
                    activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True, reduce_range=False,
                    calibrate_method=CalibrationMethod.Percentile, op_types_to_quantize=E.STATIC_OPS,
                    extra_options={"CalibPercentile": E.PERCENTILE})
    low = d / "low_pct.onnx"
    E.quantize(pre, low, "static", cal, np.arange(24), calibration="Percentile")
    x = _images(5, 8)
    assert _digest(stock) == _digest(low) and np.array_equal(E.onnx_logits(stock, x, 1), E.onnx_logits(low, x, 1))


def test_quantize_isolated_identical_and_guarded(exported):
    name, model, raw, pre, io, d = exported
    cal = _images(16, 9)
    a, b = d / "in.onnx", d / "iso.onnx"
    E.quantize(pre, a, "static", cal, np.arange(16))
    r = E.quantize_isolated(pre, b, "static", cal, np.arange(16), min_available_gb=0.05)
    assert _digest(a) == _digest(b) and r["memory"]["child_peak_rss_gb"] > 0
    with pytest.raises(MemoryError):
        E.quantize_isolated(pre, d / "never.onnx", "static", cal, np.arange(16), limit_gb=0.01)


def test_mem_report_and_guard():
    r = E.mem_report("test", echo=False)
    assert r["rss_gb"] > 0 and r["total_gb"] > 0 and r["available_gb"] > 0
    with pytest.raises(MemoryError):
        E.mem_guard("test", limit_gb=0.0)


def test_onnx_batch_dimension_dynamic_and_tracer_warning_harmless(exported):
    """The TracerWarning of the DeiT export comes from timm's patch-embedding size check (H == 224), always true
    after the internal Resize; the batch dimension stays dynamic: FP32 logits are identical for batch 1, 2, 7, 64."""
    name, model, raw, pre, io, d = exported
    x = _images(64, 10)
    ref = E.onnx_logits(pre, x, 64)
    for b in (1, 2, 7):
        assert np.array_equal(E.onnx_logits(pre, x, b), ref)
