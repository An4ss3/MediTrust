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


# --------------------------------------------------------------------------- #
# Strategy B: T4 reference, CPU lock, resumable pipeline, diagnostics, projection
# --------------------------------------------------------------------------- #

TAU = {"tau": 0.9968, "threshold_bin": 9968, "bins": 10000}


def test_onnx_logits_timing_and_threads_identical(exported):
    name, model, raw, pre, io, d = exported
    x = _images(9, 11)
    t = {}
    z0 = E.onnx_logits(pre, x, 4, 0, timing=t)
    assert set(t) == {"session_s", "inference_s", "n", "batch", "threads"} and t["n"] == 9 and t["batch"] == 4
    for th in (1, 2):
        assert np.array_equal(E.onnx_logits(pre, x, 4, th), z0)                    # intra-op threads: bit-identical


def test_run_test_variant_eval_settings_recorded_and_checked(test_env):
    kw, tmp = test_env
    with pytest.raises(KeyboardInterrupt):
        E.run_test_variant("E5-X-fp32", **{**kw, "eval_batch": 1, "eval_threads": 1,
                                           "hook": lambda s: (_ for _ in ()).throw(KeyboardInterrupt) if s == "metrics" else None})
    man = json.load(open(tmp / "out" / "E5-X-fp32" / "manifest.json", encoding="utf-8"))
    assert man["ident"]["eval_batch"] == 1 and man["ident"]["eval_threads"] == 1
    with pytest.raises(PermissionError):
        E.run_test_variant("E5-X-fp32", **kw)                                       # other batch / threads: refused


def test_strict_fp32_state_and_refusal(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        s = E.cuda_strict_fp32()
        assert all(s[k] == v for k, v in E.STRICT_FP32_STATE.items()) and s["amp"] is False
        E.check_strict_fp32()
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError):
            E.check_strict_fp32()
        torch.backends.cuda.matmul.allow_tf32 = False
        monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG")
        with pytest.raises(RuntimeError):
            E.check_strict_fp32()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False


def test_gpu_cpu_check_criterion():
    a = np.random.default_rng(0).normal(size=(10, 9)).astype(np.float32)
    assert E.gpu_cpu_check(a, a.copy())["passed"]
    b = a.copy(); b[3, 0] += 1e-4                                                    # strictly below 1e-4 required
    r = E.gpu_cpu_check(a, b)
    assert not r["passed"] and r["worst_row"] == 3
    c = a.copy(); c[5] = 0; c[5, (a[5].argmax() + 1) % 9] = 1
    assert E.gpu_cpu_check(a, c)["n_argmax_disagreements"] >= 1 and not E.gpu_cpu_check(a, c)["passed"]


def test_torch_ref_save_load_and_tamper(tmp_path):
    z = np.random.default_rng(1).normal(size=(12, 9)).astype(np.float32)
    y, idx = np.arange(12) % 9, np.arange(12)
    meta = {"source_checkpoint_sha256": "c" * 64, "numerics_strict": E.STRICT_FP32_STATE, "batch": 64}
    E.save_torch_ref(tmp_path, "S", z, y, idx, {**meta, "seconds_synchronised": 1.5})
    got, man, mh = E.load_torch_ref(tmp_path, "S", y, idx, meta)
    assert np.array_equal(got, z) and man["n"] == 12 and mh == E.file_sha256(tmp_path / "S" / "manifest.json")
    for bad in ({"labels": (y + 1) % 9}, {"indices": idx[::-1].copy()}):
        with pytest.raises(PermissionError):
            E.load_torch_ref(tmp_path, "S", bad.get("labels", y), bad.get("indices", idx), meta)
    with pytest.raises(PermissionError):
        E.load_torch_ref(tmp_path, "S", y, idx, {**meta, "batch": 32})               # provenance differs
    with pytest.raises(PermissionError):
        E.load_torch_ref(tmp_path, "OTHER", y, idx, meta)                             # missing
    p = tmp_path / "S" / "logits.npz"
    np.savez_compressed(p, logits=z + 1, labels=y, indices=idx)
    with pytest.raises(PermissionError):
        E.load_torch_ref(tmp_path, "S", y, idx, meta)                                 # modified file


def test_cpu_lock_and_attempts_log(tmp_path):
    env = E.cpu_report()
    lock = E.cpu_lock(env)
    assert lock["eval_batch"] == E.EVAL_BATCH and lock["eval_intra_op_num_threads"] == E.EVAL_THREADS
    assert lock["providers"] == ["CPUExecutionProvider"] and lock["onnxruntime"] == E.ORT_VERSION
    log = tmp_path / "attempts.jsonl"
    E.check_cpu_lock(lock, E.cpu_lock(env), log, "E5_TEST", "colab-cpu")
    other = json.loads(json.dumps(env))
    other["cpuid_flags"] = {**other["cpuid_flags"], "avx512_vnni": not other["cpuid_flags"].get("avx512_vnni")}
    with pytest.raises(PermissionError, match="CPU lock"):
        E.check_cpu_lock(lock, E.cpu_lock(other), log, "E5_TEST", "colab-cpu")
    with pytest.raises(PermissionError):
        E.check_cpu_lock(lock, E.cpu_lock(env, eval_batch=256), log)                 # scientific batch is locked too
    lines = [json.loads(line) for line in open(log, encoding="utf-8")]
    assert [x["compatible"] for x in lines] == [True, False, False] and lines[1]["differences"][0]["field"] == "cpuid_flags"


def test_step_store_resume_context_and_tamper(tmp_path):
    st = E.StepStore(tmp_path / "state", {"a": 1}, base=tmp_path)
    calls = []

    def make():
        calls.append(1)
        p = tmp_path / "f.bin"; p.write_bytes(b"abc")
        return [p], {"x": (1, 2)}

    e = st.run("k", make)
    assert e["data"] == {"x": [1, 2]} and list(e["files"]) == ["f.bin"]
    st2 = E.StepStore(tmp_path / "state", {"a": 1}, base=tmp_path)
    assert st2.run("k", make) == e and calls == [1] and st2.resumed == ["k"]
    with pytest.raises(PermissionError):
        E.StepStore(tmp_path / "state", {"a": 2}, base=tmp_path)                      # other context: no resume
    (tmp_path / "f.bin").write_bytes(b"abd")
    with pytest.raises(PermissionError):
        E.StepStore(tmp_path / "state", {"a": 1}, base=tmp_path).run("k", make)        # modified file: stop
    (tmp_path / "f.bin").unlink()
    with pytest.raises(PermissionError):
        E.StepStore(tmp_path / "state", {"a": 1}, base=tmp_path).get("k")              # missing file: stop


@pytest.fixture
def host_ram_independent(monkeypatch):
    """Pipeline tests must not depend on the free RAM of the host: the memory guards keep running with a 0.05 GB floor."""
    guard, qi = E.mem_guard, E.quantize_isolated
    monkeypatch.setattr(E, "mem_guard", lambda label, limit_gb=E.MEM_LIMIT_GB, min_available_gb=0.05: guard(label, limit_gb, 0.05))
    monkeypatch.setattr(E, "quantize_isolated", lambda *a, **k: qi(*a, **{**k, "min_available_gb": 0.05}))


def _pipeline_inputs():
    torch.manual_seed(3)
    m = build_model("R18", pretrained=False).eval()
    variants = [("E5-S1-fp32", "S1", "R18", "fp32"), ("E5-S1-static", "S1", "R18", "static"), ("E5-S1-dynamic", "S1", "R18", "dynamic")]
    sources = {"S1": {"path": "-", "sha256": "s" * 64, "model": "R18", "T": 1.3, "tau": None}}
    return m, variants, sources, _images(10, 21), np.arange(10) % 9, _images(8, 22)


def test_build_and_validate_resume_identical(tmp_path, monkeypatch, host_ram_independent):
    m, variants, sources, x, y, cal = _pipeline_inputs()
    monkeypatch.setattr(E, "STATIC_LOSS_THRESHOLD", -1.0)                           # force the Percentile path
    kw = dict(load_model=lambda s: m, variants=variants)

    def run(d, hook=None, ctx=None):
        st = E.StepStore(d / "state", ctx or {"c": 1}, base=d)
        return E.build_and_validate(sources, x, y, cal, d / "onnx", st, hook=hook, **kw), st

    (ra, ta), sa = run(tmp_path / "A")
    assert ra["E5-S1-static"]["static_choice"]["percentile_tried"] and ra["E5-S1-fp32"]["parity"]["passed"]

    def stop(key):
        if key == "int8_val:E5-S1-static:Percentile":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run(tmp_path / "B", stop)
    (rb, tb), sb = run(tmp_path / "B")
    assert {"export:S1", "torch_cpu:S1", "fp32_val:S1", "quant:E5-S1-static:MinMax", "int8_val:E5-S1-static:MinMax",
            "quant:E5-S1-static:Percentile"} <= set(sb.resumed)
    assert sb.computed[0] == "int8_val:E5-S1-static:Percentile" and "export:S1" not in sb.computed
    assert tb == {k: v for k, v in tb.items()} and tb["S1/export"] == json.load(open(tmp_path / "B" / "state" / "state.json"))["steps"]["export:S1"]["seconds"]
    for v in ra:
        assert np.array_equal(ra[v]["val_logits"], rb[v]["val_logits"]), v
        assert ra[v]["val_metrics"] == rb[v]["val_metrics"] and ra[v]["compatible"] == rb[v]["compatible"]
    assert ra["E5-S1-static"]["static_choice"] == rb["E5-S1-static"]["static_choice"]
    (rc, _), sc = run(tmp_path / "B")                                               # complete: nothing recomputed
    assert sc.computed == [] and all(np.array_equal(rc[v]["val_logits"], rb[v]["val_logits"]) for v in rb)
    final = tmp_path / "B" / "onnx" / "E5-S1-static.onnx"
    final.write_bytes(final.read_bytes() + b"x")
    with pytest.raises(PermissionError):
        run(tmp_path / "B")                                                          # modified final file: stop
    with pytest.raises(PermissionError):
        run(tmp_path / "B", ctx={"c": 2})                                            # other context: refused


def test_build_and_validate_failure_recorded_not_retried(tmp_path, monkeypatch, host_ram_independent):
    m, variants, sources, x, y, cal = _pipeline_inputs()
    real, calls = E.quantize_isolated, []

    def q(pre, out, method, *a, **k):
        calls.append(method)
        if method == "dynamic":
            raise RuntimeError("simulated failure")
        return real(pre, out, method, *a, **{**k, "min_available_gb": 0.05})

    monkeypatch.setattr(E, "quantize_isolated", q)
    st = E.StepStore(tmp_path / "state", {}, base=tmp_path)
    rec, _ = E.build_and_validate(sources, x, y, cal, tmp_path / "onnx", st, lambda s: m, variants=variants)
    assert not rec["E5-S1-dynamic"]["compatible"] and "simulated" in rec["E5-S1-dynamic"]["diagnostic"] and rec["E5-S1-static"]["compatible"]
    n = len(calls)
    st2 = E.StepStore(tmp_path / "state", {}, base=tmp_path)
    rec2, _ = E.build_and_validate(sources, x, y, cal, tmp_path / "onnx", st2, lambda s: m, variants=variants)
    assert len(calls) == n and rec2["E5-S1-dynamic"]["diagnostic"] == rec["E5-S1-dynamic"]["diagnostic"] and st2.computed == []


def test_build_and_validate_uses_given_reference(tmp_path, host_ram_independent):
    m, variants, sources, x, y, cal = _pipeline_inputs()
    ref = E.torch_logits(m, x)
    st = E.StepStore(tmp_path / "state", {}, base=tmp_path)
    rec, timing = E.build_and_validate(sources, x, y, cal, tmp_path / "onnx", st, lambda s: m, torch_ref={"S1": ref},
                                       variants=variants[:1])
    assert rec["E5-S1-fp32"]["parity"]["passed"] and "S1/torch_val" not in timing and "torch_cpu:S1" not in st.computed
    assert rec["E5-S1-fp32"]["eval_timing"]["batch"] == E.EVAL_BATCH == 1                 # scientific batch by default
    st2 = E.StepStore(tmp_path / "state2", {}, base=tmp_path)
    bad = E.build_and_validate(sources, x, y, cal, tmp_path / "onnx2", st2, lambda s: m, torch_ref={"S1": ref + 0.01},
                               variants=variants)[0]
    assert not bad["E5-S1-fp32"]["parity"]["passed"] and not bad["E5-S1-dynamic"]["compatible"]   # CR7 failure stops the variants


def test_batch_diagnostic_counts_changes():
    rng = np.random.default_rng(5)
    y = np.arange(40) % 9
    za = rng.normal(size=(40, 9)).astype(np.float32)
    za[np.arange(40), y] += 9.0                                                      # confident and correct
    zb = za.copy()
    zb[0] = za[0]; zb[0, (y[0] + 1) % 9] += 20.0                                     # one prediction change
    zb[1, y[1]] -= 3.0                                                               # one confidence drop
    r = E.batch_diagnostic(za, zb, y, 1.0, TAU)
    assert not r["bit_identical"] and r["n_prediction_changes"] == 1 and r["prediction_changes"][0]["row"] == 0
    assert r["argmax_agreement"] == pytest.approx(39 / 40) and r["logit_abs_diff"]["max"] == pytest.approx(20.0, abs=1e-5)
    assert r["n_accept_flag_changes"] >= 1 and {c["row"] for c in r["accept_flag_changes"]} <= {0, 1}
    assert set(r["metrics"]) == {"batch_1", "batch_256"} and set(r["selective"]) == {"batch_1", "batch_256"}
    same = E.batch_diagnostic(za, za.copy(), y, 1.0)
    assert same["bit_identical"] and same["n_prediction_changes"] == 0 and "selective" not in same
    assert E.threads_equivalence(za, za.copy())["bit_identical"]


def test_project_costs_fixed_and_proportional():
    p = E.project_costs({"a": 0.01, "b": 0.02}, {"a": 1.0, "b": 2.0}, {"s": 5.0}, {"b": 50.0},
                        {"variant": "b", "quantize_s": 60.0, "per_image_s": 0.02, "session_s": 2.0},
                        bench_s=100.0, torch_ref_s=300.0, n_val=1000, n_test=500)
    assert p["E5_REPORT_cpu"] == {"fixed_s": 58.0, "proportional_s": 30.0, "total_s": 88.0}
    assert p["E5_TEST"] == {"fixed_s": 3.0, "proportional_s": 15.0, "total_s": 18.0}
    assert p["E5_REPORT_percentile_conditional_s"] == pytest.approx(82.0)
    assert p["total_without_percentile_s"] == pytest.approx(88 + 18 + 100 + 300)
    assert p["total_with_percentile_s"] == pytest.approx(88 + 18 + 100 + 300 + 82)


def test_config_strategy_b_fields():
    c = E.E5_CONFIG
    assert c["evaluation"]["batch"] == E.EVAL_BATCH == 1 and c["evaluation"]["intra_op_num_threads"] == E.EVAL_THREADS == 0
    assert c["torch_reference"]["gpu_cpu_check"]["max_abs_logit_diff_below"] == 1e-4 and c["torch_reference"]["batch"] == 64
    assert c["parity_CR7"]["max_abs_logit_diff_below"] == 1e-3 and c["parity_CR7"]["argmax_agreement"] == 1.0
    assert c["static"]["reduce_range"] is False and c["static"]["calibration"] == "MinMax"   # quantization unchanged
    assert "16/12/2026" in c["evaluation"]["decision"] and c["latency"]["batch"] == 1 and c["latency"]["runs"] == 500
    assert c["torch_reference"]["batch"] == E.TORCH_BATCH == 64                                # reference batch unchanged


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
@pytest.mark.parametrize("name", ["R18", "DEIT"])
def test_torch_reference_cuda_matches_cpu(name, monkeypatch):
    """Strict FP32 on CUDA against PyTorch CPU on random weights (local GPU: indicative; the T4 check is the criterion)."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        E.cuda_strict_fp32()
        torch.manual_seed(0)
        m = build_model(name, pretrained=False).eval()
        x = _images(70, 30)
        zc, _ = E.timed_torch_logits(m, x, "cpu")
        zg, _ = E.timed_torch_logits(m, x, "cuda")
        zg2, _ = E.timed_torch_logits(m, x, "cuda")
        r = E.gpu_cpu_check(zc, zg)
        print(name, r["max_abs_logit_diff"], np.array_equal(zg, zg2))
        assert r["passed"], r
    finally:
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.deterministic = False


def test_batch1_logits_do_not_depend_on_the_other_images(exported):
    """Decision of 16/12/2026: with batch 1, the logits of an image do not depend on the other images (dynamic INT8
    computes its activation scale per batch); the same images in another order give bit-identical logits."""
    name, model, raw, pre, io, d = exported
    q = d / "dyn_b1.onnx"
    E.quantize(pre, q, "dynamic")
    x = _images(12, 40)
    perm = np.random.default_rng(1).permutation(12)
    z = E.onnx_logits(q, x, 1)
    assert np.array_equal(E.onnx_logits(q, x[perm], 1), z[perm])
    assert np.array_equal(E.onnx_logits(q, x[3:4], 1)[0], z[3])