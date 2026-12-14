"""ONNX export, INT8 quantization, ONNX Runtime inference and CPU latency benchmark for experiment E5 (T12).

Protocol E5, CdC D8, decisions approved on 13/12/2026. Post-hoc only: no training, no change of M*, T or tau.

ONNX input contract (identical for every exported file; the future application must follow it):
  input  "image": float32, NCHW, shape [batch, 3, 64, 64], RGB channel order (PathMNIST order, no BGR swap),
         pixel values in [0, 1] = uint8 / 255. No other preprocessing outside the graph.
  graph: bilinear Resize 64 -> 224 (align_corners=False) and ImageNet normalisation ((x - mean) / std) are INSIDE the
         graph. The application must NOT normalise again (no double normalisation).
  output "logits": float32, shape [batch, 9], raw logits (no softmax, no temperature); calibrated probabilities are
         softmax(logits / T) computed outside the graph with the frozen T.

Variants (ids E5-<run>-<fp32|static|dynamic>; the platform is recorded in each run's metadata):
  M* = E2-DIR05-s0 (DeiT): fp32, dynamic. Compatibility matrix: E1-R18-s0 and E1-DEIT-s0 x {fp32, static, dynamic}.
  The INT8 variants are built from the same pre-processed FP32 graph, which is also the FP32 reference.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OPSET = 17
ORT_VERSION = "1.32.0"
INPUT_NAME, OUTPUT_NAME = "image", "logits"
N_CLASSES = 9
IMG = 64
CALIB_N, CALIB_SEED, CALIB_BATCH = 512, 0, 32
PERCENTILE = 99.999
STATIC_LOSS_THRESHOLD = 0.01          # validation macro-F1 loss (FP32 - INT8) above which Percentile is tried
PARITY_MAX_ABS = 1e-3                 # CR7
BENCH_WARMUP, BENCH_RUNS, BENCH_THREADS = 50, 500, (1, 0)   # 0 = ONNX Runtime default
BENCH_N_IMAGES, BENCH_SEED_STREAM = 50, (0, 5)
N_BOOT, BOOT_SEED = 1000, 0
EVAL_BATCH = 256
M_STAR = "E2-DIR05-s0"

VARIANTS = [  # (E5 id, source run, model, method)
    ("E5-E2-DIR05-s0-fp32", "E2-DIR05-s0", "DEIT", "fp32"),
    ("E5-E2-DIR05-s0-dynamic", "E2-DIR05-s0", "DEIT", "dynamic"),
    ("E5-E1-R18-s0-fp32", "E1-R18-s0", "R18", "fp32"),
    ("E5-E1-R18-s0-static", "E1-R18-s0", "R18", "static"),
    ("E5-E1-R18-s0-dynamic", "E1-R18-s0", "R18", "dynamic"),
    ("E5-E1-DEIT-s0-fp32", "E1-DEIT-s0", "DEIT", "fp32"),
    ("E5-E1-DEIT-s0-static", "E1-DEIT-s0", "DEIT", "static"),
    ("E5-E1-DEIT-s0-dynamic", "E1-DEIT-s0", "DEIT", "dynamic"),
]
STATIC_OPS = ["Conv", "MatMul", "Gemm"]
DYNAMIC_OPS = ["MatMul", "Gemm"]


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def to_input(images_u8: np.ndarray) -> np.ndarray:
    """uint8 N x 64 x 64 x 3 (RGB) -> float32 N x 3 x 64 x 64 in [0, 1] (the ONNX input contract)."""
    x = np.ascontiguousarray(np.asarray(images_u8).transpose(0, 3, 1, 2), dtype=np.float32)
    return x / np.float32(255.0)


# --------------------------------------------------------------------------- #
# Export, graph checks, graph description
# --------------------------------------------------------------------------- #

def check_io(path) -> dict:
    """ONNX checker (full) and the input/output contract: one input [batch, 3, 64, 64] float32, one output [batch, 9]."""
    import onnx

    onnx.checker.check_model(str(path), full_check=True)
    m = onnx.load(str(path), load_external_data=False)
    dims = lambda v: [d.dim_param or d.dim_value for d in v.type.tensor_type.shape.dim]
    ins, outs = list(m.graph.input), list(m.graph.output)
    ok = (len(ins) == 1 and ins[0].name == INPUT_NAME and ins[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT
          and dims(ins[0])[1:] == [3, IMG, IMG] and isinstance(dims(ins[0])[0], str)
          and len(outs) == 1 and outs[0].name == OUTPUT_NAME and dims(outs[0])[1:] == [N_CLASSES])
    if not ok:
        raise ValueError(f"{path}: input/output contract not met: {[(i.name, dims(i)) for i in ins]} -> {[(o.name, dims(o)) for o in outs]}")
    return {"input": [INPUT_NAME, dims(ins[0])], "output": [OUTPUT_NAME, dims(outs[0])], "opset": [(o.domain, o.version) for o in m.opset_import]}


def external_data_files(path) -> list:
    """Files referenced as external data by the model (empty list for a single-file model)."""
    import onnx

    m = onnx.load(str(path), load_external_data=False)
    files = set()
    for t in m.graph.initializer:
        if t.data_location == onnx.TensorProto.EXTERNAL:
            files.update(e.value for e in t.external_data if e.key == "location")
    return sorted(files)


def model_files_sha256(path) -> dict:
    """SHA-256 of the ONNX file and of every external data file it uses."""
    out = {Path(path).name: file_sha256(path)}
    for f in external_data_files(path):
        out[f] = file_sha256(Path(path).parent / f)
    return out


def export_fp32(model, raw_path, pre_path) -> dict:
    """Export (opset 17, TorchScript exporter, dynamic batch, Resize and normalisation inside, fused attention off,
    eval, FP32) with src.models.export_onnx, then quant_pre_process. The pre-processed graph is the FP32 reference
    and the source of the INT8 variants."""
    from onnxruntime.quantization import quant_pre_process
    from src.models import export_onnx

    model = model.eval().float().cpu()
    export_onnx(model, str(raw_path), opset=OPSET, image_size=IMG)
    raw_io = check_io(raw_path)
    quant_pre_process(str(raw_path), str(pre_path))
    return {"raw": raw_io, "pre": check_io(pre_path)}


def graph_info(path, fp32_reference=None) -> dict:
    """Operator counts, quantized operators, INT8 and FP32 weight elements, file size; with the FP32 reference graph,
    the share of its weight elements stored in INT8."""
    import onnx

    m = onnx.load(str(path))
    ops = collections.Counter(n.op_type for n in m.graph.node)
    inits = {t.name: t for t in m.graph.initializer}
    n_el = lambda t: int(np.prod(t.dims)) if len(t.dims) else 1
    int8 = {n for n, t in inits.items() if t.data_type in (onnx.TensorProto.INT8, onnx.TensorProto.UINT8)}
    zero_points = {i for node in m.graph.node if node.op_type in ("QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear", "MatMulInteger")
                   for i in node.input[2:3] if i in int8}
    zero_points |= {i for node in m.graph.node if node.op_type == "MatMulInteger" for i in node.input[3:4] if i in int8}
    w_int8 = {n for n in int8 if n not in zero_points}
    quantized = collections.Counter()
    deq_out = {node.output[0]: node.input[0] for node in m.graph.node if node.op_type == "DequantizeLinear"}
    for node in m.graph.node:
        if node.op_type in ("Conv", "MatMul", "Gemm") and any(deq_out.get(i) in w_int8 for i in node.input):
            quantized[node.op_type + " (QDQ)"] += 1
        if node.op_type in ("MatMulInteger", "ConvInteger", "QLinearConv", "QLinearMatMul", "QGemm", "DynamicQuantizeMatMul"):
            quantized[node.op_type] += 1
    out = {"bytes": os.path.getsize(path), "ops": dict(sorted(ops.items())), "quantized_ops": dict(quantized),
           "int8_weight_elements": int(sum(n_el(inits[n]) for n in w_int8)),
           "fp32_elements": int(sum(n_el(t) for t in inits.values() if t.data_type == onnx.TensorProto.FLOAT)),
           "external_data": external_data_files(path)}
    if fp32_reference is not None:
        ref = onnx.load(str(fp32_reference))
        total = sum(n_el(t) for t in ref.graph.initializer if t.data_type == onnx.TensorProto.FLOAT)
        out["share_of_fp32_weight_elements_in_int8"] = out["int8_weight_elements"] / total
        out["reference_fp32_elements"] = int(total)
    return out


# --------------------------------------------------------------------------- #
# Quantization
# --------------------------------------------------------------------------- #

def calibration_indices(train_labels, n: int = CALIB_N, seed: int = CALIB_SEED) -> np.ndarray:
    """n train indices, stratified proportionally to the class frequencies (largest remainders, ties to the lower
    class index), drawn without replacement with default_rng(seed) class by class (0..8); sorted."""
    y = np.asarray(train_labels).reshape(-1)
    counts = np.bincount(y, minlength=N_CLASSES)
    quota = counts / counts.sum() * n
    k = np.floor(quota).astype(int)
    rem = quota - k
    for c in sorted(range(N_CLASSES), key=lambda c: (-rem[c], c))[: n - k.sum()]:
        k[c] += 1
    rng = np.random.default_rng(seed)
    out = [rng.choice(np.flatnonzero(y == c), k[c], replace=False) for c in range(N_CLASSES)]
    return np.sort(np.concatenate(out)).astype(np.int64)


class CalibrationReader:
    """ONNX Runtime calibration data reader over uint8 train images (no augmentation), fixed order and batches."""

    def __init__(self, images_u8, indices, batch: int = CALIB_BATCH):
        self.batches = [to_input(images_u8[indices[i:i + batch]]) for i in range(0, len(indices), batch)]
        self.it = iter(self.batches)

    def get_next(self):
        b = next(self.it, None)
        return None if b is None else {INPUT_NAME: b}

    def rewind(self):
        self.it = iter(self.batches)


def quantize(pre_path, out_path, method: str, calib_images_u8=None, calib_idx=None, calibration: str = "MinMax") -> dict:
    """static: QDQ, activations and weights QInt8 (S8S8), per-channel, Conv/MatMul/Gemm, MinMax (or Percentile 99.999);
    dynamic: weights QInt8, per-tensor, MatMul/Gemm only (LayerNorm and Softmax stay FP32). reduce_range False."""
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat, QuantType,
                                          quantize_dynamic, quantize_static)

    t0 = time.perf_counter()
    if method == "static":
        class _R(CalibrationReader, CalibrationDataReader):
            pass
        extra = {"CalibPercentile": PERCENTILE} if calibration == "Percentile" else {}
        reader = _R(calib_images_u8, calib_idx)
        cache = None
        if calibration == "Percentile":
            # identical ranges to ONNX Runtime's Percentile calibrater, without keeping every intermediate tensor of the
            # 512 images in memory (see percentile_tensors_range); passed through ONNX Runtime's calibration cache
            import tempfile
            from onnxruntime.quantization.calibrate import save_tensors_data
            cache = Path(tempfile.mkdtemp(prefix="e5_cache_")) / "percentile.json"
            save_tensors_data(percentile_tensors_range(pre_path, reader, PERCENTILE, STATIC_OPS), cache)
        quantize_static(str(pre_path), str(out_path), None if cache else reader, quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True, reduce_range=False,
                        calibrate_method=getattr(CalibrationMethod, calibration), op_types_to_quantize=STATIC_OPS,
                        extra_options=extra, **({"calibration_cache_path": str(cache)} if cache else {}))
        params = {"format": "QDQ", "activation_type": "QInt8", "weight_type": "QInt8", "per_channel": True,
                  "reduce_range": False, "calibration": calibration, "op_types": STATIC_OPS,
                  "percentile": PERCENTILE if calibration == "Percentile" else None}
    elif method == "dynamic":
        quantize_dynamic(str(pre_path), str(out_path), weight_type=QuantType.QInt8, per_channel=False, reduce_range=False,
                         op_types_to_quantize=DYNAMIC_OPS)
        params = {"weight_type": "QInt8", "per_channel": False, "reduce_range": False, "op_types": DYNAMIC_OPS}
    else:
        raise ValueError(method)
    check_io(out_path)
    return {"method": method, "params": params, "seconds": time.perf_counter() - t0}


def dynamic_coverage_note(info: dict) -> str | None:
    """Explicit warning when dynamic quantization leaves the convolutions in FP32 (ResNet-18: only the classifier)."""
    if info["ops"].get("Conv", 0) > 1 and info.get("share_of_fp32_weight_elements_in_int8", 1) < 0.5:
        return ("dynamic quantization (MatMul/Gemm only) quantized only "
                f"{info['quantized_ops']} = {info['share_of_fp32_weight_elements_in_int8'] * 100:.2f}% of the weights; "
                "the convolutions stay FP32: this is not a full INT8 quantization of the network")
    return None


def choose_static(f1_fp32: float, f1_minmax: float, f1_percentile: float | None = None) -> dict:
    """Pre-registered rule: MinMax; if its validation macro-F1 loss exceeds 0.01, Percentile 99.999 is tried and the
    method with the best validation macro-F1 is kept (MinMax on ties). Both results are reported."""
    loss = f1_fp32 - f1_minmax
    if loss <= STATIC_LOSS_THRESHOLD:
        return {"chosen": "MinMax", "minmax_loss": loss, "percentile_tried": False}
    if f1_percentile is None:
        return {"chosen": None, "minmax_loss": loss, "percentile_tried": False, "needs": "Percentile"}
    chosen = "Percentile" if f1_percentile > f1_minmax else "MinMax"
    return {"chosen": chosen, "minmax_loss": loss, "percentile_loss": f1_fp32 - f1_percentile, "percentile_tried": True}


# --------------------------------------------------------------------------- #
# Inference, parity, metrics, paired statistics
# --------------------------------------------------------------------------- #

def session_options(threads: int = 0):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return so


SESSION_OPTIONS = {"providers": ["CPUExecutionProvider"], "inter_op_num_threads": 1, "execution_mode": "ORT_SEQUENTIAL",
                   "graph_optimization_level": "ORT_ENABLE_ALL", "intra_op_num_threads": "1 or 0 (ONNX Runtime default)"}


def make_session(path, threads: int = 0):
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), session_options(threads), providers=["CPUExecutionProvider"])
    if s.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError(f"unexpected providers {s.get_providers()}")
    return s


def onnx_logits(path, images_u8, batch: int = EVAL_BATCH, threads: int = 0) -> np.ndarray:
    s = make_session(path, threads)
    return np.concatenate([s.run([OUTPUT_NAME], {INPUT_NAME: to_input(images_u8[i:i + batch])})[0]
                           for i in range(0, len(images_u8), batch)]).astype(np.float32)


def torch_logits(model, images_u8, batch: int = 64) -> np.ndarray:
    """PyTorch FP32 reference on CPU (eval, no AMP), same [0, 1] input as the ONNX contract (batch 64: CR7 reference,
    PyTorch outputs are batch-invariant within about 1e-7)."""
    from src.evaluate import predict

    return predict(model.eval().float().cpu(), images_u8, batch_size=batch, device="cpu", amp=False)


def parity(reference: np.ndarray, other: np.ndarray, max_abs: float = PARITY_MAX_ABS) -> dict:
    """CR7: argmax agreement 100 % and maximum absolute logit difference below max_abs."""
    agree = float((reference.argmax(1) == other.argmax(1)).mean())
    diff = float(np.abs(reference.astype(np.float64) - other).max())
    return {"n": int(len(reference)), "argmax_agreement": agree, "max_abs_logit_diff": diff, "tolerance": max_abs,
            "passed": bool(agree == 1.0 and diff < max_abs)}


def classification_metrics(logits, labels, T: float, T_int8: float | None = None, tau: dict | None = None) -> dict:
    """Accuracy, macro-F1, AUROC macro OvR (exact), and calibration (ECE, NLL, Brier, AURC, selective at tau) with the
    frozen FP32 temperature and, for INT8, with T_INT8."""
    from src.calibration import calibration_metrics
    from src.evaluate import exact_metrics

    m = exact_metrics(np.asarray(logits, np.float64), np.asarray(labels))
    out = {k: m[k] for k in ("n", "accuracy", "macro_f1", "auroc_macro")}
    out["calibration_T_fp32"] = calibration_metrics(logits, labels, T, tau)
    if T_int8 is not None:
        out["calibration_T_int8"] = calibration_metrics(logits, labels, T_int8, tau)
    return out


def selective_detail(logits, labels, T: float, tau: dict) -> dict:
    """At the frozen tau: coverage, accuracy of accepted images, accepted and flagged errors, selective risk."""
    from src.calibration import accepted, calibrated_confidence

    y = np.asarray(labels).reshape(-1)
    acc = accepted(calibrated_confidence(np.asarray(logits), T), tau)
    ok = np.asarray(logits).argmax(1) == y
    return {"coverage": float(acc.mean()), "n_accepted": int(acc.sum()), "n_flagged": int((~acc).sum()),
            "accuracy_accepted": float(ok[acc].mean()) if acc.any() else None,
            "errors_accepted": int((~ok & acc).sum()), "errors_flagged": int((~ok & ~acc).sum()),
            "selective_risk": float(1 - ok[acc].mean()) if acc.any() else None}


def paired_bootstrap(labels, logits_fp32, logits_int8, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Same resampled image indices for FP32 and INT8: macro-F1 loss (FP32 - INT8), accuracy loss and argmax
    agreement, point estimate and 95 % percentile CI (image level, one seed)."""
    from src.evaluate import macro_f1_from_preds

    y = np.asarray(labels).reshape(-1)
    pa, pb = np.asarray(logits_fp32).argmax(1), np.asarray(logits_int8).argmax(1)

    def stat(i):
        return (macro_f1_from_preds(y[i], pa[i]) - macro_f1_from_preds(y[i], pb[i]),
                (pa[i] == y[i]).mean() - (pb[i] == y[i]).mean(), (pa[i] == pb[i]).mean())

    point = stat(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.integers(0, len(y), len(y))) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    names = ("macro_f1_loss", "accuracy_loss", "agreement")
    return {**{k: {"point": float(point[j]), "ci95": [float(lo[j]), float(hi[j])]} for j, k in enumerate(names)},
            "n": int(len(y)), "n_boot": n_boot, "seed": seed}


def hypotheses(size_fp32: int, size_int8: int, boot: dict, variant_id: str) -> dict:
    """Pre-registered readings: H5a ratio >= 3; H5b (R18 static only) point loss < 0.01, and separately CI upper
    bound < 0.01; H5d point agreement > 0.99, and separately CI lower bound > 0.99. H5c is descriptive (latency)."""
    ratio = size_fp32 / size_int8
    out = {"H5a": {"ratio": ratio, "supported": bool(ratio >= 3.0)},
           "H5d": {"agreement": boot["agreement"]["point"], "supported": bool(boot["agreement"]["point"] > 0.99),
                   "ci95": boot["agreement"]["ci95"], "ci_lower_above": bool(boot["agreement"]["ci95"][0] > 0.99)}}
    if variant_id == "E5-E1-R18-s0-static":
        loss = boot["macro_f1_loss"]
        out["H5b"] = {"macro_f1_loss": loss["point"], "supported": bool(loss["point"] < 0.01), "ci95": loss["ci95"],
                      "ci_upper_below": bool(loss["ci95"][1] < 0.01)}
    return out


# --------------------------------------------------------------------------- #
# CPU description and latency benchmark
# --------------------------------------------------------------------------- #

def _cpuid_flags() -> dict:
    """AVX2 / AVX-512F / AVX512-VNNI from CPUID leaf 7 subleaf 0 and AVX-VNNI from leaf 7 subleaf 1 (x86 only), via
    py-cpuinfo's CPUID helper; None when unavailable."""
    try:
        from cpuinfo import cpuinfo as ci
        c = ci.CPUID()
        ebx = c._run_asm(b"\xB8\x07\x00\x00\x00", b"\xB9\x00\x00\x00\x00", b"\x0f\xa2", b"\x89\xD8", b"\xC3")
        ecx = c._run_asm(b"\xB8\x07\x00\x00\x00", b"\xB9\x00\x00\x00\x00", b"\x0f\xa2", b"\x89\xC8", b"\xC3")
        eax1 = c._run_asm(b"\xB8\x07\x00\x00\x00", b"\xB9\x01\x00\x00\x00", b"\x0f\xa2", b"\xC3")
        return {"avx2": bool(ebx >> 5 & 1), "avx512f": bool(ebx >> 16 & 1), "avx512_vnni": bool(ecx >> 11 & 1),
                "avx_vnni": bool(eax1 >> 4 & 1)}
    except Exception as e:  # noqa: BLE001 - report the failure instead of guessing
        return {"error": f"{type(e).__name__}: {e}"}


def cpu_report() -> dict:
    """CPU model, OS, RAM, physical and logical cores, and instruction-set flags (AVX2, AVX-512F, AVX-VNNI and
    AVX512-VNNI kept separate), from /proc/cpuinfo on Linux and from CPUID on every x86 platform."""
    import onnx
    import onnxruntime as ort

    rep = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
           "logical_cores": os.cpu_count(), "onnxruntime": ort.__version__, "onnx": onnx.__version__,
           "numpy": np.__version__, "cpuid_flags": _cpuid_flags()}
    try:
        import cpuinfo
        info = cpuinfo.get_cpu_info()
        rep["cpu_model"] = info.get("brand_raw")
        rep["py_cpuinfo"] = cpuinfo.__version__ if hasattr(cpuinfo, "__version__") else info.get("cpuinfo_version_string")
    except ImportError:
        rep["cpu_model"] = platform.processor()
    if sys.platform.startswith("linux"):
        txt = open("/proc/cpuinfo").read()
        flags = set(next((l.split(":", 1)[1].split() for l in txt.splitlines() if l.startswith("flags")), []))
        rep["proc_cpuinfo_flags"] = {k: k in flags for k in ("avx2", "avx512f", "avx512_vnni", "avx_vnni")}
        cores = set()
        for blk in txt.split("\n\n"):
            kv = {k.strip(): v.strip() for k, _, v in (l.partition(":") for l in blk.splitlines()) if _}
            if "processor" in kv:
                cores.add((kv.get("physical id"), kv.get("core id", kv["processor"])))
        rep["physical_cores"] = len(cores)
        rep["ram_gb"] = round(int(open("/proc/meminfo").readline().split()[1]) / 2**20, 2)
    elif sys.platform == "win32":
        try:
            q = subprocess.run(["powershell", "-NoProfile", "-Command",
                                "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum; "
                                "[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 2)"],
                               capture_output=True, text=True, timeout=60)
            a, b = q.stdout.split()
            rep["physical_cores"], rep["ram_gb"] = int(a), float(b.replace(",", "."))
        except Exception as e:  # noqa: BLE001
            rep["physical_cores"] = rep["ram_gb"] = None
            rep["system_query_error"] = str(e)
    return rep


def bench_indices(n_val: int, n: int = BENCH_N_IMAGES) -> np.ndarray:
    """Fixed validation images of the latency benchmark (same images, same order on every platform)."""
    return np.sort(np.random.default_rng(list(BENCH_SEED_STREAM)).choice(n_val, n, replace=False)).astype(np.int64)


def latency(path, images_u8, threads: int, warmup: int = BENCH_WARMUP, runs: int = BENCH_RUNS) -> dict:
    """Batch 1. Inputs prepared in memory before timing; one session per (model, threads), created before timing;
    only session.run is timed (perf_counter_ns); run i uses image i modulo the image count; all durations kept."""
    s = make_session(path, threads)
    inputs = [{INPUT_NAME: to_input(images_u8[i:i + 1])} for i in range(len(images_u8))]
    for i in range(warmup):
        s.run([OUTPUT_NAME], inputs[i % len(inputs)])
    ns = np.empty(runs, dtype=np.int64)
    for i in range(runs):
        feed = inputs[(warmup + i) % len(inputs)]
        t0 = time.perf_counter_ns()
        s.run([OUTPUT_NAME], feed)
        ns[i] = time.perf_counter_ns() - t0
    ms = ns / 1e6
    return {"threads": threads, "warmup": warmup, "runs": runs, "p50_ms": float(np.median(ms)),
            "p95_ms": float(np.percentile(ms, 95)), "mean_ms": float(ms.mean()), "durations_ns": ns.tolist()}


# --------------------------------------------------------------------------- #
# Locked, resumable test evaluation of one variant (archived logits, one log line)
# --------------------------------------------------------------------------- #

def _atomic_bytes(path: Path, data: bytes) -> str:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def _atomic_json(path: Path, obj) -> str:
    return _atomic_bytes(path, json.dumps(obj, indent=1).encode("utf-8"))


def _atomic_npz(path: Path, **arrays) -> str:
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return file_sha256(path)


def run_test_variant(run_id: str, onnx_path, frozen: dict, images_u8, labels, out_dir, commit: str, platform_label: str,
                     freeze_path, log_path, locked: bool = True, hook=None) -> dict:
    """E5_TEST for one variant: lock (frozen run, ONNX SHA-256 = freeze, not yet logged), ONNX Runtime logits on the
    test set saved atomically with the labels, metrics with the frozen temperatures (and tau for M*), result saved,
    then exactly one log line (accuracy, macro-F1, AUROC, ONNX SHA-256). Resume: a logged run with a valid saved result
    is returned as is; logged without result: refused; saved but not logged: logged once; a saved logits file whose
    hash differs from its manifest is refused."""
    from src.evaluate import append_test_log, check_test_access, logged_runs

    d = Path(out_dir) / run_id
    d.mkdir(parents=True, exist_ok=True)
    man_p, res_p, lg_p = d / "manifest.json", d / "result.json", d / "logits.npz"
    ident = {"run_id": run_id, "onnx_sha256": frozen["onnx_sha256"], "config_sha256": frozen["config_sha256"],
             "T_fp32": frozen["T_fp32"], "T_int8": frozen.get("T_int8"), "platform": platform_label,
             "labels_sha256": array_sha256(np.asarray(labels, np.int64))}
    man = json.load(open(man_p, encoding="utf-8")) if man_p.exists() else None
    if man is not None:
        bad = [k for k, v in ident.items() if man["ident"].get(k) != v]
        if bad:
            raise PermissionError(f"{run_id}: manifest differs from the frozen configuration: {bad}")
        if "logits_sha256" in man and (not lg_p.exists() or file_sha256(lg_p) != man["logits_sha256"]):
            raise PermissionError(f"{run_id}: saved logits missing or modified")
    done = man is not None and res_p.exists() and file_sha256(res_p) == man.get("result_sha256")
    if locked:
        if run_id in logged_runs(log_path):
            if done:
                return json.load(open(res_p, encoding="utf-8"))
            raise PermissionError(f"{run_id} is logged but has no saved result: a repeat needs explicit approval")
        sha = check_test_access(run_id, freeze_path, log_path, onnx_path)
        if sha != frozen["onnx_sha256"]:
            raise PermissionError(f"{run_id}: ONNX file differs from the declared hash")
    if done:
        res = json.load(open(res_p, encoding="utf-8"))
    else:
        if man is None:
            man = {"ident": ident, "commit": commit, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
            _atomic_json(man_p, man)
        if "logits_sha256" not in man:
            if hook:
                hook("logits")
            t0 = time.perf_counter()
            z = onnx_logits(onnx_path, images_u8)
            man["logits_sha256"] = _atomic_npz(lg_p, logits=z, labels=np.asarray(labels, np.int64))
            man["logits_seconds"] = time.perf_counter() - t0
            _atomic_json(man_p, man)
        with np.load(lg_p) as f:
            z, y = f["logits"], f["labels"]
        if hook:
            hook("metrics")
        res = {"run_id": run_id, "platform": platform_label, "onnx_sha256": frozen["onnx_sha256"],
               "metrics": classification_metrics(z, y, frozen["T_fp32"], frozen.get("T_int8"), frozen.get("tau"))}
        if frozen.get("tau") is not None:
            res["selective_T_fp32"] = selective_detail(z, y, frozen["T_fp32"], frozen["tau"])
            if frozen.get("T_int8") is not None:
                res["selective_T_int8"] = selective_detail(z, y, frozen["T_int8"], frozen["tau"])
        man["result_sha256"] = _atomic_json(res_p, res)
        man["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _atomic_json(man_p, man)
    if locked:
        m = res["metrics"]
        append_test_log(log_path, run_id, commit, m["accuracy"], m["macro_f1"], m["auroc_macro"], frozen["onnx_sha256"])
    return res


# --------------------------------------------------------------------------- #
# Configuration (frozen by E5_REPORT)
# --------------------------------------------------------------------------- #

E5_CONFIG = {
    "variants": [{"id": v, "source_run": s, "model": m, "method": q} for v, s, m, q in VARIANTS],
    "m_star": M_STAR, "m_star_methods": ["fp32", "dynamic"],
    "ids": "E5-<run>-<fp32|static|dynamic>; the platform is recorded in each run's metadata (precision of the protocol format E5-<model>-<method>-<platform>)",
    "platforms": {"scientific_metrics": "Colab CPU runtime only (validation and test, E5_TEST once per variant)",
                  "latency": "Colab CPU runtime and local PC (same ONNX files, same images, same order)",
                  "local_pc": "technical tests and latency only; E5_TEST is never repeated on the PC"},
    "export": {"opset": OPSET, "exporter": "TorchScript (torch.onnx.export, dynamo=False)", "dynamic_batch": True,
               "model_mode": "eval, FP32, no AMP, fused attention disabled", "pre_process": "onnxruntime.quantization.quant_pre_process",
               "reference": "the pre-processed FP32 graph is the FP32 reference and the source of the INT8 variants",
               "checks": "onnx.checker (full), input [batch, 3, 64, 64] float32, output [batch, 9], CPUExecutionProvider",
               "hashes": "SHA-256 of every ONNX file used, including external data files if any"},
    "input_contract": {"name": INPUT_NAME, "dtype": "float32", "layout": "NCHW", "shape": ["batch", 3, IMG, IMG],
                       "channels": "RGB (dataset order)", "range": "[0, 1] = uint8 / 255",
                       "inside_graph": "bilinear Resize to 224 (align_corners=False) and ImageNet normalisation",
                       "outside_graph": "nothing else; no second normalisation", "output": "raw logits [batch, 9], softmax(logits / T) outside"},
    "static": {"calibration_data": f"{CALIB_N} train images, proportional stratification by largest remainders (ties to the lower class), default_rng({CALIB_SEED}) class by class, sorted, no augmentation, indices and SHA-256 recorded",
               "format": "QDQ", "activations": "QInt8", "weights": "QInt8", "per_channel": True, "reduce_range": False,
               "op_types": STATIC_OPS, "calibration": "MinMax",
               "fallback": f"Percentile {PERCENTILE} only if the validation macro-F1 loss (FP32 - INT8) of MinMax exceeds {STATIC_LOSS_THRESHOLD}; best validation macro-F1 kept, MinMax on ties; both results reported"},
    "dynamic": {"weights": "QInt8", "per_channel": False, "reduce_range": False, "op_types": DYNAMIC_OPS,
                "fp32_kept": "LayerNorm, Softmax and every other operator",
                "reporting": "number and types of quantized operators, INT8 weight elements and their share; ResNet-18 dynamic flagged when only the classifier is quantized"},
    "incompatibility": "a variant that fails technically on validation keeps its diagnostic, is declared incompatible and is not evaluated on the test",
    "parity_CR7": {"reference": "PyTorch FP32 on CPU (eval, no AMP)", "compared": "pre-processed ONNX FP32 graph (the deployed one)",
                   "images": "the 10,004 validation images", "argmax_agreement": 1.0, "max_abs_logit_diff_below": PARITY_MAX_ABS,
                   "on_failure": "the variant stops; investigation on validation only, before any freeze publication"},
    "temperatures": {"fp32": "exact frozen E3 values (R18, DEIT, M*), not refitted",
                     "int8": "T_INT8 fitted independently per compatible INT8 variant on validation, E3 grid geomspace(0.25, 8, 400) and NLL objective",
                     "tau": "tau(M*) = 0.9968 frozen (E3), never refitted for INT8"},
    "metrics": ["accuracy", "macro-F1", "AUROC macro one-vs-rest", "size in bytes and MB, FP32/INT8 ratio",
                "FP32/INT8 argmax agreement on the same images", "ECE (15 bins), NLL, Brier with T_FP32 and T_INT8",
                "M*: coverage, accuracy of accepted images, accepted and flagged errors, selective risk at tau",
                "latency p50 / p95 and FP32/INT8 speed-up"],
    "archives": "ONNX logits and labels of every evaluated split saved, so that statistics need no new inference",
    "bootstrap": {"type": "paired, same image indices for FP32 and INT8", "n": N_BOOT, "seed": BOOT_SEED, "ci": "95 % percentile",
                  "limits": "image level (patches of 50 patients, not independent), one seed per model"},
    "hypotheses": {"H5a": "per variant: size ratio FP32/INT8 >= 3",
                   "H5b": "R18 static: macro-F1 loss (FP32 - INT8) on the test strictly below 0.01 (point estimate, protocol criterion); reported separately: 95 % CI upper bound below 0.01",
                   "H5c": "descriptive only (latency depends on architecture and CPU); no binary verdict, no causal attribution to VNNI",
                   "H5d": "per variant: FP32/INT8 argmax agreement on the test strictly above 0.99 (point estimate); reported separately: 95 % CI lower bound above 0.99",
                   "note": "an unconfirmed hypothesis is not a failure of the experiment"},
    "latency": {"provider": "CPUExecutionProvider only", "onnxruntime": ORT_VERSION, "batch": 1, "warmup": BENCH_WARMUP,
                "runs": BENCH_RUNS, "intra_op_num_threads": [1, "default (0)"], "inter_op_num_threads": 1,
                "execution_mode": "ORT_SEQUENTIAL", "graph_optimization_level": "ORT_ENABLE_ALL",
                "images": f"{BENCH_N_IMAGES} validation images, default_rng({list(BENCH_SEED_STREAM)}).choice(10004, {BENCH_N_IMAGES}) sorted, cycled in order",
                "timing": "perf_counter_ns around session.run only; inputs prepared in memory; sessions created before timing; all durations kept",
                "summary": "median, p95, FP32/INT8 speed-up", "cpu_report": "CPU, OS, RAM, physical and logical cores, AVX2, AVX-512F, AVX-VNNI and AVX512-VNNI (separately)",
                "local_pc": "on mains power, performance mode, no affinity imposed, background load minimised",
                "claim": "no benchmark on real embedded hardware"},
    "compute": "CPU only (0 GPU hour)",
}


def config_sha256(config: dict = None) -> str:
    return hashlib.sha256(json.dumps(config or E5_CONFIG, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Memory: instrumentation, budget, streaming reads, low-memory calibration, isolated quantization
# (technical only: no effect on data, indices, methods or parameters)
# --------------------------------------------------------------------------- #

MEM_LIMIT_GB = 9.5         # stop before the process tree uses more than this (Colab CPU runtime: 12.67 GB)
MIN_AVAILABLE_GB = 1.5     # stop when the system has less than this available
TORCH_BATCH = 64           # PyTorch FP32 reference batch for CR7 (PyTorch is batch-invariant within ~1e-7)


def _cgroup_limit_gb():
    for p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(p).read().strip()
            if v.isdigit() and int(v) < 1 << 60:
                return int(v) / 2**30
        except OSError:
            pass
    return None


def mem_report(label: str = "", child_pids=(), echo: bool = True) -> dict:
    """RSS of this process and of the given children, process peak, system available and total memory, cgroup
    limit of the runtime. Printed immediately (flush) so that it is visible even if the runtime crashes later."""
    import psutil

    p = psutil.Process()
    rss = p.memory_info().rss / 2**30
    kids = 0.0
    for pid in child_pids:
        try:
            c = psutil.Process(pid)
            kids += sum(q.memory_info().rss for q in [c, *c.children(recursive=True)]) / 2**30
        except psutil.Error:
            pass
    vm = psutil.virtual_memory()
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20      # Linux: kB
    except ImportError:
        peak = getattr(p.memory_info(), "peak_wset", 0) / 2**30                   # Windows
    rep = {"label": label, "rss_gb": round(rss, 3), "children_rss_gb": round(kids, 3), "peak_rss_gb": round(peak, 3),
           "available_gb": round(vm.available / 2**30, 3), "total_gb": round(vm.total / 2**30, 3), "cgroup_limit_gb": _cgroup_limit_gb()}
    if echo:
        print(f"[mem] {label:42} rss {rss:5.2f} GB | children {kids:5.2f} GB | peak {peak:5.2f} GB | available "
              f"{rep['available_gb']:5.2f} / {rep['total_gb']:5.2f} GB", flush=True)
    return rep


def mem_guard(label: str, limit_gb: float = MEM_LIMIT_GB, min_available_gb: float = MIN_AVAILABLE_GB) -> dict:
    """Preventive stop before a heavy step."""
    r = mem_report(label)
    if r["rss_gb"] + r["children_rss_gb"] > limit_gb or r["available_gb"] < min_available_gb:
        raise MemoryError(f"memory budget exceeded before '{label}': {r}")
    return r


def read_npz_member(path, member: str, rows=None, chunk_rows: int = 2048) -> np.ndarray:
    """Read one array of an .npz file by streaming its zip member (compressed or not), keeping only the requested
    sorted unique row indices (all rows if None). Never decompresses the other members, never holds the full array
    when rows are given. Result identical to np.load(path)[member][rows]."""
    import zipfile
    from numpy.lib import format as npf

    name = member if member.endswith(".npy") else member + ".npy"
    with zipfile.ZipFile(path) as z, z.open(name) as f:
        version = npf.read_magic(f)
        shape, fortran, dtype = (npf.read_array_header_1_0 if version == (1, 0) else npf.read_array_header_2_0)(f)
        if fortran or dtype.hasobject:
            raise ValueError(f"{member}: unsupported layout")
        row_shape, n = shape[1:], shape[0]
        row_bytes = int(np.prod(row_shape, dtype=np.int64)) * dtype.itemsize
        if rows is None:
            out = np.frombuffer(f.read(n * row_bytes), dtype=dtype).reshape(shape).copy()
            return out
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows) and (np.any(np.diff(rows) <= 0) or rows[0] < 0 or rows[-1] >= n):
            raise ValueError("rows must be sorted, unique and within range")
        out = np.empty((len(rows), *row_shape), dtype=dtype)
        k, start = 0, 0
        while start < n and k < len(rows):
            stop = min(start + chunk_rows, n)
            buf = np.frombuffer(f.read((stop - start) * row_bytes), dtype=dtype).reshape((stop - start, *row_shape))
            j = np.searchsorted(rows, stop)
            out[k:j] = buf[rows[k:j] - start]
            k, start = j, stop
        return out


def npz_member_shape(path, member: str):
    import zipfile
    from numpy.lib import format as npf

    with zipfile.ZipFile(path) as z, z.open(member if member.endswith(".npy") else member + ".npy") as f:
        version = npf.read_magic(f)
        return (npf.read_array_header_1_0 if version == (1, 0) else npf.read_array_header_2_0)(f)


def percentile_tensors_range(pre_path, reader, percentile: float = PERCENTILE, op_types=None, work_dir=None):
    """Exact, low-memory equivalent of ONNX Runtime's Percentile calibration (quantize_static, CalibrationMethod.
    Percentile: symmetric, 2048 bins, histogram of absolute values). The stock calibrater keeps the full intermediate
    tensors of every calibration batch in memory and builds each histogram once over all values. Here: pass 1 computes
    the same global minima and maxima batch by batch; pass 2 adds per-batch histograms built on the same global range
    and bin count, which gives identical counts and edges (np.histogram counts each value independently). The result
    is the same TensorsData; quantize() then uses it through ONNX Runtime's calibration cache."""
    import tempfile
    from onnxruntime.quantization.calibrate import CalibrationMethod, HistogramCollector, PercentileCalibrater, TensorsData

    with tempfile.TemporaryDirectory(prefix="e5_pct_", dir=work_dir) as d:
        cal = PercentileCalibrater(Path(pre_path), op_types or STATIC_OPS, os.path.join(d, "augmented.onnx"),
                                   symmetric=True, num_bins=2048, percentile=percentile)
        cal.augment_graph()
        cal.create_inference_session()
        sess, names = cal.infer_session, [o.name for o in cal.infer_session.get_outputs()]
        wanted = [n for n in names if n in cal.tensors_to_calibrate]
        stats = {}
        reader.rewind()
        while (feed := reader.get_next()) is not None:                       # pass 1: global extrema
            for n, a in zip(names, sess.run(None, feed)):
                if n not in cal.tensors_to_calibrate:
                    continue
                a = a.reshape(-1)
                ab = np.absolute(a)
                cur = (np.nanmin(a), np.nanmax(a), ab.min(), ab.max()) if a.size else None
                if cur is None:
                    continue
                if n not in stats:
                    stats[n] = list(cur)
                else:
                    s = stats[n]
                    s[0], s[1], s[2], s[3] = min(s[0], cur[0]), max(s[1], cur[1]), min(s[2], cur[2]), max(s[3], cur[3])
        hists = {}
        reader.rewind()
        while (feed := reader.get_next()) is not None:                       # pass 2: histograms on the global range
            for n, a in zip(names, sess.run(None, feed)):
                if n not in stats:
                    continue
                h, e = np.histogram(np.absolute(a.reshape(-1)), bins=2048, range=(stats[n][2], stats[n][3]))
                if n in hists:
                    hists[n][0] += h
                else:
                    hists[n] = [h, e.astype(a.dtype)]
        del sess, cal
        col = HistogramCollector(method="percentile", symmetric=True, num_bins=2048, num_quantized_bins=2048,
                                 percentile=percentile, scenario="same")
        col.histogram_dict = {n: (hists[n][0], hists[n][1], stats[n][0], stats[n][1]) for n in wanted if n in hists}
        return TensorsData(CalibrationMethod.Percentile, col.compute_collection_result())


def _quantize_child(spec_path: str) -> None:
    """Entry point of the isolated quantization subprocess (python -m src.edge --quantize-child spec.json)."""
    spec = json.load(open(spec_path, encoding="utf-8"))
    imgs = np.load(spec["calib_npy"]) if spec.get("calib_npy") else None
    idx = np.arange(len(imgs)) if imgs is not None else None
    r = quantize(spec["pre"], spec["out"], spec["method"], imgs, idx, calibration=spec.get("calibration", "MinMax"))
    json.dump(r, open(spec["result"], "w", encoding="utf-8"))


def quantize_isolated(pre_path, out_path, method: str, calib_images_u8=None, calib_idx=None, calibration: str = "MinMax",
                      limit_gb: float = MEM_LIMIT_GB, min_available_gb: float = MIN_AVAILABLE_GB, poll_s: float = 0.25) -> dict:
    """Run quantize() in a subprocess (same function, same inputs: the selected calibration images are written as an
    uint8 .npy file and read back unchanged), watch the memory of the process tree, kill the child and raise
    MemoryError before the runtime crashes. Returns quantize()'s result plus the measured peaks."""
    import psutil
    import tempfile

    d = tempfile.mkdtemp(prefix="e5_q_")
    spec = {"pre": str(pre_path), "out": str(out_path), "method": method, "calibration": calibration,
            "result": os.path.join(d, "result.json"), "calib_npy": None}
    if method == "static":
        spec["calib_npy"] = os.path.join(d, "calib.npy")
        np.save(spec["calib_npy"], np.ascontiguousarray(np.asarray(calib_images_u8)[np.asarray(calib_idx)]))
    json.dump(spec, open(os.path.join(d, "spec.json"), "w", encoding="utf-8"))
    parent = psutil.Process()
    child = subprocess.Popen([sys.executable, "-m", "src.edge", "--quantize-child", os.path.join(d, "spec.json")],
                             cwd=str(Path(__file__).resolve().parents[1]), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    peak_child = peak_tree = 0.0
    killed = None
    t0 = time.perf_counter()
    mem_report(f"quantize {method}/{calibration}: start", (child.pid,))
    last_print = t0
    while child.poll() is None:
        try:
            c = psutil.Process(child.pid)
            crss = c.memory_info().rss + sum(k.memory_info().rss for k in c.children(recursive=True))
        except psutil.Error:
            crss = 0
        tree = (parent.memory_info().rss + crss) / 2**30
        peak_child, peak_tree = max(peak_child, crss / 2**30), max(peak_tree, tree)
        avail = psutil.virtual_memory().available / 2**30
        if tree > limit_gb or avail < min_available_gb:
            killed = f"process tree {tree:.2f} GB (limit {limit_gb}) or available {avail:.2f} GB (minimum {min_available_gb})"
            child.kill()
            break
        if time.perf_counter() - last_print > 10:
            mem_report(f"quantize {method}/{calibration}: running", (child.pid,)); last_print = time.perf_counter()
        time.sleep(poll_s)
    out = child.communicate()[0]
    mem_report(f"quantize {method}/{calibration}: end (child peak {peak_child:.2f} GB)")
    if killed:
        raise MemoryError(f"quantization stopped before a crash: {killed}")
    if child.returncode != 0:
        raise RuntimeError(f"quantization subprocess failed (code {child.returncode}): {out[-2000:]}")
    r = json.load(open(spec["result"], encoding="utf-8"))
    r["memory"] = {"child_peak_rss_gb": peak_child, "tree_peak_rss_gb": peak_tree, "seconds": time.perf_counter() - t0}
    return r


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--quantize-child":
    _quantize_child(sys.argv[2])
