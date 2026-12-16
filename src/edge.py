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
EVAL_BATCH = 1                        # scientific ONNX evaluation (validation and test): batch size (decided 16/12/2026)
EVAL_THREADS = 0                      # scientific ONNX evaluation: intra_op_num_threads (0 = ONNX Runtime default)
TORCH_BATCH = 64                      # PyTorch FP32 reference of CR7 (CPU or T4)
GPU_REF_MAX_ABS = 1e-4                # PyTorch T4 / CPU equivalence on the 180 pilot images (with 100 % argmax agreement)
TORCH_REF_GPU = "Tesla T4"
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


def onnx_logits(path, images_u8, batch: int = EVAL_BATCH, threads: int = EVAL_THREADS, timing: dict | None = None) -> np.ndarray:
    """ONNX Runtime logits in fixed order. `timing` (optional dict) receives the session creation time and the
    inference time (input conversion included) separately."""
    t0 = time.perf_counter()
    s = make_session(path, threads)
    t1 = time.perf_counter()
    z = np.concatenate([s.run([OUTPUT_NAME], {INPUT_NAME: to_input(images_u8[i:i + batch])})[0]
                        for i in range(0, len(images_u8), batch)]).astype(np.float32)
    if timing is not None:
        timing.update({"session_s": t1 - t0, "inference_s": time.perf_counter() - t1, "n": int(len(images_u8)),
                       "batch": int(batch), "threads": int(threads)})
    return z


def torch_logits(model, images_u8, batch: int = TORCH_BATCH, device: str = "cpu") -> np.ndarray:
    """PyTorch FP32 reference (eval, no AMP), same [0, 1] input as the ONNX contract, batch 64. On CUDA, strict FP32
    is required (cuda_strict_fp32: no TF32, deterministic cuDNN) and checked before the first batch."""
    import torch
    from src.evaluate import predict

    if torch.device(device).type == "cuda":
        check_strict_fp32()
    return predict(model.eval().float().to(device), images_u8, batch_size=batch, device=device, amp=False)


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


PROC_FLAGS = ("avx2", "avx512f", "avx512_vnni", "avx_vnni", "fma", "f16c", "avx512bw", "avx512vl", "avx512_bf16",
              "amx_tile", "amx_int8", "amx_bf16")     # /proc/cpuinfo flags that change ONNX Runtime's CPU kernels


def cpu_report() -> dict:
    """CPU model, OS, RAM, physical and logical cores, and instruction-set flags (AVX2, AVX-512F, AVX-VNNI and
    AVX512-VNNI kept separate), from /proc/cpuinfo on Linux and from CPUID on every x86 platform."""
    import onnx
    import onnxruntime as ort

    rep = {"platform": platform.platform(), "machine": platform.machine(), "python": platform.python_version(),
           "logical_cores": os.cpu_count(), "onnxruntime": ort.__version__, "onnx": onnx.__version__,
           "onnxruntime_build": ort.get_build_info() if hasattr(ort, "get_build_info") else None,
           "onnxruntime_device": ort.get_device(), "onnxruntime_available_providers": ort.get_available_providers(),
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
        rep["proc_cpuinfo_flags"] = {k: k in flags for k in PROC_FLAGS}
        first = next((b for b in txt.split("\n\n") if "processor" in b), "")
        kv0 = {k.strip(): v.strip() for k, _, v in (l.partition(":") for l in first.splitlines()) if _}
        rep["cpu_family_model"] = f"{kv0.get('vendor_id')} family {kv0.get('cpu family')} model {kv0.get('model')}"
        rep["cpu_stepping"] = kv0.get("stepping")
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
                     freeze_path, log_path, locked: bool = True, hook=None, eval_batch: int = EVAL_BATCH,
                     eval_threads: int = EVAL_THREADS) -> dict:
    """E5_TEST for one variant: lock (frozen run, ONNX SHA-256 = freeze, not yet logged), ONNX Runtime logits on the
    test set saved atomically with the labels, metrics with the frozen temperatures (and tau for M*), result saved,
    then exactly one log line (accuracy, macro-F1, AUROC, ONNX SHA-256). Resume: a logged run with a valid saved result
    is returned as is; logged without result: refused; saved but not logged: logged once; a saved logits file whose
    hash differs from its manifest is refused. eval_batch / eval_threads: the frozen scientific settings (CPU lock)."""
    from src.evaluate import append_test_log, check_test_access, logged_runs

    d = Path(out_dir) / run_id
    d.mkdir(parents=True, exist_ok=True)
    man_p, res_p, lg_p = d / "manifest.json", d / "result.json", d / "logits.npz"
    ident = {"run_id": run_id, "onnx_sha256": frozen["onnx_sha256"], "config_sha256": frozen["config_sha256"],
             "T_fp32": frozen["T_fp32"], "T_int8": frozen.get("T_int8"), "platform": platform_label,
             "labels_sha256": array_sha256(np.asarray(labels, np.int64)), "eval_batch": int(eval_batch),
             "eval_threads": int(eval_threads)}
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
            z = onnx_logits(onnx_path, images_u8, eval_batch, eval_threads)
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
                  "torch_reference": "Colab Tesla T4 runtime: PyTorch FP32 reference of CR7 only (E5_TORCH_CHECK, then E5_TORCH_REF); no ONNX step on GPU",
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
    "parity_CR7": {"reference": f"PyTorch FP32 on the Colab {TORCH_REF_GPU} (strict FP32, batch {TORCH_BATCH}), generated by E5_TORCH_REF after E5_TORCH_CHECK passed, verified by E5_REPORT (SHA-256 and provenance)",
                   "compared": "pre-processed ONNX FP32 graph (the deployed one), ONNX Runtime on the Colab CPU",
                   "images": "the 10,004 validation images", "argmax_agreement": 1.0, "max_abs_logit_diff_below": PARITY_MAX_ABS,
                   "on_failure": "the variant stops; investigation on validation only, before any freeze publication"},
    "torch_reference": {
        "device": f"Colab {TORCH_REF_GPU} only", "batch": TORCH_BATCH,
        "numerics": "FP32 strict: AMP off, TF32 off (matmul and cuDNN), float32 matmul precision 'highest', cuDNN deterministic, cuDNN benchmark off, deterministic algorithms (warn only), CUBLAS_WORKSPACE_CONFIG=:4096:8",
        "inputs": "same frozen checkpoints (SHA-256 against the freeze), same uint8 images, same [0, 1] input, same order as the CPU reference",
        "gpu_cpu_check": {"images": "the 180 pilot validation images (20 per class, default_rng([0, 6]), indices SHA-256 of the archived pilot)",
                          "models": "the three source runs", "argmax_agreement": 1.0, "max_abs_logit_diff_below": GPU_REF_MAX_ABS,
                          "on_failure": "stop with a diagnostic; no full reference is generated"},
        "full": "the 10,004 validation images, one atomic .npz per source run (logits, labels, indices) and a SHA-256 manifest (checkpoint, code, configuration, numerics, GPU check, timings)",
        "gpu_batch_invariance": "descriptive, in E5_TORCH_CHECK: T4 logits at batch 1 against batch 64 on the 180 images (the reference keeps batch 64)",
        "checked_by_report": "manifests, file and array SHA-256, labels and indices equal to the validation split, checkpoint SHA-256 against the freeze, same code and configuration, GPU check passed"},
    "evaluation": {"batch": EVAL_BATCH, "intra_op_num_threads": EVAL_THREADS, "inter_op_num_threads": 1,
                   "provider": "CPUExecutionProvider", "scope": "every ONNX Runtime evaluation of validation and test, for the 8 variants (latency: see 'latency')",
                   "decision": "batch 1 decided on 16/12/2026 after E5_CPU_DIAG (Colab CPU, the 180 pilot validation images, no test read) and before the E5 freeze: "
                               "image-by-image use of the Gradio application, and no dependence of dynamic INT8 logits on the batch composition "
                               "(FP32 and static INT8 were bit-identical between batch 1 and batch 256; intra-op threads 0, 1 and 2 bit-identical); "
                               "threads 0 (ONNX Runtime default) kept",
                   "consequences": "CR7, T_INT8 (fitted on the 10,004 validation images), the static Percentile rule and every validation and test metric use batch-1 logits"},
    "cpu_lock": {"frozen_by": "E5_REPORT (E5-decision)",
                 "fields": "CPU model, vendor/family/model, CPUID flags (AVX2, AVX-512F, AVX-VNNI, AVX512-VNNI) and kernel-relevant /proc/cpuinfo flags, logical and physical cores, ONNX Runtime version and build, CPUExecutionProvider, session options, evaluation batch and threads",
                 "checked_by": "E5_TEST (before the first test read) and E5_BENCHMARK on the Colab CPU runtime; a resumed E5_REPORT (state context)",
                 "local_pc": "E5_BENCHMARK allowed on the local PC with its own hardware metadata (no lock)",
                 "on_mismatch": "stop; every attempt is logged (E5_cpu_lock_attempts.jsonl); new runtime and retry; no override; if no compatible CPU can be obtained, decision by the supervisors before any test read"},
    "resume": "E5_REPORT is resumable: each completed step (export, FP32 logits, quantization, INT8 logits, final file) saved atomically with its SHA-256; a resumed run checks the context and every saved file and recomputes nothing completed",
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
    "compute": f"Colab CPU for every ONNX step and metric; Colab {TORCH_REF_GPU} for the PyTorch FP32 reference of CR7 only",
}


def config_sha256(config: dict = None) -> str:
    return hashlib.sha256(json.dumps(config or E5_CONFIG, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# Memory: instrumentation, budget, streaming reads, low-memory calibration, isolated quantization
# (technical only: no effect on data, indices, methods or parameters)
# --------------------------------------------------------------------------- #

MEM_LIMIT_GB = 9.5         # stop before the process tree uses more than this (Colab CPU runtime: 12.67 GB)
MIN_AVAILABLE_GB = 1.5     # stop when the system has less than this available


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


# --------------------------------------------------------------------------- #
# Strategy B (approved 14/12/2026): PyTorch FP32 reference on the Colab T4, CPU lock, resumable E5_REPORT,
# batch / threads diagnostics, cost projection (technical; data, indices, methods and criteria unchanged)
# --------------------------------------------------------------------------- #

STRICT_FP32_STATE = {"matmul_allow_tf32": False, "cudnn_allow_tf32": False, "float32_matmul_precision": "highest",
                     "cudnn_benchmark": False, "cudnn_deterministic": True, "deterministic_algorithms": True,
                     "autocast_cuda": False}


def cuda_strict_fp32() -> dict:
    """Strict FP32 for the PyTorch reference on CUDA (same settings as E6-amendment-1). AMP is never used
    (predict(amp=False)). Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA starts."""
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    return torch_numeric_state()


def torch_numeric_state() -> dict:
    import torch

    return {"matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(), "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
            "autocast_cuda": torch.is_autocast_enabled("cuda"), "amp": False,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def check_strict_fp32() -> dict:
    """Refuse a CUDA reference unless every strict FP32 setting is in place."""
    s = torch_numeric_state()
    bad = {k: s.get(k) for k, v in STRICT_FP32_STATE.items() if s.get(k) != v}
    if s.get("cublas_workspace_config") not in (":4096:8", ":16:8"):
        bad["cublas_workspace_config"] = s.get("cublas_workspace_config")
    if bad:
        raise RuntimeError(f"CUDA reference refused: not strict FP32 {bad}; call cuda_strict_fp32() first")
    return s


def torch_env() -> dict:
    """PyTorch, CUDA, cuDNN, GPU name, compute capability, memory and driver (for the reference metadata)."""
    import torch

    env = {"torch": torch.__version__, "cuda_available": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda,
           "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None}
    if env["cuda_available"]:
        p = torch.cuda.get_device_properties(0)
        env.update({"gpu_name": p.name, "gpu_capability": f"{p.major}.{p.minor}", "gpu_memory_gb": round(p.total_memory / 2**30, 2),
                    "gpu_count": torch.cuda.device_count()})
        try:
            q = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True,
                               text=True, timeout=60)
            env["driver"] = q.stdout.strip().splitlines()[0] if q.returncode == 0 and q.stdout.strip() else None
        except (OSError, subprocess.SubprocessError):
            env["driver"] = None
    return env


def timed_torch_logits(model, images_u8, device: str = "cpu", batch: int = TORCH_BATCH):
    """torch_logits with a synchronised wall-clock time (model moved to the device before timing)."""
    import torch

    cuda = torch.device(device).type == "cuda"
    model = model.eval().float().to(device)
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    z = torch_logits(model, images_u8, batch, device)
    if cuda:
        torch.cuda.synchronize()
    return z, time.perf_counter() - t0


def gpu_cpu_check(cpu_logits, gpu_logits, max_abs: float = GPU_REF_MAX_ABS) -> dict:
    """Approved criterion: argmax agreement 100 % and max |logit difference| strictly below 1e-4."""
    r = parity(cpu_logits, gpu_logits, max_abs)
    d = np.abs(np.asarray(cpu_logits, np.float64) - np.asarray(gpu_logits, np.float64))
    r.update({"mean_abs_logit_diff": float(d.mean()), "worst_row": int(d.max(1).argmax()),
              "n_argmax_disagreements": int((np.asarray(cpu_logits).argmax(1) != np.asarray(gpu_logits).argmax(1)).sum()),
              "criterion": f"argmax agreement 1.0 and max |diff| < {max_abs:g}"})
    return r


def save_torch_ref(ref_dir, src: str, logits, labels, indices, meta: dict) -> dict:
    """One source run: logits, labels and indices in one atomic .npz, then its manifest (written last: a manifest
    implies a complete file)."""
    d = Path(ref_dir) / src
    d.mkdir(parents=True, exist_ok=True)
    arr = {"logits": np.asarray(logits, np.float32), "labels": np.asarray(labels, np.int64), "indices": np.asarray(indices, np.int64)}
    man = {**json.loads(json.dumps(meta, default=float)), "source_run": src, "n": int(len(arr["labels"])),
           **{f"{k}_sha256": array_sha256(v) for k, v in arr.items()}}
    man["npz_sha256"] = _atomic_npz(d / "logits.npz", **arr)
    man["manifest_written"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _atomic_json(d / "manifest.json", man)
    return man


def load_torch_ref(ref_dir, src: str, labels, indices, expect: dict):
    """Verified reference logits of one source run: manifest present, .npz SHA-256, array SHA-256, labels and indices
    equal to the given ones, and every expected metadata value equal. Returns (logits, manifest, manifest SHA-256)."""
    d = Path(ref_dir) / src
    mp, zp = d / "manifest.json", d / "logits.npz"
    if not mp.exists() or not zp.exists():
        raise PermissionError(f"{src}: PyTorch reference missing ({mp})")
    man = json.load(open(mp, encoding="utf-8"))
    if file_sha256(zp) != man.get("npz_sha256"):
        raise PermissionError(f"{src}: reference file modified (SHA-256 differs from its manifest)")
    with np.load(zp) as f:
        z, y, idx = f["logits"], f["labels"], f["indices"]
    for k, v in (("logits", z), ("labels", y), ("indices", idx)):
        if array_sha256(v) != man.get(f"{k}_sha256"):
            raise PermissionError(f"{src}: reference {k} differ from the manifest")
    if not (np.array_equal(y, np.asarray(labels, np.int64)) and np.array_equal(idx, np.asarray(indices, np.int64))):
        raise PermissionError(f"{src}: reference labels or indices differ from the validation split")
    bad = [k for k, v in json.loads(json.dumps(expect, default=float)).items() if man.get(k) != v]
    if bad or man.get("source_run") != src:
        raise PermissionError(f"{src}: reference provenance differs: {bad or ['source_run']}")
    return z, man, file_sha256(mp)


CPU_LOCK_ENV_FIELDS = ("cpu_model", "cpu_family_model", "cpuid_flags", "proc_cpuinfo_flags", "logical_cores", "physical_cores",
                       "machine", "onnxruntime", "onnxruntime_build")


def cpu_lock(env: dict, eval_batch: int = EVAL_BATCH, eval_threads: int = EVAL_THREADS) -> dict:
    """Hardware and runtime characteristics that change ONNX Runtime's CPU kernels, plus the scientific settings."""
    lock = {k: env.get(k) for k in CPU_LOCK_ENV_FIELDS}
    lock.update({"providers": ["CPUExecutionProvider"], "session_options": SESSION_OPTIONS,
                 "eval_batch": int(eval_batch), "eval_intra_op_num_threads": int(eval_threads)})
    return json.loads(json.dumps(lock))


def cpu_lock_differences(frozen: dict, current: dict) -> list:
    return [{"field": k, "frozen": frozen.get(k), "current": current.get(k)}
            for k in sorted(set(frozen) | set(current)) if frozen.get(k) != current.get(k)]


def check_cpu_lock(frozen: dict, current: dict, attempts_log=None, mode: str = "", platform_label: str = "") -> None:
    """Every check is appended to the attempts log (JSON lines), then any difference stops the run. No override."""
    diff = cpu_lock_differences(frozen, current)
    if attempts_log is not None:
        Path(attempts_log).parent.mkdir(parents=True, exist_ok=True)
        with open(attempts_log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"date": time.strftime("%Y-%m-%d %H:%M:%S"), "mode": mode, "platform": platform_label,
                                "compatible": not diff, "differences": diff, "cpu_model": current.get("cpu_model"),
                                "cpu_family_model": current.get("cpu_family_model")}) + "\n")
    if diff:
        raise PermissionError(
            f"CPU lock: this runtime differs from the CPU frozen by E5_REPORT: {diff}. Nothing was read. Procedure: "
            "Runtime > Disconnect and delete runtime, reconnect (new VM) and rerun; every attempt is logged in "
            "E5_cpu_lock_attempts.jsonl. If no compatible CPU can be obtained, stop and send that log: any other "
            "choice needs an explicit decision before the test is read.")


class StepStore:
    """Resumable record of completed steps (state.json, atomic). Each step keeps the SHA-256 of its files and its
    JSON data. Opening a store saved in another context (configuration, code, CPU, data, references) is refused;
    a recorded file that is missing or modified stops the run (never recomputed silently); a step not recorded is
    (re)computed. Paths are stored relative to `base`."""

    def __init__(self, root, context: dict, base=None):
        self.root = Path(root)
        self.base = Path(base) if base is not None else self.root.parent
        self.root.mkdir(parents=True, exist_ok=True)
        self.path = self.root / "state.json"
        ctx = json.loads(json.dumps(context, default=str))
        self.resumed, self.computed = [], []
        if self.path.exists():
            st = json.load(open(self.path, encoding="utf-8"))
            diff = sorted(k for k in set(st["context"]) | set(ctx) if st["context"].get(k) != ctx.get(k))
            if diff:
                raise PermissionError(f"saved state {self.path} comes from another context (differs: {diff}): no resume. "
                                      "Restore the same context, or decide explicitly to start a new state folder.")
            self.state = st
        else:
            self.state = {"context": ctx, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": {}}
            _atomic_json(self.path, self.state)

    def rel(self, p) -> str:
        return Path(os.path.relpath(Path(p), self.base)).as_posix()

    def file(self, entry: dict, i: int = 0) -> Path:
        return self.base / list(entry["files"])[i]

    def get(self, key: str):
        e = self.state["steps"].get(key)
        if e is None:
            return None
        for rel, h in e["files"].items():
            p = self.base / rel
            if not p.exists() or file_sha256(p) != h:
                raise PermissionError(f"{key}: saved file {rel} missing or modified: stop (no silent recomputation)")
        return e

    def put(self, key: str, files, data: dict, seconds: float) -> dict:
        e = {"files": {self.rel(p): file_sha256(p) for p in files}, "data": json.loads(json.dumps(data, default=float)),
             "seconds": float(seconds), "date": time.strftime("%Y-%m-%d %H:%M:%S")}
        self.state["steps"][key] = e
        _atomic_json(self.path, self.state)
        return e

    def run(self, key: str, fn, hook=None) -> dict:
        e = self.get(key)
        if e is not None:
            self.resumed.append(key)
            return e
        if hook:
            hook(key)
        t0 = time.perf_counter()
        files, data = fn()
        self.computed.append(key)
        return self.put(key, files, data, time.perf_counter() - t0)


def _npz_logits(path) -> np.ndarray:
    with np.load(path) as f:
        return f["logits"]


def build_and_validate(sources: dict, val_x, val_y, calib_x, onnx_dir, store: StepStore, load_model, torch_ref=None,
                       variants=VARIANTS, hook=None, eval_batch: int = EVAL_BATCH, eval_threads: int = EVAL_THREADS):
    """The E5 validation pipeline, resumable step by step: export -> pre-process -> CR7 parity on every given
    validation image -> INT8 variants (static: MinMax, Percentile only by the frozen rule) -> validation logits,
    metrics, T_INT8, graph description. sources: {run: {path, sha256, model, T, tau}}; load_model(source) -> CPU model;
    calib_x: the 512 selected train images (uint8, in calibration order); torch_ref: {run: verified reference logits}
    or None (PyTorch FP32 on this CPU). Final ONNX files go to onnx_dir; intermediate files to store.root/work.
    A technical failure of a variant is recorded (diagnostic kept, never retried silently); a missing or modified
    saved file stops the run. Returns (records, timings)."""
    import gc
    import shutil
    from src.calibration import fit_temperature
    from src.evaluate import exact_metrics

    onnx_dir = Path(onnx_dir)
    onnx_dir.mkdir(parents=True, exist_ok=True)
    work = store.root / "work"
    work.mkdir(parents=True, exist_ok=True)
    var = {v[0]: dict(zip(("id", "source_run", "model", "method"), v)) for v in variants}
    pos = np.arange(len(calib_x))
    rec, timing = {}, {}
    for src in dict.fromkeys(v[1] for v in variants):
        s = sources[src]
        is_m = src == M_STAR
        holder = {}

        def get_model():
            if "m" not in holder:
                mem_guard(f"{src}: before loading the checkpoint")
                holder["m"] = load_model(s)
            return holder["m"]

        pre = onnx_dir / f"E5-{src}-fp32.onnx"

        def do_export():
            raw = work / f"{src}-raw.onnx"
            io = export_fp32(get_model(), raw, pre)
            os.remove(raw)
            mem_report(f"{src}: after export and pre-process")
            return [pre], {"io": io}

        e_exp = store.run(f"export:{src}", do_export, hook)
        timing[f"{src}/export"] = e_exp["seconds"]
        if torch_ref is None:
            def do_torch():
                p = work / f"torch-cpu-{src}.npz"
                _atomic_npz(p, logits=torch_logits(get_model(), val_x))
                return [p], {"device": "cpu", "batch": TORCH_BATCH}

            e_t = store.run(f"torch_cpu:{src}", do_torch, hook)
            zt = _npz_logits(store.file(e_t))
            timing[f"{src}/torch_val"] = e_t["seconds"]
        else:
            zt = np.asarray(torch_ref[src], np.float32)
        if len(zt) != len(val_y):
            raise ValueError(f"{src}: reference has {len(zt)} rows for {len(val_y)} validation images")
        holder.clear()
        gc.collect()
        mem_report(f"{src}: PyTorch model released")

        def do_fp32():
            mem_guard(f"{src}: before ONNX FP32 inference")
            p, t = work / f"E5-{src}-fp32-val.npz", {}
            _atomic_npz(p, logits=onnx_logits(pre, val_x, eval_batch, eval_threads, timing=t))
            gc.collect()
            mem_report(f"{src}: after ONNX FP32 inference, session released")
            return [p], t

        e32 = store.run(f"fp32_val:{src}", do_fp32, hook)
        z32 = _npz_logits(store.file(e32))
        timing[f"{src}/fp32_val"] = e32["seconds"]
        par = parity(zt, z32)
        fid = f"E5-{src}-fp32"
        f1_32 = exact_metrics(z32, val_y)["macro_f1"]
        rec[fid] = {**var[fid], "onnx": pre.name, "files": model_files_sha256(pre), "io": e_exp["data"]["io"], "parity": par,
                    "graph": graph_info(pre), "T_fp32": s["T"], "tau": s["tau"] if is_m else None,
                    "source_checkpoint_sha256": s["sha256"], "val_logits": z32, "eval_timing": e32["data"],
                    "val_metrics": classification_metrics(z32, val_y, s["T"], None, s["tau"] if is_m else None),
                    "compatible": par["passed"], "diagnostic": None if par["passed"] else "CR7 parity failed: variant stopped"}
        for vid in [v for v in var if var[v]["source_run"] == src and var[v]["method"] != "fp32"]:
            method = var[vid]["method"]
            r = {**var[vid], "fp32_reference": fid}
            if not par["passed"]:
                rec[vid] = {**r, "compatible": False, "diagnostic": "FP32 reference failed CR7: not quantized"}
                continue
            failed = store.get(f"failed:{vid}")
            if failed is not None:
                store.resumed.append(f"failed:{vid}")
                rec[vid] = {**r, "compatible": False, "diagnostic": failed["data"]["diagnostic"]}
                continue
            try:
                def candidate(cal):
                    tag = cal or "dynamic"

                    def do_q():
                        mem_guard(f"{vid}: before quantization ({tag})")
                        q = work / f"{vid}-{tag}.onnx"
                        qi = quantize_isolated(pre, q, method, calib_x, pos, calibration=cal or "MinMax")
                        return [q], qi

                    qe = store.run(f"quant:{vid}:{tag}", do_q, hook)
                    q = store.file(qe)

                    def do_v():
                        mem_guard(f"{vid}: before INT8 inference ({tag})")
                        p, t = work / f"{vid}-{tag}-val.npz", {}
                        _atomic_npz(p, logits=onnx_logits(q, val_x, eval_batch, eval_threads, timing=t))
                        gc.collect()
                        mem_report(f"{vid}: after INT8 inference ({tag}), session released")
                        return [p], t

                    ze = store.run(f"int8_val:{vid}:{tag}", do_v, hook)
                    timing[f"{vid}/quantize_{tag}"], timing[f"{vid}/int8_val_{tag}"] = qe["seconds"], ze["seconds"]
                    return q, qe, _npz_logits(store.file(ze)), ze

                q, qe, zq, ze = candidate("MinMax" if method == "static" else None)
                if method == "static":
                    tries = {"MinMax": exact_metrics(zq, val_y)["macro_f1"]}
                    choice = choose_static(f1_32, tries["MinMax"])
                    if choice.get("needs") == "Percentile":
                        cp = candidate("Percentile")
                        tries["Percentile"] = exact_metrics(cp[2], val_y)["macro_f1"]
                        choice = choose_static(f1_32, tries["MinMax"], tries["Percentile"])
                        if choice["chosen"] == "Percentile":
                            q, qe, zq, ze = cp
                    r["static_choice"], r["static_tries_val_macro_f1"] = choice, tries
                final = onnx_dir / f"{vid}.onnx"

                def do_final():
                    tmp = final.with_name(final.name + ".tmp")
                    shutil.copyfile(q, tmp)
                    os.replace(tmp, final)
                    return [final], {"from": store.rel(q), "from_sha256": file_sha256(q)}

                fe = store.run(f"final:{vid}", do_final, hook)
                if fe["data"]["from"] != store.rel(q) or file_sha256(final) != fe["data"]["from_sha256"]:
                    raise PermissionError(f"{vid}: final ONNX file does not come from the chosen candidate")
                Tq = fit_temperature([zq.astype(np.float64)], [val_y])
                info = graph_info(final, fp32_reference=pre)
                ok = bool(np.isfinite(zq).all())
                r.update({"onnx": final.name, "files": model_files_sha256(final), "quantization": qe["data"], "graph": info,
                          "coverage_note": dynamic_coverage_note(info) if method == "dynamic" else None,
                          "T_fp32": s["T"], "T_int8": Tq["T"], "T_int8_fit": Tq, "tau": s["tau"] if is_m else None,
                          "source_checkpoint_sha256": s["sha256"], "val_logits": zq, "eval_timing": ze["data"], "compatible": ok,
                          "diagnostic": None if ok else "non-finite validation logits",
                          "val_metrics": classification_metrics(zq, val_y, s["T"], Tq["T"], s["tau"] if is_m else None),
                          "val_paired": paired_bootstrap(val_y, z32, zq), "size_ratio": os.path.getsize(pre) / os.path.getsize(final)})
                if is_m:
                    r["val_selective"] = {"T_fp32": selective_detail(zq, val_y, s["T"], s["tau"]),
                                          "T_int8": selective_detail(zq, val_y, Tq["T"], s["tau"])}
            except PermissionError:
                raise
            except Exception as e:  # noqa: BLE001 - technical failure: diagnostic kept, variant declared incompatible
                diag = f"{type(e).__name__}: {e}"
                store.put(f"failed:{vid}", [], {"diagnostic": diag}, 0.0)
                r = {**var[vid], "fp32_reference": fid, "compatible": False, "diagnostic": diag}
            rec[vid] = r
        gc.collect()
        mem_report(f"{src}: done")
    return rec, timing


def jsonable(rec: dict) -> dict:
    return {k: {kk: vv for kk, vv in v.items() if kk != "val_logits"} for k, v in rec.items()}


def batch_diagnostic(z_a, z_b, labels, T: float, tau: dict | None = None, names=("batch_1", "batch_256")) -> dict:
    """Effect of the evaluation batch size alone (same images, same graph, same temperature T for both): prediction
    agreement and changes, logit and probability differences, accuracy, macro-F1, AUROC and calibration (ECE, NLL,
    Brier) per batch size, temperature refitted per batch size (descriptive), and for M* the selective metrics at tau
    with every image whose accept / flag decision changes."""
    from src.calibration import accepted, calibrated_confidence, fit_temperature
    from src.evaluate import softmax

    y = np.asarray(labels).reshape(-1)
    za, zb = np.asarray(z_a, np.float32), np.asarray(z_b, np.float32)
    d = np.abs(za.astype(np.float64) - zb)
    pa, pb = softmax(za.astype(np.float64) / T), softmax(zb.astype(np.float64) / T)
    ya, yb = za.argmax(1), zb.argmax(1)
    ch = np.flatnonzero(ya != yb)
    a, b = names
    out = {"n": int(len(y)), "temperature": float(T), "bit_identical": bool(np.array_equal(za, zb)),
           "argmax_agreement": float((ya == yb).mean()), "n_prediction_changes": int(len(ch)),
           "prediction_changes": [{"row": int(i), "label": int(y[i]), a: int(ya[i]), b: int(yb[i])} for i in ch],
           "logit_abs_diff": {"max": float(d.max()), "mean": float(d.mean()), "p99_of_row_max": float(np.percentile(d.max(1), 99))},
           "prob_abs_diff_max": float(np.abs(pa - pb).max()),
           "confidence_abs_diff_max": float(np.abs(pa.max(1) - pb.max(1)).max()),
           "metrics": {a: classification_metrics(za, y, T, None, tau), b: classification_metrics(zb, y, T, None, tau)},
           "T_refit_descriptive": {a: fit_temperature([za.astype(np.float64)], [y])["T"],
                                   b: fit_temperature([zb.astype(np.float64)], [y])["T"]}}
    if tau is not None:
        ca, cb = calibrated_confidence(za, T), calibrated_confidence(zb, T)
        acc_a, acc_b = accepted(ca, tau), accepted(cb, tau)
        sw = np.flatnonzero(acc_a != acc_b)
        out["selective"] = {a: selective_detail(za, y, T, tau), b: selective_detail(zb, y, T, tau)}
        out["n_accept_flag_changes"] = int(len(sw))
        out["accept_flag_changes"] = [{"row": int(i), "label": int(y[i]), f"pred_{a}": int(ya[i]), f"pred_{b}": int(yb[i]),
                                       f"conf_{a}": float(ca[i]), f"conf_{b}": float(cb[i]), f"accepted_{a}": bool(acc_a[i]),
                                       f"accepted_{b}": bool(acc_b[i]), f"correct_{a}": bool(ya[i] == y[i]),
                                       f"correct_{b}": bool(yb[i] == y[i])} for i in sw]
    return out


def threads_equivalence(z_ref, z_other) -> dict:
    d = np.abs(np.asarray(z_ref, np.float64) - np.asarray(z_other, np.float64))
    return {"bit_identical": bool(np.array_equal(z_ref, z_other)), "max_abs_logit_diff": float(d.max()),
            "argmax_agreement": float((np.asarray(z_ref).argmax(1) == np.asarray(z_other).argmax(1)).mean())}


def project_costs(per_image_s: dict, session_s: dict, export_s: dict, quantize_s: dict, percentile: dict | None = None,
                  bench_s: float | None = None, torch_ref_s: float | None = None, n_val: int = 10004, n_test: int = 7180) -> dict:
    """Cost projection with fixed and proportional parts kept apart. per_image_s / session_s: {variant: seconds} of
    ONNX inference per image and of session creation (scientific batch and threads); export_s: {source: s};
    quantize_s: {variant: s} (MinMax or dynamic, fixed: independent of the number of evaluated images);
    percentile: {"variant", "quantize_s", "per_image_s", "session_s"} (conditional: only if the frozen rule triggers
    on the full validation); bench_s: E5_BENCHMARK (fixed); torch_ref_s: E5_TORCH_REF on the T4. Excludes data
    loading, package installation and Colab set-up."""
    rep_fixed = sum(export_s.values()) + sum(quantize_s.values()) + sum(session_s.values())
    rep_prop = sum(per_image_s.values()) * n_val
    test_fixed, test_prop = sum(session_s.values()), sum(per_image_s.values()) * n_test
    pct = (percentile["quantize_s"] + percentile["session_s"] + percentile["per_image_s"] * n_val) if percentile else 0.0
    base = rep_fixed + rep_prop + test_fixed + test_prop + (bench_s or 0.0) + (torch_ref_s or 0.0)
    return {"E5_TORCH_REF_s": torch_ref_s,
            "E5_REPORT_cpu": {"fixed_s": rep_fixed, "proportional_s": rep_prop, "total_s": rep_fixed + rep_prop},
            "E5_REPORT_percentile_conditional_s": pct if percentile else None,
            "E5_TEST": {"fixed_s": test_fixed, "proportional_s": test_prop, "total_s": test_fixed + test_prop},
            "E5_BENCHMARK_s": bench_s, "total_without_percentile_s": base, "total_with_percentile_s": base + pct,
            "n_val": n_val, "n_test": n_test,
            "note": "linear estimate: fixed costs (export, quantization, sessions, benchmark) counted once, inference per "
                    "image times the number of images; data loading, installation and Colab set-up excluded"}

if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--quantize-child":
    _quantize_child(sys.argv[2])
