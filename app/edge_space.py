"""Data of the Edge AI space (step 7.4): M* FP32 ONNX vs dynamic INT8 ONNX (E5).

Every number comes from the published QR0 layer (results/QR0) or from the archived E5 JSON files of results/, with
its file and field. Test metrics (7,180 test images, Colab CPU) and latencies (50 validation images, three benchmark
sessions) are kept apart. Nothing about robustness (E4) or explanations (E6) is carried over to INT8.
"""

from __future__ import annotations

import re

from app.qr0 import QR0Store
from app.results_store import ResultsStore

FP32, INT8 = "E5-E2-DIR05-s0-fp32", "E5-E2-DIR05-s0-dynamic"
SESSIONS = [  # key, short label, scientific status
    ("local-pc_session2", "Local · Session 2", "reference", "Local PC, descriptive reference designated after the measurements"),
    ("local-pc_session1", "Local · Session 1", "sensitivity", "Local PC, sensitivity analysis (other applications open, higher load)"),
    ("colab-cpu", "Colab CPU", "separate", "Second platform: the Colab CPU of the test evaluation, lock checked"),
]
PERF_ROWS = [("accuracy", "performance.accuracy", "Accuracy", "pct"), ("macro_f1", "performance.macro_f1", "Macro F1", "pct"),
             ("auroc", "performance.auroc_macro_exact", "AUROC (macro, exact)", "pct"),
             ("ece", "reliability.ece_after_ts", "Calibrated ECE", "dec4"), ("nll", "reliability.nll_after_ts", "Calibrated NLL", "dec4"),
             ("aurc", "reliability.aurc_after_ts", "AURC", "dec5"), ("coverage", "reliability.coverage_at_tau", "Coverage at τ", "pct"),
             ("accuracy_accepted", "reliability.accuracy_accepted_at_tau", "Accuracy among accepted", "pct"),
             ("n_accepted", "reliability.n_accepted_at_tau", "Accepted images", "int"),
             ("errors_accepted", "reliability.errors_accepted_at_tau", "Errors among accepted", "int")]


def short_cpu(model: str) -> str:
    """'13th Gen Intel(R) Core(TM) i7-13650HX' -> 'i7-13650HX'; 'Intel(R) Xeon(R) CPU @ 2.20GHz' -> 'Xeon 2.20 GHz'."""
    m = re.search(r"\b(i[3579]-\w+)\b", model or "")
    if m:
        return m.group(1)
    m = re.search(r"Xeon.*?@\s*([\d.]+)\s*GHz", model or "")
    if m:
        return f"Xeon {m.group(1)} GHz"
    return model or "unknown CPU"


def _with_p95_source(d: dict) -> dict:
    out = dict(d)
    f = d["source"]["field"]
    out["source_p50"] = dict(d["source"])
    out["source_p95"] = {"file": d["source"]["file"], "field": re.sub(r"\.p50_ms$", ".p95_ms", f)}
    return out


def _src(file, field, **meta):
    return {"file": file, "field": field, **{k: v for k, v in meta.items() if v is not None}}


def edge_payload(q: QR0Store, r: ResultsStore) -> dict:
    cell = lambda ind, v: q.cell(f"{ind}.{v}.seed_0")  # noqa: E731
    lat_cells = {"fp32": cell("efficiency.latency_p50_ms_local", "FP32ONNX")["cell"], "int8": cell("efficiency.latency_p50_ms_local", "INT8")["cell"]}
    sessions = []
    for key, label, status, status_text in SESSIONS:
        rel = f"E5_benchmark/{key}/E5_latency_{'colab-cpu' if key == 'colab-cpu' else 'local-pc'}.json"
        hw = r._json(rel)["hardware"]
        flags = hw.get("cpuid_flags") or {}
        lat = {m: {f"t{th}": _with_p95_source(c["sessions"][f"{key}.threads_{th}"]) for th in "01"} for m, c in lat_cells.items()}
        speed = {f"t{th}": r.value(rel, ["speedup_p50_fp32_over_int8", INT8, th], note="archived ratio p50 FP32 / p50 INT8") for th in "01"}
        sessions.append({"key": key, "label": label, "status": status, "status_text": status_text,
                         "platform": lat["int8"]["t0"]["platform"],
                         "hardware": {"cpu_model": hw.get("cpu_model"), "cpu_short": short_cpu(hw.get("cpu_model")),
                                      "logical_cores": hw.get("logical_cores"),
                                      "physical_cores": hw.get("physical_cores"), "avx2": flags.get("avx2"),
                                      "avx_vnni": flags.get("avx_vnni"), "avx512_vnni": flags.get("avx512_vnni"),
                                      "onnxruntime": hw.get("onnxruntime"), "source": _src(f"results/{rel}", "hardware")},
                         "latency": lat, "speedup": speed})
    size = {m: cell("efficiency.onnx_size_mb", v) for m, v in (("fp32", "FP32ONNX"), ("int8", "INT8"))}
    b32, b8 = size["fp32"]["cell"]["bytes"], size["int8"]["cell"]["bytes"]
    paired = r.value("E5_test_summary.json", ["paired", INT8, "paired"], model=f"M* ({INT8} vs {FP32})", engine="ONNX Runtime CPU",
                     split="test (7,180 images)", platform="Colab CPU (E5_TEST)", note="paired bootstrap, image level")
    hyp = r.value("E5_test_summary.json", ["paired", INT8, "hypotheses"], note="pre-registered readings of E5")
    perf = []
    for key, ind, label, kind in PERF_ROWS:
        perf.append({"key": key, "label": label, "kind": kind, "fp32": cell(ind, "FP32ONNX"), "int8": cell(ind, "INT8")})
    variants = []
    for rid, row in r._json("E5_test_summary.json")["per_variant"].items():
        fz = r.freeze_value(rid, [])["value"]
        variants.append({"run_id": rid, "source_run": fz["source_run"], "method": fz["method"], "bytes": fz["graph"]["bytes"],
                         "quantized_ops": fz["graph"].get("quantized_ops", {}),
                         "int8_weight_share": fz["graph"].get("share_of_fp32_weight_elements_in_int8"),
                         "accuracy": row["metrics"]["accuracy"], "macro_f1": row["metrics"]["macro_f1"],
                         "latency_p50_ms": r._json("E5_benchmark/local-pc_session2/E5_latency_local-pc.json")["latency"][rid]["0"]["p50_ms"],
                         "source": {"metrics": f"results/E5_test_summary.json · per_variant.{rid}.metrics",
                                    "bytes": f"results/freeze.json · {rid}.graph.bytes, quantized_ops, share_of_fp32_weight_elements_in_int8",
                                    "latency": f"results/E5_benchmark/local-pc_session2/E5_latency_local-pc.json · latency.{rid}.0.p50_ms"}})
    ref = lat_cells["int8"]
    bench_idx = r.freeze_value("E5-decision", ["bench_indices"])
    return {
        "sessions": sessions, "default_session": SESSIONS[0][0],
        "bench": {"n_images": len(bench_idx["value"]), "n_images_source": {"file": "results/freeze.json", "field": "E5-decision.bench_indices",
                                                                           "formula": "len(bench_indices)"},
                  "warmup": ref["warmup"], "runs": ref["runs"], "threads": ref["threads"], "split": ref["split"], "note": ref["note"]},
        "variant_latency_reference": "local PC, session 2, automatic threads (fixed reference of this table)",
        "size": {"fp32": size["fp32"], "int8": size["int8"], "bytes_fp32": b32, "bytes_int8": b8,
                 "ratio": {"value": b32 / b8, "source": {"formula": "bytes FP32 / bytes INT8", "cells": [size["fp32"]["source"]["qr0_cell"], size["int8"]["source"]["qr0_cell"]]}},
                 "reduction": {"value": 1 - b8 / b32, "source": {"formula": "1 - bytes INT8 / bytes FP32"}}},
        "performance": perf, "test_split": perf[0]["int8"]["source"]["split"],
        "paired": paired, "hypotheses": hyp, "stability": q.stability(),
        "provenance": {"e5_onnx": q.provenance("e5_onnx"), "e5_benchmark": q.provenance("e5_benchmark")},
        "limits": r._json("E5_test_summary.json")["limits"],
        "variants": variants,
    }
