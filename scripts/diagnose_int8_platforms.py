"""Descriptive diagnostic of the M* INT8 differences between the archived Colab CPU logits and this computer.

    .venv-app\\Scripts\\python.exe scripts/diagnose_int8_platforms.py [--out runs/app_review/7.2]

Scope (step 7.2, decision of 19/12/2026): the 18 application examples only, all from the VALIDATION split; no test
image or label is read; no new experiment. Archived side: E5_REPORT validation logits (Colab CPU, batch 1, verified
SHA-256). Local side: the same frozen ONNX files run by the application code on this computer. FP32 is reported as a
control. The output describes the differences; it does not attribute them to a cause.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api import services  # noqa: E402
from app.config import VARIANTS  # noqa: E402
from app.labels import SHORT  # noqa: E402
from src.calibration import accepted, calibrated_confidence, conf_bin  # noqa: E402
from src.edge import INPUT_NAME, OUTPUT_NAME, make_session, to_input  # noqa: E402


def cpu_local() -> dict:
    """Same CPU description function as the E5 benchmark (src.edge.cpu_report: CPUID leaf 7 flags, cores, versions)."""
    from src.edge import cpu_report

    return {**cpu_report(), "flags_source": "src.edge.cpu_report (CPUID, same function as the E5 benchmark)"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/app_review/7.2")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)

    s = services()
    reg, cfg = s.registry, s.config
    reg.verify_named("E5_val_logits.npz")
    tau = reg.tau
    spec = {k: s.inference.spec(k) for k in VARIANTS}
    with np.load(cfg.val_logits) as f:
        arch = {k: f[rid] for k, rid in VARIANTS.items()}
    one_thread = make_session(reg.verify_named(spec["int8"].onnx_path.name), 1)

    rows = []
    for e in s.examples.public():
        img = s.examples.array(e["position"])
        x = to_input(img[None])
        row = {"position": e["position"], "val_index": e["index"], "reason": e["reason"], "label": SHORT[e["label"]]}
        for k in ("int8", "fp32"):
            T = spec[k].temperature
            za = arch[k][e["index"]][None].astype(np.float32)
            zl = s.inference.session(k).run([OUTPUT_NAME], {INPUT_NAME: x})[0].astype(np.float32)
            ca, cl = float(calibrated_confidence(za, T)[0]), float(calibrated_confidence(zl, T)[0])
            ba, bl = int(conf_bin(np.array([ca]), tau["bins"])[0]), int(conf_bin(np.array([cl]), tau["bins"])[0])
            srt_a, srt_l = np.sort(za[0])[::-1], np.sort(zl[0])[::-1]
            row[k] = {
                "archived_colab": {"class": SHORT[int(za.argmax())], "confidence": ca, "bin": ba,
                                   "accepted": bool(accepted(np.array([ca]), tau)[0]), "bins_from_threshold": ba - tau["threshold_bin"],
                                   "top2_logit_margin": float(srt_a[0] - srt_a[1])},
                "local": {"class": SHORT[int(zl.argmax())], "confidence": cl, "bin": bl,
                          "accepted": bool(accepted(np.array([cl]), tau)[0]), "bins_from_threshold": bl - tau["threshold_bin"],
                          "top2_logit_margin": float(srt_l[0] - srt_l[1])},
                "abs_delta_confidence": abs(cl - ca), "max_abs_delta_logit": float(np.abs(zl - za).max()),
                "class_changed": int(za.argmax()) != int(zl.argmax()),
                "status_changed": bool(accepted(np.array([ca]), tau)[0]) != bool(accepted(np.array([cl]), tau)[0]),
            }
            if k == "int8":
                z1 = one_thread.run([OUTPUT_NAME], {INPUT_NAME: x})[0]
                row[k]["local_1_thread_equals_default_threads"] = bool(np.array_equal(z1, zl))
        rows.append(row)

    def stats(key, k):
        v = [r[k][key] for r in rows]
        return {"max": max(v), "median": statistics.median(v), "mean": statistics.fmean(v)}

    worst = max(rows, key=lambda r: r["int8"]["abs_delta_confidence"])
    colab = json.loads((cfg.results_dir / "E5_report_cpu.json").read_text(encoding="utf-8"))["cpu_lock"]
    report = {
        "scope": "18 validation examples of the application (scripts/build_examples.py); no test image or label read",
        "archived_source": {"file": str(cfg.val_logits.relative_to(cfg.repo_root)) if cfg.val_logits.is_relative_to(cfg.repo_root) else str(cfg.val_logits),
                            "sha256_checked_against": "results/freeze.json :: E5-decision.val_logits_sha256",
                            "producer": "E5_REPORT, Colab CPU, batch 1, ONNX Runtime default intra-op threads"},
        "temperatures": {k: spec[k].temperature for k in VARIANTS}, "tau": tau,
        "platforms": {"archived_colab_cpu": {**{k: colab[k] for k in ("cpu_model", "cpu_family_model", "logical_cores",
                                                                      "physical_cores", "onnxruntime", "onnxruntime_build")},
                                             "flags": colab["proc_cpuinfo_flags"], "source": "results/E5_report_cpu.json"},
                      "local": cpu_local(),
                      "local_archived_benchmark_record": {
                          **json.loads((cfg.results_dir / "E5_benchmark" / "local-pc_session2" / "E5_latency_local-pc.json")
                                       .read_text(encoding="utf-8"))["hardware"],
                          "source": "results/E5_benchmark/local-pc_session2/E5_latency_local-pc.json :: hardware"}},
        "summary": {k: {"abs_delta_confidence": stats("abs_delta_confidence", k),
                        "max_abs_delta_logit": stats("max_abs_delta_logit", k),
                        "class_changes": sum(r[k]["class_changed"] for r in rows),
                        "status_changes": sum(r[k]["status_changed"] for r in rows)} for k in ("int8", "fp32")},
        "largest_int8_difference": {"position": worst["position"], "val_index": worst["val_index"], "reason": worst["reason"],
                                    **worst["int8"]},
        "int8_threads_1_vs_default_identical_on_all": all(r["int8"]["local_1_thread_equals_default_threads"] for r in rows),
        "interpretation_limits": ("Descriptive only. The two processors expose different instruction sets (see "
                                  "platforms.flags), and ONNX Runtime can select different integer kernels per CPU; this "
                                  "is a plausible explanation that this diagnostic does not demonstrate."),
        "rows": rows,
    }
    (out / "int8_platform_diagnostic.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    L = ["| pos | val idx | reason | label | Colab INT8 conf | local INT8 conf | abs delta | Colab / local class | "
         "Colab / local status | bins from tau (Colab / local) | max abs delta logit |", "|" + "---|" * 11]
    for r in rows:
        a, l, d = r["int8"]["archived_colab"], r["int8"]["local"], r["int8"]
        st = lambda v: "acc" if v["accepted"] else "rev"  # noqa: E731
        L.append(f"| {r['position']} | {r['val_index']} | {r['reason']} | {r['label']} | {a['confidence']:.6f} | "
                 f"{l['confidence']:.6f} | {d['abs_delta_confidence']:.2e} | {a['class']} / {l['class']} | "
                 f"{st(a)} / {st(l)} | {a['bins_from_threshold']:+d} / {l['bins_from_threshold']:+d} | "
                 f"{d['max_abs_delta_logit']:.4f} |")
    (out / "int8_platform_diagnostic.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(json.dumps({k: report[k] for k in ("summary", "largest_int8_difference", "int8_threads_1_vs_default_identical_on_all")}, indent=1))
    print("platforms:", json.dumps(report["platforms"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
