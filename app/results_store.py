"""Read-only access to the archived results, each value carrying its source (decisions D7-12 and D7-13).

A value is a dict ``{"value", "source": {"file", "field", "model", "engine", "split", "platform", "note"}}``. No metric
is written in the code: every number displayed comes from a file of ``results/`` (or from the verified frozen
register), and the same function is used by the interface and by the tests.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from app.config import BENCHMARK_SESSION, BENCHMARK_THREADS, VARIANTS, AppConfig


def _get(obj, path: list):
    for k in path:
        obj = obj[k]
    return obj


class ResultsStore:
    def __init__(self, config: AppConfig):
        self.config = config

    @lru_cache(maxsize=None)
    def _json(self, rel: str) -> dict:
        return json.loads((self.config.results_dir / rel).read_text(encoding="utf-8"))

    def value(self, rel: str, path: list, **meta) -> dict:
        return {"value": _get(self._json(rel), path), "source": {"file": f"results/{rel}",
                "field": ".".join(str(p) for p in path), **meta}}

    def freeze_value(self, run_id: str, path: list, **meta) -> dict:
        entries = {e["run_id"]: e["items"] for e in self._json("freeze.json")}
        return {"value": _get(entries[run_id], path), "source": {"file": "results/freeze.json",
                "field": f"{run_id}." + ".".join(str(p) for p in path), **meta}}

    def overview(self) -> dict:
        """Model performance and coverage cards of the Overview screen, for M* INT8 dynamic and M* FP32 (ONNX, E5)."""
        out = {}
        for key, rid in VARIANTS.items():
            common = {"model": f"M* ({rid})", "engine": "ONNX Runtime CPU", "split": "test (7,180 images)",
                      "platform": "Colab CPU (E5_TEST)"}
            T = "calibration_T_int8" if key == "int8" else "calibration_T_fp32"
            sel = "selective_T_int8" if key == "int8" else "selective_T_fp32"
            pv = ["per_variant", rid]
            out[key] = {
                "accuracy": self.value("E5_test_summary.json", pv + ["metrics", "accuracy"], **common),
                "macro_f1": self.value("E5_test_summary.json", pv + ["metrics", "macro_f1"], **common),
                "auroc": self.value("E5_test_summary.json", pv + ["metrics", "auroc_macro"], **common),
                "ece": self.value("E5_test_summary.json", pv + ["metrics", T, "ece"], **common),
                "size_bytes": self.freeze_value(rid, ["graph", "bytes"], model=f"M* ({rid})", engine="ONNX file",
                                                split="—", platform="—", note="ONNX file size, 1 MB = 10^6 bytes"),
                "latency_p50_ms": self.value(f"E5_benchmark/{BENCHMARK_SESSION}/E5_latency_local-pc.json",
                                             ["latency", rid, BENCHMARK_THREADS, "p50_ms"], model=f"M* ({rid})",
                                             engine="ONNX Runtime CPU", split="50 validation images",
                                             platform="local PC, session 2 (descriptive reference, designated after the measurements)",
                                             note="ONNX inference only, batch 1, automatic threads"),
                "coverage": self.value("E5_test_summary.json", pv + [sel, "coverage"], **common),
                "n_accepted": self.value("E5_test_summary.json", pv + [sel, "n_accepted"], **common),
                "n_flagged": self.value("E5_test_summary.json", pv + [sel, "n_flagged"], **common),
                "accuracy_accepted": self.value("E5_test_summary.json", pv + [sel, "accuracy_accepted"], **common),
                "errors_accepted": self.value("E5_test_summary.json", pv + [sel, "errors_accepted"], **common),
            }
        fp32, int8 = out["fp32"]["size_bytes"]["value"], out["int8"]["size_bytes"]["value"]
        out["int8"]["size_reduction"] = {"value": 1 - int8 / fp32, "source": {
            "file": "results/freeze.json", "field": f"1 - {VARIANTS['int8']}.graph.bytes / {VARIANTS['fp32']}.graph.bytes",
            "note": "derived: size reduction = (1 - INT8 / FP32) x 100"}}
        out["tau"] = self.freeze_value("E3-E2-DIR05-s0", ["tau", "tau"], model="M* (E2-DIR05-s0)", engine="PyTorch FP32",
                                       split="validation", platform="—", note="frozen by E3, unchanged for INT8")
        out["tau_target_coverage"] = self.freeze_value("E3-E2-DIR05-s0", ["tau", "target_coverage"],
                                                       model="M* (E2-DIR05-s0)", engine="PyTorch FP32", split="validation",
                                                       platform="—", note="coverage targeted when τ was frozen")
        out["n_clients"] = self.value("phase1_data_summary.json", ["partitions", "DIR05", "k"], model="—", engine="—",
                                      split="train + validation partitions", platform="—", note="simulated clients (E2)")
        out["n_test"] = self.value("E5_test_summary.json", ["per_variant", VARIANTS["int8"], "metrics", "n"], model="—",
                                   engine="—", split="test", platform="—")
        return out

    def latency(self, rid: str) -> dict:
        return self.value(f"E5_benchmark/{BENCHMARK_SESSION}/E5_latency_local-pc.json", ["latency", rid, BENCHMARK_THREADS, "p50_ms"],
                          model=rid, engine="ONNX Runtime CPU", split="50 validation images",
                          platform="local PC, session 2", note="ONNX inference only, batch 1, automatic threads")

    def benchmark_scope(self, rid: str) -> dict:
        """What the official median covers, read from the benchmark file and the frozen benchmark constants."""
        from src.edge import BENCH_N_IMAGES

        rel = f"E5_benchmark/{BENCHMARK_SESSION}/E5_latency_local-pc.json"
        meta = dict(model=rid, engine="ONNX Runtime CPU", split=f"{BENCH_N_IMAGES} validation images",
                    platform="local PC, session 2")
        return {"warmup": self.value(rel, ["latency", rid, BENCHMARK_THREADS, "warmup"], **meta),
                "runs": self.value(rel, ["latency", rid, BENCHMARK_THREADS, "runs"], **meta),
                "threads": self.value(rel, ["latency", rid, BENCHMARK_THREADS, "threads"], **meta),
                "n_images": BENCH_N_IMAGES}

    def attention_facts(self) -> dict:
        """E6 result of M* used by the attention explainer (rollout, deletion test on the test split)."""
        rel = "E6/E6-E2-DIR05-s0/result.json"
        meta = dict(model="M* (E2-DIR05-s0)", engine="PyTorch FP32", split="test (E6 sample)", platform="Colab GPU (T4)")
        return {"h6a_supported": self.value(rel, ["H6a_supported"], **meta,
                                            note=self._json("E6_config.json")["config"]["reading_rules"]["H6a"]),
                "paired_25": self.value(rel, ["deletion", "25", "paired_guided_minus_random"], **meta,
                                        note="drop of the calibrated probability of the predicted class, attention-guided "
                                             "minus random deletion, 25 % of the pixels (E6_config.json: deletion.score)"),
                "n_images": self.value(rel, ["n_images"], **meta)}

    def sources_table(self, overview: dict) -> list[dict]:
        rows = []
        for key in ("int8", "fp32"):
            for name, v in overview[key].items():
                rows.append({"variant": key, "metric": name, "value": v["value"], **v["source"]})
        for name in ("tau", "tau_target_coverage", "n_clients", "n_test"):
            rows.append({"variant": "—", "metric": name, "value": overview[name]["value"], **overview[name]["source"]})
        for name, v in self.attention_facts().items():
            rows.append({"variant": "PyTorch FP32", "metric": f"E6 {name}", "value": v["value"], **v["source"]})
        return rows
