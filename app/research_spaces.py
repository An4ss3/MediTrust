"""Data of the Trust & robustness (7.5) and Federated learning (7.6) spaces.

All values are read from the public JSON files of results/ (E2, E3, E4, E6 summaries, phase 1 data summary, freeze,
QR0 table and its public inputs), each with its file and field. The only optional input is the set of verified run
summaries kept outside Git (runs/histories/E1E2, decision D7-10): when present locally, the learning curves are shown;
otherwise the interface says that they are not part of the public repository. Nothing is computed from test data.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.labels import SHORT
from app.qr0 import QR0Store
from app.results_store import ResultsStore

E6_RUNS = {"E6-E1-R18-s0": "ResNet-18 · Grad-CAM", "E6-E1-DEIT-s0": "DeiT centralised · rollout",
           "E6-E2-DIR05-s0": "M* (FedAvg) · rollout", "E6-E4-FLAT-DIR05-s0": "M_FL-AT · rollout"}


def _s(file, field, **kw):
    return {"file": f"results/{file}", "field": field, **kw}


def trust_payload(q: QR0Store, r: ResultsStore) -> dict:
    e3 = r._json("E3_test_summary.json")["per_variant"]["E3-E2-DIR05-s0"]
    T, T1, sel = e3["T"], e3["T=1"], e3["T"]["selective"]
    fz3 = r.freeze_value("E3-E2-DIR05-s0", [])["value"]
    tau = fz3["tau"]
    n = T["n"]
    err_acc = round(sel["n_accepted"] * sel["error_accepted"])
    err_flag = round(sel["n_flagged"] * sel["error_flagged"])
    err_all = round(n * (1 - T["accuracy"]))
    if err_acc + err_flag != err_all or sel["n_accepted"] + sel["n_flagged"] != n:
        raise ValueError("E3 selective counts are inconsistent")
    base = "per_variant.E3-E2-DIR05-s0.T"
    rel = T["reliability"]
    three = [{"label": label, "n_accepted": q.cell(f"reliability.n_accepted_at_tau.{v}.seed_0")["value"],
              "errors_accepted": q.cell(f"reliability.errors_accepted_at_tau.{v}.seed_0")["value"], "qr0": v}
             for label, v in (("E3 · archived PyTorch logits", "DIR05"), ("E5 · ONNX FP32", "FP32ONNX"), ("E5 · ONNX INT8 dynamic", "INT8"))]
    calibration = {
        "n": n, "tau": tau, "T": fz3["T"], "ece_T": T["ece"], "ece_T1": T1["ece"], "nll_T": T["nll"], "nll_T1": T1["nll"],
        "aurc": T["risk_coverage"]["aurc"], "risk_coverage": T["risk_coverage"],
        "reliability": [{"conf": rel["conf_sum"][k] / rel["count"][k], "acc": rel["correct_sum"][k] / rel["count"][k], "count": rel["count"][k]}
                        for k in range(len(rel["count"])) if rel["count"][k] > 0],
        "selective": {**sel, "errors_accepted": err_acc, "errors_flagged": err_flag, "errors_all": err_all},
        "coverage_gap_to_target": tau["target_coverage"] - sel["coverage"],
        "coverage_gap_to_validation": tau["coverage_obtained"] - sel["coverage"],
        "three_rows": three,
        "sources": {"three_rows": "results/QR0/QR0_table.json · reliability.n_accepted_at_tau / errors_accepted_at_tau . DIR05, FP32ONNX, INT8 . seed_0", "curve": _s("E3_test_summary.json", base + ".risk_coverage"), "reliability": _s("E3_test_summary.json", base + ".reliability"),
                    "selective": _s("E3_test_summary.json", base + ".selective", note="errors = round(n x error rate), integrality checked"),
                    "ece": _s("E3_test_summary.json", base + ".ece / T=1.ece"), "tau": _s("freeze.json", "E3-E2-DIR05-s0.tau"),
                    "temperature": _s("freeze.json", "E3-E2-DIR05-s0.T")},
    }
    e4 = r._json("E4_test_summary.json")
    A = e4["attacks"]
    eps = [1, 2, 4, 8, 16]
    curves = {}
    for key, rid, clean in (("m_fl", "E4-ATK-E2-DIR05-s0", e4["clean_reference"]["E2-DIR05-s0"]), ("m_fl_at", "E4-ATK-E4-FLAT-DIR05-s0", e4["m_fl_at_clean"])):
        curves[key] = {m: [[0, clean["accuracy"]]] + [[e, A[rid][f"{m}_eps{e}"]["accuracy"]] for e in eps] for m in ("pgd10x1", "fgsm")}
        curves[key]["clean"] = {k: clean[k] for k in ("accuracy", "macro_f1")}
        curves[key]["n"] = A[rid]["pgd10x1_eps4"]["n"]
        curves[key]["source"] = _s("E4_test_summary.json", f"attacks.{rid}")
    robustness = {"curves": curves, "m_star": e4["m_star"], "checks": e4["checks"],
                  "clean_source_m_fl_at": e4["m_fl_at_clean"].get("source"), "fgsm_only": ["E4-ATK-E1-R18-s0", "E4-ATK-E1-DEIT-s0"]}
    rows = []
    for rid, label in E6_RUNS.items():
        d = r._json(f"E6/{rid}/result.json")
        s = d["sanity"]
        rows.append({"run_id": rid, "label": label, "method": d["method"], "n_images": d["n_images"],
                     "deletion": {f: d["deletion"][f] for f in ("10", "25", "50")}, "H6a": d["H6a_supported"],
                     "sanity": {"n": s["n"], "n_used": s["n_used"], "signed": s["spearman_native"], "abs": s["abs_spearman_native"],
                                "status": s["H6b_status"]}, "H6c": d.get("H6c_supported"), "source": _s(f"E6/{rid}/result.json", "deletion, sanity")})
    rules = r._json("E6_config.json")["config"]["reading_rules"]
    return {"calibration": calibration, "robustness": robustness,
            "explanations": {"rows": rows, "rules": {k: rules[k] for k in ("H6a", "H6b") if k in rules}}}


def _histories(root: Path) -> dict | None:
    man = root / "MANIFEST.json"
    if not man.exists() or json.loads(man.read_text(encoding="utf-8")).get("all_verified") is not True:
        return None
    out = {}
    for rid in ("E2-DIR05-s0", "E2-DIR05-s1", "E2-DIR05-s2", "E2-IID-s0", "E2-IID-s1", "E2-IID-s2", "E1-DEIT-s0", "E1-DEIT-s1", "E1-DEIT-s2"):
        p = root / f"{rid}.json"
        if not p.exists():
            return None
        h = json.loads(p.read_text(encoding="utf-8"))["history"]
        out[rid] = [{"step": x.get("round", x.get("epoch")), "macro_f1": x["val"]["macro_f1"], "accuracy": x["val"]["accuracy"]} for x in h]
    return out


def federated_payload(q: QR0Store, r: ResultsStore, histories_dir: Path) -> dict:
    parts = r._json("phase1_data_summary.json")["partitions"]
    comm = r._json("QR0/inputs/QR0_communication_inputs.json")["runs"]
    e2 = r._json("E2_test_summary.json")
    agg = e2["aggregates"]
    m = comm["E2-DIR05-s0"]
    classes = list(SHORT)
    regimes = [{"key": k, "label": lbl, "macro_f1": agg[k]["macro_f1"], "accuracy": agg[k]["accuracy"],
                "source": _s("E2_test_summary.json", f"aggregates.{k}")}
               for k, lbl in (("DIR05", "FedAvg · non-IID"), ("IID", "FedAvg · IID"), ("CENT", "Centralised"), ("LOCAL", "Local only"))]
    clients = [{"client": k + 1, "run_id": f"E2-LOCAL-DIR05-c{k}", "n_train": parts["DIR05"]["train_sizes"][k],
                "n_val": parts["DIR05"]["val_sizes"][k], "class_counts": parts["DIR05"]["train_class_counts"][k],
                "local_test": {x: e2["per_run"][f"E2-LOCAL-DIR05-c{k}"][x] for x in ("accuracy", "macro_f1", "recall_per_class")}}
               for k in range(parts["DIR05"]["k"])]
    hist = _histories(histories_dir)
    return {
        "setup": {"k": parts["DIR05"]["k"], "alpha": parts["DIR05"]["alpha"], "rounds": m["rounds_completed"],
                  "local_epochs": m["config"]["local_epochs"], "clients_per_round": m["clients_per_round"],
                  "model_transfer_bytes": m["model_transfer_bytes"], "communication_bytes_total": m["communication_bytes_total"],
                  "communication_per_round": m["communication_bytes_per_round"], "images_transferred": 0,
                  "source": {"partitions": "results/phase1_data_summary.json · partitions", "communication": "results/QR0/inputs/QR0_communication_inputs.json · runs.E2-DIR05-s0"}},
        "regimes": regimes, "n_test": e2["per_run"]["E2-DIR05-s0"]["n"],
        "seeds": {k: agg[k]["macro_f1"]["values"] for k in ("DIR05", "IID", "CENT")}, "local_values": agg["LOCAL"]["macro_f1"]["values"],
        "ablation": {"macro_f1": e2["per_run"]["E2-ABL-DIR05-e2r5"]["macro_f1"], "label": "5 rounds × 2 local epochs (1 seed, descriptive)"},
        "bootstrap": e2["bootstrap"], "bootstrap_level": e2["bootstrap_level"], "m_fl": e2["reference_M_FL"],
        "partitions": {s: {"train_sizes": parts[s]["train_sizes"], "class_counts": parts[s]["train_class_counts"]} for s in ("IID", "DIR05")},
        "clients": clients, "classes": classes,
        "curves": hist, "curves_note": None if hist else "Learning curves need the verified run summaries, which are kept outside the public repository (D7-10).",
        "sources": {"test": "results/E2_test_summary.json · aggregates, per_run, bootstrap", "partitions": "results/phase1_data_summary.json · partitions",
                    "curves": "runs/histories/E1E2 (verified copies, outside Git) · history[*].val" if hist else None},
    }
