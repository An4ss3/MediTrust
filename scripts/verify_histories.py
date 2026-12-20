"""Verify the E1/E2 training histories (decision D7-10) and copy the verified files to a local folder.

    .venv-app\\Scripts\\python.exe scripts/verify_histories.py --source <folder> [--dest runs/histories/E1E2]

Read-only on the source files (they are copied, never modified or moved). For each of the 17 run summaries written
by src/train.py and src/federated.py, and for E1/E2_validation_summary.json, it checks:

- file name = run_id, status "complete", number of epochs or rounds;
- configuration (model, seed, lr, epochs/rounds) and dataset MD5 against results/freeze.json, and the partition
  SHA-256 for E2;
- checkpoint SHA-256: the value recorded by the validation summary equals the frozen one (and, when the checkpoint
  is available locally, the file hash as well);
- internal coherence: last history entry = val_final;
- val_final = per-seed values of the validation summary, and the summary aggregates = the frozen D3 / M_FL values;
- fields that must not be published (absolute paths, machine details) are listed, not copied into the manifest.

No training, no inference, no access to the test split. Nothing is written in results/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
E1 = [f"E1-{m}-s{s}" for m in ("R18", "DEIT") for s in range(3)]
E2_FL = [f"E2-{p}-s{s}" for p in ("DIR05", "IID") for s in range(3)] + ["E2-ABL-DIR05-e2r5"]
E2_LOCAL = [f"E2-LOCAL-DIR05-c{k}" for k in range(4)]
RUNS = E1 + E2_FL + E2_LOCAL
SUMMARIES = ["E1_validation_summary", "E2_validation_summary"]
EXTRA = ["E4-FLAT-DIR05-s0"]          # M_FL-AT run summary: supplementary (communication volume of QR0)
METRICS = ("accuracy", "macro_f1", "nll", "ece")
PRIVATE_PATTERNS = [(re.compile(r"[A-Za-z]:\\\\Users\\\\[^\\\\\"]+"), "Windows user path"),
                    (re.compile(r"/home/[^/\"]+"), "home path"), (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "e-mail address"),
                    (re.compile(r"(?i)(token|secret|password|api[_-]?key)\"?\s*[:=]"), "credential-like key")]
PRIVATE_FIELDS = ("checkpoint", "env")       # absolute Drive path; Python/GPU details of the Colab VM


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a, b, tol=1e-12):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tol


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--dest", default=REPO / "runs" / "histories" / "E1E2", type=Path)
    a = ap.parse_args()
    freeze = {e["run_id"]: e["items"] for e in json.loads((REPO / "results" / "freeze.json").read_text(encoding="utf-8"))}
    found = {n: a.source / f"{n}.json" for n in RUNS + SUMMARIES + EXTRA if (a.source / f"{n}.json").exists()}
    data = {n: json.loads(p.read_text(encoding="utf-8")) for n, p in found.items()}
    s1, s2 = data.get("E1_validation_summary"), data.get("E2_validation_summary")
    rows, ok_all = [], True

    for rid in RUNS:
        checks, issues = {}, []
        if rid not in data:
            rows.append({"name": f"{rid}.json", "status": "missing"}); ok_all = False
            continue
        s, fz = data[rid], freeze[rid]
        cfg = s["config"]
        checks["run_id"] = s.get("run_id") == rid
        checks["status_complete"] = s.get("status") == "complete"
        n_steps = s.get("rounds_completed", s.get("epochs_completed"))
        planned = cfg.get("rounds", cfg.get("epochs"))
        checks["steps_completed"] = n_steps == planned == len(s["history"])
        checks["model"] = cfg["model"] == fz["model"]
        checks["seed"] = cfg["seed"] == fz["seed"]
        checks["lr"] = cfg["lr"] == fz["lr"]
        if "epochs" in fz:
            checks["epochs"] = cfg.get("epochs") == fz["epochs"]
        checks["dataset_md5"] = s["meta"]["dataset_md5"] == fz["dataset_md5"]
        if "partition_sha256" in fz and rid in E2_FL:
            checks["partition_sha256"] = s.get("partition_sha256") == fz["partition_sha256"]
        last = s["history"][-1]["val"]
        checks["last_history_equals_val_final"] = all(close(last[k], s["val_final"][k]) for k in METRICS)
        summ = s1 if rid in E1 else s2
        if summ is not None:
            checks["checkpoint_sha256_in_summary_equals_freeze"] = summ["checkpoint_sha256"].get(rid) == fz["checkpoint_sha256"]
            if rid in E1 or rid.startswith(("E2-DIR05", "E2-IID")):
                group = rid.split("-")[1]
                seed = int(rid[-1])
                vals = summ["aggregates"][group]
                checks["val_final_equals_validation_summary"] = all(close(vals[k]["values"][seed], s["val_final"][k]) for k in METRICS)
            elif rid in E2_LOCAL:
                loc = summ.get("local", {}).get(rid)
                if isinstance(loc, dict):
                    checks["val_final_equals_validation_summary"] = (
                        close(loc["accuracy"], s["val_final"]["accuracy"])
                        and close(loc["macro_f1_9_classes"], s["val_final"]["macro_f1"])
                        and loc["n_val"] == s["val_final"]["n"])
            elif rid == "E2-ABL-DIR05-e2r5":
                checks["val_final_equals_validation_summary"] = close(summ["abl_macro_f1"], s["val_final"]["macro_f1"])
        ck = REPO / "runs" / "checkpoints" / rid / "last.pt"
        if ck.exists():
            checks["local_checkpoint_sha256_equals_freeze"] = sha256(ck) == fz["checkpoint_sha256"]
        raw = found[rid].read_text(encoding="utf-8")
        private = sorted({label for pat, label in PRIVATE_PATTERNS if pat.search(raw)})
        if "/content/drive/" in raw:
            private.append("Colab/Drive absolute path (field 'checkpoint')")
        for k, v in checks.items():
            if v is False:
                issues.append(k)
        ok = not issues
        ok_all &= ok
        rows.append({"name": f"{rid}.json", "status": "verified" if ok else "inconsistent", "sha256": sha256(found[rid]),
                     "bytes": found[rid].stat().st_size, "run_id": s.get("run_id"), "model": cfg["model"],
                     "seed": cfg["seed"], "lr": cfg["lr"], "steps": n_steps, "producer_commit": s["meta"].get("commit"),
                     "date": s.get("date"), "frozen_checkpoint_sha256": fz["checkpoint_sha256"], "checks": checks,
                     "issues": issues, "fields_not_to_publish": [f for f in PRIVATE_FIELDS if f in s], "private_markers": private})

    for n, summ in (("E1_validation_summary", s1), ("E2_validation_summary", s2)):
        if summ is None:
            rows.append({"name": f"{n}.json", "status": "missing"}); ok_all = False
            continue
        checks = {"test_not_evaluated": summ.get("test_evaluated") is False,
                  "checkpoint_sha256_all_equal_freeze": all(freeze[r]["checkpoint_sha256"] == h for r, h in summ["checkpoint_sha256"].items() if r in freeze)}
        if n == "E1_validation_summary":
            d3 = freeze["E1-R18-s0"]["d3"]["mean_val_macro_f1"]
            checks["aggregates_equal_frozen_d3"] = all(close(summ["aggregates"][m]["macro_f1"]["mean"], d3[m]) for m in d3)
        raw = found[n].read_text(encoding="utf-8")
        private = sorted({label for pat, label in PRIVATE_PATTERNS if pat.search(raw)})
        issues = [k for k, v in checks.items() if v is False]
        ok_all &= not issues
        rows.append({"name": f"{n}.json", "status": "verified" if not issues else "inconsistent", "sha256": sha256(found[n]),
                     "bytes": found[n].stat().st_size, "producer_commit": summ.get("commit"), "date": summ.get("date"),
                     "checks": checks, "issues": issues, "private_markers": private})

    for rid in EXTRA:
        if rid not in data:
            rows.append({"name": f"{rid}.json", "status": "missing (supplementary)"})
            continue
        s, fz = data[rid], freeze[rid]
        e4v = json.loads((REPO / "results" / "E4_validation_summary.json").read_text(encoding="utf-8"))
        cfg = s["config"]
        checks = {"run_id": s.get("run_id") == rid, "status_complete": s.get("status") == "complete",
                  "steps_completed": s["rounds_completed"] == cfg["rounds"] == len(s["history"]),
                  "model": cfg["model"] == fz["model"], "seed": cfg["seed"] == fz["seed"], "lr": cfg["lr"] == fz["lr"],
                  "adversarial_config": cfg["adv"] == fz["adv"], "dataset_md5": s["meta"]["dataset_md5"] == fz["dataset_md5"],
                  "partition_sha256": s["partition_sha256"] == fz["partition_sha256"],
                  "last_history_equals_val_final": all(close(s["history"][-1]["val"][k], s["val_final"][k]) for k in METRICS),
                  "val_macro_f1_equals_E4_validation_summary": close(e4v["clean_val_macro_f1"]["M_FL_AT"], s["val_final"]["macro_f1"]),
                  "checkpoint_rule_last": e4v["at_checkpoint"] == "last"}
        ck = REPO / "runs" / "checkpoints" / rid / "last.pt"
        if ck.exists():
            checks["local_checkpoint_sha256_equals_freeze"] = sha256(ck) == fz["checkpoint_sha256"]
        raw = found[rid].read_text(encoding="utf-8")
        private = sorted({label for pat, label in PRIVATE_PATTERNS if pat.search(raw)}) + (["Colab/Drive absolute path (fields 'checkpoint', 'best_pgd_checkpoint')"] if "/content/drive/" in raw else [])
        issues = [k for k, v in checks.items() if v is False]
        rows.append({"name": f"{rid}.json", "status": ("verified" if not issues else "inconsistent") + " (supplementary)",
                     "sha256": sha256(found[rid]), "bytes": found[rid].stat().st_size, "run_id": s.get("run_id"),
                     "model": cfg["model"], "seed": cfg["seed"], "lr": cfg["lr"], "steps": s["rounds_completed"],
                     "producer_commit": s["meta"].get("commit"), "date": s.get("date"),
                     "frozen_checkpoint_sha256": fz["checkpoint_sha256"], "checks": checks, "issues": issues,
                     "fields_not_to_publish": [f for f in ("checkpoint", "best_pgd_checkpoint", "env") if f in s],
                     "private_markers": private})

    a.dest.mkdir(parents=True, exist_ok=True)
    for r in rows:
        if r["status"].startswith("verified"):
            src = a.source / r["name"]
            dst = a.dest / r["name"]
            shutil.copy2(src, dst)
            assert sha256(dst) == r["sha256"]
    manifest = {"purpose": "E1/E2 training histories, verified for phase 7 (decision D7-10); kept outside Git until approval",
                "source_folder": "user Downloads folder (copied, originals unchanged)", "files": rows,
                "all_verified": ok_all, "test_read": False, "freeze_sha256": sha256(REPO / "results" / "freeze.json")}
    (a.dest / "MANIFEST.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    for r in rows:
        print(f"[{r['status']:>12}] {r['name']:<28} {r.get('sha256', '')[:12]}  {', '.join(r.get('issues', [])) or ''}"
              f"  private: {', '.join(r.get('private_markers', [])) or 'none'}")
    print("all verified:", ok_all)
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
