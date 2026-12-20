"""Minimal public extract of the verified run summaries consumed by QR0 (decisions D7-10 and D7-11).

    .venv-app\\Scripts\\python.exe scripts/qr0_extract_histories.py [--histories runs/histories/E1E2]
                                                                    [--out results/QR0/inputs]

Private input: the run summaries verified by scripts/verify_histories.py (outside Git) and their MANIFEST.json.
Public outputs (UTF-8, LF):

- ``QR0_communication_inputs.json``: for the 7 runs whose communication volume enters QR0 (E2-IID s0-s2, E2-DIR05
  s0-s2, M_FL-AT), only identifiers, the scientific configuration, the partition hash, the number of rounds, the size of
  one model transfer and the per-round communication counters. No path, no environment field, no training history.
- ``QR0_histories_provenance.json``: separate manifest linking the extract to the private originals (SHA-256 of the
  original files, of the verified copies and the verification status). It contains no path.

Read-only on the private files; deterministic (no timestamp). The table generator never reads the private files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RUNS = ["E2-IID-s0", "E2-IID-s1", "E2-IID-s2", "E2-DIR05-s0", "E2-DIR05-s1", "E2-DIR05-s2", "E4-FLAT-DIR05-s0"]
KEEP = ("run_id", "status", "config", "partition_sha256", "n_train_per_client", "rounds_completed",
        "parameters", "model_transfer_bytes", "communication_bytes_total")
CONFIG_FORBIDDEN = ("/", "\\", "@")          # a configuration value with a path or an address is refused


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def dump(obj) -> bytes:
    return (json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--histories", default=REPO / "runs" / "histories" / "E1E2", type=Path)
    ap.add_argument("--out", default=REPO / "results" / "QR0" / "inputs", type=Path)
    a = ap.parse_args()
    man = json.loads((a.histories / "MANIFEST.json").read_text(encoding="utf-8"))
    if man.get("all_verified") is not True:
        raise SystemExit("the history manifest is not fully verified (run scripts/verify_histories.py)")
    rows = {r["name"]: r for r in man["files"]}
    fz = {e["run_id"]: e["items"] for e in json.loads((REPO / "results" / "freeze.json").read_text(encoding="utf-8"))}
    runs, prov = {}, []
    for rid in RUNS:
        row = rows[f"{rid}.json"]
        raw = (a.histories / f"{rid}.json").read_bytes()
        if sha(raw) != row["sha256"] or not row["status"].startswith("verified"):
            raise SystemExit(f"{rid}: verified copy differs from the manifest or is not verified")
        s = json.loads(raw)
        cfg = s["config"]
        for k, v in cfg.items():
            if isinstance(v, str) and any(c in v for c in CONFIG_FORBIDDEN):
                raise SystemExit(f"{rid}: configuration field {k} looks like a path or an address")
        per_round = [h["communication_bytes"] for h in s["history"]]
        if sum(per_round) != s["communication_bytes_total"] or len(per_round) != s["rounds_completed"]:
            raise SystemExit(f"{rid}: communication counters are inconsistent")
        e = {k: s[k] for k in KEEP if k in s}
        # Effective experiment: meta.experiment, confirmed by the frozen register. The top-level 'experiment' field is
        # copied as recorded; for E4-FLAT-DIR05-s0 it reads "E2" (documented provenance incident: the Colab session
        # had imported src.federated from 73b7033 before the fix of 109ff34; docs/PROJECT_STATUS.md, E4 section).
        effective = s["meta"]["experiment"]
        if fz[rid]["experiment"] != effective:
            raise SystemExit(f"{rid}: meta.experiment differs from the frozen register")
        e["experiment"] = effective
        e["experiment_established_by"] = "meta.experiment and results/freeze.json items.experiment"
        if "experiment" in s:
            e["experiment_field_as_recorded"] = s["experiment"]
            if s["experiment"] != effective:
                e["experiment_field_note"] = ("historical value of the top-level 'experiment' field, kept as recorded; the "
                                              "effective experiment is given by meta.experiment and the frozen register "
                                              "(provenance incident documented in docs/PROJECT_STATUS.md)")
        e["producer_commit"] = s["meta"]["commit"]
        e["dataset_md5"] = s["meta"]["dataset_md5"]
        e["communication_bytes_per_round"] = per_round
        e["clients_per_round"] = [len(h["clients"]) for h in s["history"]]
        e["frozen_checkpoint_sha256"] = fz[rid]["checkpoint_sha256"]
        runs[rid] = e
        prov.append({"run_id": rid, "original_file": f"{rid}.json", "original_sha256": row["sha256"],
                     "original_bytes": row["bytes"], "verification_status": row["status"],
                     "verification_checks": sorted(k for k, v in row["checks"].items() if v is True),
                     "fields_extracted": sorted(set(e) - {"producer_commit", "dataset_md5", "communication_bytes_per_round",
                                                          "clients_per_round", "frozen_checkpoint_sha256", "experiment",
                                                          "experiment_established_by", "experiment_field_as_recorded",
                                                          "experiment_field_note"})
                     + ["meta.commit -> producer_commit", "meta.dataset_md5 -> dataset_md5",
                        "history[*].communication_bytes -> communication_bytes_per_round",
                        "len(history[*].clients) -> clients_per_round", "meta.experiment -> experiment",
                        "experiment -> experiment_field_as_recorded"],
                     "fields_not_extracted": sorted(set(s) - set(KEEP) - {"meta", "experiment"}),
                     "experiment": e["experiment"]})
    extract = {"run_id": "QR0-communication-inputs", "generator": "scripts/qr0_extract_histories.py",
               "purpose": "communication volume of the simulated FedAvg runs (QR0, decentralisation)",
               "source": "run summaries written by src/federated.py (verified, kept outside Git; see QR0_histories_provenance.json)",
               "unit": "bytes", "runs": runs}
    out_bytes = dump(extract)
    provenance = {"run_id": "QR0-histories-provenance", "generator": "scripts/qr0_extract_histories.py",
                  "extract_file": "results/QR0/inputs/QR0_communication_inputs.json", "extract_sha256": sha(out_bytes),
                  "verifier": "scripts/verify_histories.py", "history_manifest_sha256": sha((a.histories / "MANIFEST.json").read_bytes()),
                  "freeze_sha256": sha((REPO / "results" / "freeze.json").read_bytes()),
                  "note": "original files are private (Colab outputs, outside Git); only their SHA-256 is listed here",
                  "runs": prov}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "QR0_communication_inputs.json").write_bytes(out_bytes)
    (a.out / "QR0_histories_provenance.json").write_bytes(dump(provenance))
    print("extract:", sha(out_bytes), "| runs:", len(runs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
