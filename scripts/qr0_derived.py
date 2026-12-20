"""Derived QR0 indicators from archived outputs only (decision D7-11).

    .venv-app\\Scripts\\python.exe scripts/qr0_derived.py [--out results/QR0/inputs/QR0_E5_decision_stability.json]

Computes the stability of the individual decisions between the two frozen ONNX graphs of M* (E5, Colab CPU): class
changes and review-status changes at the frozen threshold, from the archived E5 test **logits** only.

- No inference, no model is loaded, the test dataset is never opened.
- Only the ``logits`` member of each archived ``logits.npz`` is read; the ``labels`` member is never loaded, so the
  correctness of the changed predictions (e.g. "17 correct -> wrong") is out of scope here.
- Each archive is checked against ``logits_sha256`` of its published manifest (``results/E5_test/<run>/manifest.json``)
  and the temperatures against the frozen register before use.
- The counts are checked against the published E5 summary (accepted images per graph, prediction agreement) and the
  internal identities (transitions add up, net change of accepted images); the script stops without writing otherwise.
- Deterministic: same inputs, same output bytes (UTF-8, LF, no timestamp).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.calibration import accepted, calibrated_confidence  # noqa: E402

FP32, INT8 = "E5-E2-DIR05-s0-fp32", "E5-E2-DIR05-s0-dynamic"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--logits-root", default=REPO / "runs" / "E5_test" / "test", type=Path)
    ap.add_argument("--out", default=REPO / "results" / "QR0" / "inputs" / "QR0_E5_decision_stability.json", type=Path)
    a = ap.parse_args()
    freeze_path = REPO / "results" / "freeze.json"
    fz = {e["run_id"]: e["items"] for e in json.loads(freeze_path.read_text(encoding="utf-8"))}
    tau = fz[f"E3-{fz[INT8]['source_run']}"]["tau"]
    inputs, z, T = [], {}, {}
    for rid, tkey in ((FP32, "T_fp32"), (INT8, "T_int8")):
        man_path = REPO / "results" / "E5_test" / rid / "manifest.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        npz = a.logits_root / rid / "logits.npz"
        got = sha256(npz)
        if got != man["logits_sha256"]:
            raise SystemExit(f"{npz.name} of {rid} differs from its published manifest")
        if man["ident"][tkey] != fz[rid][tkey]:
            raise SystemExit(f"temperature of {rid} differs from the freeze")
        with np.load(npz) as f:
            z[rid] = np.asarray(f["logits"], dtype=np.float32)          # the 'labels' member is not read
        T[rid] = fz[rid][tkey]
        inputs += [{"role": "public_manifest", "run_id": rid, "file": f"results/E5_test/{rid}/manifest.json",
                    "sha256": sha256(man_path)},
                   {"role": "private_logits", "run_id": rid, "file": f"<artefacts>/E5_test/test/{rid}/logits.npz (outside Git)",
                    "sha256": got, "members_read": ["logits"], "checked_against": f"results/E5_test/{rid}/manifest.json :: logits_sha256"}]
    n = len(z[FP32])
    if z[INT8].shape != z[FP32].shape or z[FP32].shape[1] != 9:
        raise SystemExit("unexpected logits shapes")
    p32, p8 = z[FP32].argmax(1), z[INT8].argmax(1)
    a32 = accepted(calibrated_confidence(z[FP32], T[FP32]), tau)
    a8 = accepted(calibrated_confidence(z[INT8], T[INT8]), tau)
    switch = a32 != a8
    out = {
        "run_id": "QR0-derived-E5-decision-stability",
        "generator": "scripts/qr0_derived.py",
        "inputs": inputs + [{"role": "freeze", "file": "results/freeze.json", "sha256": sha256(freeze_path)}],
        "scope": "E5 test split, archived ONNX logits of M* FP32 and INT8 dynamic (Colab CPU, batch 1); "
                 "no inference, no image, no label read",
        "rule": {"tau": tau["tau"], "threshold_bin": tau["threshold_bin"], "bins": tau["bins"], "rule": tau["rule"],
                 "T_fp32": T[FP32], "T_int8": T[INT8], "source": "results/freeze.json (E3 tau; E5 temperatures)"},
        "n": int(n),
        "class_changes": {"value": int((p32 != p8).sum()), "formula": "sum(argmax(z_fp32) != argmax(z_int8))", "unit": "images"},
        "class_agreement": {"value": float((p32 == p8).mean()), "formula": "mean(argmax(z_fp32) == argmax(z_int8))"},
        "status_changes": {"value": int(switch.sum()), "formula": "sum(accepted_fp32 != accepted_int8), accepted = "
                           "floor(softmax(z/T).max * bins) >= threshold_bin", "unit": "images"},
        "accepted_to_flagged": {"value": int((a32 & ~a8).sum()), "formula": "sum(accepted_fp32 and not accepted_int8)", "unit": "images"},
        "flagged_to_accepted": {"value": int((~a32 & a8).sum()), "formula": "sum(not accepted_fp32 and accepted_int8)", "unit": "images"},
        "status_changes_with_class_change": {"value": int((switch & (p32 != p8)).sum()), "unit": "images"},
        "n_accepted": {"fp32": int(a32.sum()), "int8": int(a8.sum())},
        "not_computed": {"correctness_of_changed_predictions": "needs the test labels, which this script does not read; "
                         "documented in docs/PROJECT_STATUS.md (E5_TEST verification)"},
    }
    summ = json.loads((REPO / "results" / "E5_test_summary.json").read_text(encoding="utf-8"))
    agreement = summ["paired"][INT8]["paired"]["agreement"]["point"]
    errors = []
    if out["n_accepted"]["fp32"] != summ["per_variant"][FP32]["selective_T_fp32"]["n_accepted"]:
        errors.append("accepted FP32 images differ from E5_test_summary.json")
    if out["n_accepted"]["int8"] != summ["per_variant"][INT8]["selective_T_int8"]["n_accepted"]:
        errors.append("accepted INT8 images differ from E5_test_summary.json")
    if abs(out["class_agreement"]["value"] - agreement) > 1e-12:
        errors.append("prediction agreement differs from E5_test_summary.json")
    if out["accepted_to_flagged"]["value"] + out["flagged_to_accepted"]["value"] != out["status_changes"]["value"]:
        errors.append("status transitions do not add up")
    if out["n_accepted"]["int8"] - out["n_accepted"]["fp32"] != out["flagged_to_accepted"]["value"] - out["accepted_to_flagged"]["value"]:
        errors.append("net change of accepted images is inconsistent")
    if errors:
        raise SystemExit("; ".join(errors))
    out["inputs"].append({"role": "e5_summary", "file": "results/E5_test_summary.json", "sha256": sha256(REPO / "results" / "E5_test_summary.json"),
                          "fields": ["per_variant.*.selective_T_*.n_accepted", "paired.E5-E2-DIR05-s0-dynamic.paired.agreement.point"]})
    out["net_change_accepted"] = {"value": out["n_accepted"]["int8"] - out["n_accepted"]["fp32"],
                                  "formula": "n_accepted_int8 - n_accepted_fp32 = flagged_to_accepted - accepted_to_flagged", "unit": "images"}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_bytes((json.dumps(out, indent=1, sort_keys=False) + "\n").encode("utf-8"))
    print(json.dumps({k: out[k] for k in ("n", "class_changes", "status_changes", "accepted_to_flagged", "flagged_to_accepted",
                                          "status_changes_with_class_change", "n_accepted")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
