"""Expected results of the manual CR9 check (decision D7-9: validation images only).

    .venv-app\\Scripts\\python.exe scripts/cr9_expected.py [--out runs/app_review/7.2]

Computes, with the application code on this computer, what the interface must show for the examples of the CR9
route (docs/CR9_VERIFICATION.md): class, displayed calibrated confidence, confidence bin, review status for both ONNX
variants, the comparison case, the class predicted by the PyTorch FP32 model that draws the attention map, and the
upload check (an example PNG uploaded as a user file must give the same prediction as the example itself).
Read-only; validation images only; no test image or label is read.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.api import services  # noqa: E402
from app.labels import FULL  # noqa: E402
from app.preprocessing import prepare_bytes  # noqa: E402

ROUTE = [  # (step, position, purpose)
    ("A", 3, "accepted and correct"),
    ("B", 12, "flagged for expert review although the class is correct (99.496 % case)"),
    ("C", 14, "flagged for expert review, misclassified"),
    ("D", 10, "near the threshold"),
    ("E", 15, "INT8 / FP32 disagreement on the class"),
    ("F", 16, "attention map whose PyTorch FP32 class differs from the ONNX INT8 class"),
]
UPLOAD_POSITION = 3


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/app_review/7.2")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    s = services()
    ex = {e["position"]: e for e in s.examples.public()}
    ckpt_ok = {x["name"]: x["status"] for x in s.registry.report()}.get("last.pt") == "ok"
    rows = []
    for step, pos, why in ROUTE:
        e, img = ex[pos], s.examples.array(pos)
        c = s.inference.compare(img)
        r = s.explanation.explain(img) if ckpt_ok else None
        v = lambda k: {"class": c[k]["class_full"], "confidence_display": c[k]["confidence_display"],  # noqa: E731
                       "bin": c[k]["confidence_bin"], "status": "Accepted" if c[k]["accepted"] else "Expert review required"}
        q = c["int8"]["probabilities"]
        top3 = [{"class": FULL[k], "display": c["int8"]["probabilities_display"][k]}
                for k in sorted(range(len(q)), key=lambda k: (-q[k], k))[:3]]
        rows.append({"step": step, "position": pos, "thumbnail": pos + 1, "val_index": e["index"], "reason": e["reason_text"],
                     "reference_label": e["label_full"], "purpose": why, "int8": v("int8"), "fp32": v("fp32"),
                     "case": c["case"], "pytorch_fp32_class": r and r["fp32_class_full"], "top3_int8": top3})
    png = sorted(s.examples.dir.glob(f"{UPLOAD_POSITION:02d}_val*.png"))[0]
    prep = prepare_bytes(png.read_bytes())
    up = s.inference.compare(prep.array)
    ref = s.inference.compare(s.examples.array(UPLOAD_POSITION))
    upload = {"file": str(png), "val_index": ex[UPLOAD_POSITION]["index"],
              "pixels_identical_to_example": bool((prep.array == s.examples.array(UPLOAD_POSITION)).all()),
              "same_int8": up["int8"]["confidence_display"] == ref["int8"]["confidence_display"] and up["int8"]["class_index"] == ref["int8"]["class_index"],
              "same_fp32": up["fp32"]["confidence_display"] == ref["fp32"]["confidence_display"] and up["fp32"]["class_index"] == ref["fp32"]["class_index"],
              "warnings": prep.warnings, "int8": up["int8"]["class_full"] + " " + up["int8"]["confidence_display"]}
    res = {"scope": "validation examples only", "route": rows, "upload_check": upload,
           "tau_display": s.inference.predict(s.examples.array(0), "int8").tau_display}
    (out / "cr9_expected.json").write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    for r in rows:
        print(f"{r['step']} pos {r['position']:>2} (thumb {r['thumbnail']:>2}) #{r['val_index']:<5} {r['reference_label']:<26} "
              f"INT8 {r['int8']['class']:<26} {r['int8']['confidence_display']:>8} {r['int8']['status']:<23} | "
              f"FP32 {r['fp32']['class']:<26} {r['fp32']['confidence_display']:>8} {r['fp32']['status']:<23} | {r['case']} | "
              f"PyTorch {r['pytorch_fp32_class']}")
        print("   top-3 INT8:", ", ".join(f"{t['class']} {t['display']}" for t in r["top3_int8"]))
    print("upload:", json.dumps(upload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
