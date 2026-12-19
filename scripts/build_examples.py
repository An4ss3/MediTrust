"""Build the 18 validation examples of the application (decision D7-8). Reads the VALIDATION split only.

Deterministic rule, applied to the archived E5_REPORT validation logits of M* (ONNX, batch 1, Colab CPU; no new
inference), with the frozen temperatures and threshold:

1. Typical (9): for each class, in the official order, one image whose label is that class and which M* INT8
   dynamic predicts correctly and accepts; drawn with numpy default_rng([7, class]) among the eligible images.
2. Near threshold (3): images whose INT8 confidence bin is within 5 bins (5e-4) of the threshold bin, alternating
   below / above / below; drawn with default_rng([7, 100]).
3. Expert review (3): images flagged by M* INT8 (below the threshold), at least one misclassified if available;
   drawn with default_rng([7, 101]).
4. FP32 / INT8 disagreement (3): images on which the two ONNX variants of M* disagree on the class or on the review
   status; drawn with default_rng([7, 102]), class disagreements first.

An image is used once. Output (outside Git): ``<artifacts>/app_cache/examples/`` with one PNG per example and
``manifest.json`` (validation index, label, reason, archived predictions, SHA-256 of the PNG and of the uint8 array,
dataset MD5, logits SHA-256). The application refuses an example whose hash differs from the manifest.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from app.artifacts import ArtifactRegistry, sha256_file          # noqa: E402
from app.config import AppConfig, VARIANTS                      # noqa: E402
from app.labels import FULL, SHORT                              # noqa: E402
from src import data as D                                       # noqa: E402
from src.calibration import accepted, calibrated_confidence, conf_bin   # noqa: E402
from src.edge import read_npz_member                            # noqa: E402

SEED = 7
NEAR_BINS = 5


def select(y: np.ndarray, z_int8: np.ndarray, z_fp32: np.ndarray, T_int8: float, T_fp32: float, tau: dict) -> list[dict]:
    c8, c32 = calibrated_confidence(z_int8, T_int8), calibrated_confidence(z_fp32, T_fp32)
    a8, a32 = accepted(c8, tau), accepted(c32, tau)
    p8, p32 = z_int8.argmax(1), z_fp32.argmax(1)
    b8 = conf_bin(c8, tau["bins"])
    used, out = set(), []

    def take(pool, rng, n, reason):
        pool = [int(i) for i in pool if int(i) not in used]
        picks = list(rng.choice(pool, size=min(n, len(pool)), replace=False)) if pool else []
        for i in sorted(int(p) for p in picks):
            used.add(i)
            out.append({"index": i, "reason": reason})
        return len(picks)

    for c in range(len(SHORT)):
        take(np.flatnonzero((y == c) & (p8 == c) & a8), np.random.default_rng([SEED, c]), 1, "typical")
    near = np.abs(b8 - tau["threshold_bin"]) <= NEAR_BINS
    below, above = np.flatnonzero(near & ~a8), np.flatnonzero(near & a8)
    rng = np.random.default_rng([SEED, 100])
    for pool in (below, above, below):
        take(pool, rng, 1, "near_threshold")
    rng = np.random.default_rng([SEED, 101])
    take(np.flatnonzero(~a8 & (p8 != y)), rng, 1, "expert_review")
    take(np.flatnonzero(~a8), rng, 3 - sum(o["reason"] == "expert_review" for o in out), "expert_review")
    rng = np.random.default_rng([SEED, 102])
    n = take(np.flatnonzero(p8 != p32), rng, 3, "disagreement")
    take(np.flatnonzero(a8 != a32), rng, 3 - n, "disagreement")
    for o in out:
        i = o["index"]
        o.update({"label": int(y[i]), "label_short": SHORT[int(y[i])], "label_full": FULL[int(y[i])],
                  "archived": {"int8": {"class": int(p8[i]), "confidence": float(c8[i]), "bin": int(b8[i]), "accepted": bool(a8[i])},
                               "fp32": {"class": int(p32[i]), "confidence": float(c32[i]),
                                        "bin": int(conf_bin(c32[i:i + 1], tau["bins"])[0]), "accepted": bool(a32[i])}}})
    return out


def main() -> None:
    cfg = AppConfig()
    reg = ArtifactRegistry(cfg)
    reg.verify_named("E5_val_logits.npz")
    if D.md5sum(cfg.dataset) != D.MD5:
        raise SystemExit("dataset MD5 differs from the frozen value")
    with np.load(cfg.val_logits) as f:
        y = f["labels"].astype(np.int64)
        z8, z32 = f[VARIANTS["int8"]], f[VARIANTS["fp32"]]
    y_ds = read_npz_member(cfg.dataset, "val_labels").reshape(-1).astype(np.int64)
    if not np.array_equal(y, y_ds):
        raise SystemExit("archived validation labels differ from the dataset")
    s8, s32 = reg.variant("int8"), reg.variant("fp32")
    ex = select(y, z8, z32, s8.temperature, s32.temperature, s8.tau)
    order = {"typical": 0, "near_threshold": 1, "expert_review": 2, "disagreement": 3}
    ex.sort(key=lambda o: (order[o["reason"]], o["label"] if o["reason"] == "typical" else 0, o["index"]))
    rows = np.array(sorted(o["index"] for o in ex), dtype=np.int64)
    imgs = read_npz_member(cfg.dataset, "val_images", rows)              # validation rows only
    by_index = {int(r): imgs[k] for k, r in enumerate(rows)}
    out = cfg.cache_dir / "examples"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.png"):
        f.unlink()
    for n, o in enumerate(ex):
        a = by_index[o["index"]]
        buf = io.BytesIO()
        Image.fromarray(a).save(buf, format="PNG")
        name = f"{n:02d}_val{o['index']:05d}.png"
        (out / name).write_bytes(buf.getvalue())
        o.update({"position": n, "file": name, "png_sha256": hashlib.sha256(buf.getvalue()).hexdigest(),
                  "array_sha256": hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()})
    manifest = {"rule": __doc__.split("Output")[0].strip(), "seed": SEED, "near_bins": NEAR_BINS, "split": "validation",
                "dataset_md5": D.MD5, "val_logits_sha256": sha256_file(cfg.val_logits), "variants": VARIANTS,
                "temperatures": {"int8": s8.temperature, "fp32": s32.temperature}, "tau": s8.tau, "examples": ex,
                "test_read": False}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    counts = {k: sum(o["reason"] == k for o in ex) for k in order}
    print(f"{len(ex)} validation examples written to {out}: {counts}")
    for o in ex:
        a = o["archived"]
        print(f"  {o['position']:02d} val #{o['index']:5d} {o['reason']:15} label {o['label_short']:13} | INT8 {SHORT[a['int8']['class']]:13} "
              f"{a['int8']['confidence']:.5f} {'acc' if a['int8']['accepted'] else 'REV'} | FP32 {SHORT[a['fp32']['class']]:13} "
              f"{a['fp32']['confidence']:.5f} {'acc' if a['fp32']['accepted'] else 'REV'}")


if __name__ == "__main__":
    main()
