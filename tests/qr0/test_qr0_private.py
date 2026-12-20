"""Optional private check (MEDITRUST_QR0_PRIVATE=1): the public QR0 inputs equal what the scripts produce from the
private artefacts. Needs the archived E5 test logits (runs/E5_test/test, logits member only) and the verified run
summaries (runs/histories/E1E2). Fails, never skips, when they are missing. No test image or label is read."""

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INPUTS = ROOT / "results" / "QR0" / "inputs"
PRIVATE_LOGITS = ROOT / "runs" / "E5_test" / "test"
PRIVATE_HISTORIES = ROOT / "runs" / "histories" / "E1E2"


def test_private_artefacts_present():
    assert (PRIVATE_LOGITS / "E5-E2-DIR05-s0-dynamic" / "logits.npz").exists()
    assert (PRIVATE_LOGITS / "E5-E2-DIR05-s0-fp32" / "logits.npz").exists()
    assert json.loads((PRIVATE_HISTORIES / "MANIFEST.json").read_text(encoding="utf-8"))["all_verified"] is True


def test_derived_input_regenerated_identically(tmp_path):
    out = tmp_path / "stab.json"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "qr0_derived.py"), "--logits-root", str(PRIVATE_LOGITS),
                        "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert out.read_bytes() == (INPUTS / "QR0_E5_decision_stability.json").read_bytes()


def test_history_extract_regenerated_identically(tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "qr0_extract_histories.py"), "--histories", str(PRIVATE_HISTORIES),
                        "--out", str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for f in ("QR0_communication_inputs.json", "QR0_histories_provenance.json"):
        assert (tmp_path / f).read_bytes() == (INPUTS / f).read_bytes(), f


def test_derived_never_reads_labels():
    src = (ROOT / "scripts" / "qr0_derived.py").read_text(encoding="utf-8")
    assert 'f["logits"]' in src and 'f["labels"]' not in src and "pathmnist" not in src.lower()
