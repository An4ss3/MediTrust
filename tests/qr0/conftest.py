"""Tests of the QR0 table (step 7.3).

- ``test_qr0_public.py``: rebuild and consistency checks from the public JSON files only (no NPZ, no model, no
  dataset). Collected whenever results/QR0/inputs exists, i.e. in every tree where the QR0 layer is installed; they
  then run with the normal suite and fail, never skip, when something is wrong.
- ``test_qr0_private.py``: optional check of the public inputs against the private artefacts (archived E5 test logits,
  verified run summaries). Collected only with ``MEDITRUST_QR0_PRIVATE=1``; it fails if those artefacts are missing.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

collect_ignore = []
if not (ROOT / "results" / "QR0" / "inputs").is_dir():
    collect_ignore.append("test_qr0_public.py")          # QR0 layer not installed in this tree
if os.environ.get("MEDITRUST_QR0_PRIVATE") != "1":
    collect_ignore.append("test_qr0_private.py")
