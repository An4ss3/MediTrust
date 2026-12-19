"""Check the files the application needs against the frozen register (SHA-256), without starting it.

    .venv-app\\Scripts\\python.exe scripts/verify_artifacts.py

Exit code 0 when every ONNX file is present and identical to the frozen one (the checkpoint and the validation
logits are reported but only degrade one feature), 2 otherwise. Read-only: nothing is written.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.artifacts import ArtifactRegistry  # noqa: E402
from app.config import AppConfig  # noqa: E402
from app.examples import ExampleStore  # noqa: E402


def main() -> int:
    cfg = AppConfig()
    reg = ArtifactRegistry(cfg)
    print(f"freeze: {cfg.freeze_path} ({len(reg.freeze)} entries, sha256 checked)")
    fatal = False
    for r in reg.report():
        print(f"[{r['status']:>8}] {r['name']:<34} {r['required_for']}")
        if r["status"] != "ok":
            print(f"           {r['message']}")
            fatal |= r["name"].endswith(".onnx")
    try:
        n = len(ExampleStore(cfg))
        print(f"[      ok] examples: {n} validation images, manifest and PNG hashes checked")
    except Exception as e:  # noqa: BLE001
        print(f"[ missing] examples: {getattr(e, 'user_message', e)}")
        fatal = True
    return 2 if fatal else 0


if __name__ == "__main__":
    raise SystemExit(main())
