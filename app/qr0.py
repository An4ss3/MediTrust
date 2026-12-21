"""Read-only access to the published QR0 layer (results/QR0/QR0_table.json, step 7.3) for the interface.

Checks on first load, in this order (the interface shows an explanatory error and no value if one fails):

1. SHA-256 of the table file equals ``PUBLISHED_QR0_SHA256``, a trusted reference written in this module and
   independent of the file being loaded (so an edited table, e.g. 139 -> 140, is refused);
2. the table was generated in publication mode without problem and is linked to the published freeze;
3. every file cited by a cell is listed among the table's inputs, and every listed input still has its recorded
   SHA-256 (the table is not older than its sources);
4. the E5 decision-stability counts agree with the accepted-image cells (transitions add up, net change).

Updating after a new QR0 publication: rebuild with ``python scripts/build_qr0.py`` (publication mode), review and
publish the table, then set ``PUBLISHED_QR0_SHA256`` to the SHA-256 of the published ``results/QR0/QR0_table.json``
(``python -c "import hashlib;print(hashlib.sha256(open('results/QR0/QR0_table.json','rb').read()).hexdigest())"``)
in the same commit, and run the application tests.
"""

from __future__ import annotations

import hashlib
import json
import threading

from app.artifacts import FREEZE_SHA256
from app.config import AppConfig
from app.errors import ArtifactError

PUBLISHED_QR0_SHA256 = "1a076916de6e93d54c57eef8e919459202f728f849c5ea603d9ebd31dd85754d"   # QR0 table of ca4cf06
UPDATE_HINT = "see the docstring of app/qr0.py"


def _cited_files(cells) -> set:
    out = set()
    for c in cells:
        for key in ("source", "n_source"):
            s = c.get(key) or {}
            f = s.get("file")
            if isinstance(f, str) and f.startswith("results/") and f.endswith(".json"):
                out.add(f)
    return out


class QR0Store:
    def __init__(self, config: AppConfig, expected_sha256: str = PUBLISHED_QR0_SHA256):
        self.config = config
        self.expected_sha256 = expected_sha256
        self._table = None
        self._lock = threading.Lock()

    @property
    def path(self):
        return self.config.results_dir / "QR0" / "QR0_table.json"

    def _load(self) -> dict:
        if not self.path.exists():
            raise ArtifactError("The QR0 table is missing (results/QR0/QR0_table.json): the scientific summary cannot be shown.")
        raw = self.path.read_bytes()
        got = hashlib.sha256(raw).hexdigest()
        if got != self.expected_sha256:
            raise ArtifactError("The QR0 table differs from the published version: no value is shown. Restore "
                                "results/QR0/QR0_table.json from Git or update the reference after a new QR0 publication "
                                f"({UPDATE_HINT}).", f"sha256 {got}")
        t = json.loads(raw)
        if t.get("mode") != "publish" or t.get("problems"):
            raise ArtifactError("The QR0 table was not generated in publication mode.")
        inputs = t.get("inputs", {})
        if inputs.get("results/freeze.json") != FREEZE_SHA256:
            raise ArtifactError("The QR0 table is not linked to the published freeze.")
        missing = sorted(_cited_files(t["cells"]) - set(inputs))
        if missing:
            raise ArtifactError(f"The QR0 table cites sources that it does not list: {', '.join(missing)}.")
        for f, h in inputs.items():
            p = self.config.repo_root / f
            if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != h:
                raise ArtifactError(f"The QR0 table is older than its source {f}: rebuild it with scripts/build_qr0.py.")
        by_id = {c["id"]: c for c in t["cells"]}
        s = t["decision_stability_E5"]
        a2f, f2a, sw = s["accepted_to_flagged"]["value"], s["flagged_to_accepted"]["value"], s["status_changes"]["value"]
        n8 = by_id["reliability.n_accepted_at_tau.INT8.seed_0"]["value"]
        n32 = by_id["reliability.n_accepted_at_tau.FP32ONNX.seed_0"]["value"]
        if a2f + f2a != sw or f2a - a2f != n8 - n32 or s["net_change_accepted"]["value"] != n8 - n32 \
                or (s["n_accepted"]["int8"], s["n_accepted"]["fp32"]) != (n8, n32):
            raise ArtifactError("The E5 decision-stability counts of the QR0 table are inconsistent.")
        t["by_id"] = by_id
        return t

    def table(self) -> dict:
        with self._lock:
            if self._table is None:
                self._table = self._load()
            return self._table

    def cell(self, cid: str) -> dict:
        c = self.table()["by_id"][cid]
        if c["status"] == "unavailable":
            return {"value": None, "status": "unavailable", "reason": c["reason"], "qr0_cell": cid}
        src = dict(c.get("source", {}))
        src["qr0_cell"] = cid
        for k in ("split", "n", "computation", "engine", "platform", "note", "model"):
            if k in c:
                src.setdefault(k, c[k])
        return {"value": c["value"], "unit": c.get("unit"), "status": c["status"], "source": src, "cell": c}

    def stability(self) -> dict:
        return self.table()["decision_stability_E5"]

    def provenance(self, key: str) -> dict:
        return self.table()["computation_provenance"][key]
