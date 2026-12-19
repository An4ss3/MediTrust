import json
import re
from pathlib import Path

import pytest

from app.results_store import ResultsStore

REPO = Path(__file__).resolve().parents[2]


def _resolve(source: dict):
    data = json.loads((REPO / source["file"]).read_text(encoding="utf-8"))
    field = source["field"]
    if source["file"] == "results/freeze.json":
        entries = {e["run_id"]: e["items"] for e in data}
        run = next(r for r in sorted(entries, key=len, reverse=True) if field.startswith(r + "."))
        obj, rest = entries[run], field[len(run) + 1:]
    else:
        obj, rest = data, field
    # keys may contain dots: walk greedily, longest key first
    parts = rest.split(".")
    i = 0
    while i < len(parts):
        for j in range(len(parts), i, -1):
            key = ".".join(parts[i:j])
            if isinstance(obj, dict) and key in obj:
                obj, i = obj[key], j
                break
        else:
            raise KeyError(rest)
    return obj


def test_every_overview_value_equals_its_source_field(config):
    ov = ResultsStore(config).overview()
    n = 0
    for key in ("int8", "fp32"):
        for name, v in ov[key].items():
            if name == "size_reduction":
                continue
            assert _resolve(v["source"]) == v["value"], (key, name)
            n += 1
    for name in ("tau", "tau_target_coverage", "n_clients", "n_test"):
        assert _resolve(ov[name]["source"]) == ov[name]["value"]
    assert n == 22                         # 11 values per variant


def test_derived_size_reduction(config):
    ov = ResultsStore(config).overview()
    assert ov["int8"]["size_reduction"]["value"] == pytest.approx(
        1 - ov["int8"]["size_bytes"]["value"] / ov["fp32"]["size_bytes"]["value"])


def test_sources_table_names_a_file_for_every_value(config):
    rs = ResultsStore(config)
    rows = rs.sources_table(rs.overview())
    assert rows and all(r["file"].startswith("results/") and r["field"] for r in rows)


# Values that appear in the validated mock-up as hard-coded data. None of them may be written in the application
# code: the interface must read them from results/ (decision D7-1: the mock-up is not a scientific source).
MOCKUP_LITERALS = ["96.21", "95.07", "79.35", "99.18", "22.25", "6.38", "5.23", "7.00", "1.0211", "0.9968", "99.68",
                   "5,697", "1,483", "5697", "1483", "7,180", "71.3", "64.2", "99.67", "139 of", "89.8%", "94.2%"]


@pytest.mark.parametrize("rel", ["app/ui/app.js", "app/ui/styles.css", "app/api.py", "app/ui/__init__.py",
                                 "app/inference.py", "app/app.py"])
def test_no_hard_coded_metric(rel):
    text = (REPO / rel).read_text(encoding="utf-8")
    found = [lit for lit in MOCKUP_LITERALS if re.search(r"(?<![\w.])" + re.escape(lit) + r"(?![\w])", text)]
    assert not found, f"{rel} contains {found}"
