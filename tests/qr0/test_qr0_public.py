"""Public QR0 tests: JSON inputs only. Expected values below are regression values; the generator reads them from
the sources and never contains them."""

import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import build_qr0 as B

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
INPUTS = RES / "QR0" / "inputs"
GEN = ROOT / "scripts" / "build_qr0.py"


def run(results, out, mode="publish", inputs=None):
    cmd = [sys.executable, str(GEN), "--results", str(results), "--out", str(out), "--mode", mode]
    if inputs:
        cmd += ["--inputs", str(inputs)]
    return subprocess.run(cmd, capture_output=True, text=True)


@pytest.fixture(scope="module")
def built():
    table, problems = B.build(B.Sources(RES, INPUTS))
    return table, problems


@pytest.fixture(scope="module")
def table(built):
    return built[0]


@pytest.fixture()
def results_copy(tmp_path):
    dst = tmp_path / "results"
    shutil.copytree(RES, dst, ignore=shutil.ignore_patterns("figures", "*.png"))
    return dst


def resolve(source: dict):
    f, field = source["file"], source["field"]
    data = json.loads((ROOT / f).read_bytes())
    if f == "results/freeze.json":
        entries = {e["run_id"]: e["items"] for e in data}
        run_id = next(r for r in sorted(entries, key=len, reverse=True) if field.startswith(r + "."))
        data, field = entries[run_id], field[len(run_id) + 1:]
    parts, o, i = field.split("."), data, 0
    while i < len(parts):
        for j in range(len(parts), i, -1):
            k = ".".join(parts[i:j])
            if isinstance(o, dict) and k in o:
                o, i = o[k], j
                break
        else:
            raise KeyError(field)
    return o


# ---------------------------------------------------------------- content
def test_no_problem_on_published_inputs(built):
    assert built[1] == []


def test_ids_and_status_counts(table):
    ids = [c["id"] for c in table["cells"]]
    assert len(ids) == len(set(ids)) == 258
    counts = {s: sum(c["status"] == s for c in table["cells"]) for s in ("archived", "computed", "structural", "inherited", "unavailable")}
    assert counts == {"archived": 82, "computed": 7, "structural": 9, "inherited": 4, "unavailable": 156}


def test_every_archived_cell_equals_its_field(table):
    for c in table["cells"]:
        if c["status"] == "archived":
            assert resolve(c["source"]) == c["value"], c["id"]
            if "std_field" in c["source"]:
                assert resolve({"file": c["source"]["file"], "field": c["source"]["std_field"]}) == c["std"]
                assert resolve({"file": c["source"]["file"], "field": c["source"]["values_field"]}) == c["values"]


def test_missing_values_are_null_with_reason_never_zero(table):
    for c in table["cells"]:
        if c["status"] == "unavailable":
            assert c["value"] is None and c["reason"] and c["reason_fr"] and "split" not in c, c["id"]
        else:
            assert c["value"] is not None and c.get("unit"), c["id"]
        if c["value"] == 0:
            assert c["status"] in ("structural", "inherited") or c["id"] == "robustness.pgd10_accuracy_eps4.DIR05.seed_0", c["id"]


def test_data_scopes(table):
    filled = [c for c in table["cells"] if c["status"] != "unavailable"]
    dec = [c for c in filled if c["dimension"] == "decentralisation"]
    assert len(dec) == 18 and all(c["split"].startswith("train (89,996 images, 4 simulated clients)") for c in dec)
    for c in filled:
        if c["dimension"] in ("performance", "reliability", "robustness"):
            if c["id"].startswith("performance.") and c["variant"] == "FLAT":
                assert c["split"].startswith("test (whole split") and "n" not in c, c["id"]
            else:
                assert c["split"].startswith("test (7,180 images"), c["id"]
        elif c["indicator"].startswith("deletion"):
            assert c["split"] == "test (E6 sample, 900 images)", c["id"]
        elif c["indicator"].startswith("sanity"):
            assert c["split"].startswith("test (100 sanity-check pairs,") and c["n_used"] <= c["n_pairs"] == 100, c["id"]
        elif c["indicator"] == "latency_p50_ms_local":
            assert c["split"].startswith("validation (50 fixed images") and c["warmup"] == 50 and c["runs"] == 500
        elif c["indicator"] == "onnx_size_mb":
            assert "split" not in c, c["id"]


def test_computation_provenance(table):
    assert "PyTorch FP32" not in json.dumps(table["cells"])
    for c in table["cells"]:
        if c["status"] == "unavailable":
            continue
        assert c["computation"] in table["computation_provenance"], c["id"]
        if c["dimension"] == "performance":
            assert c["computation"] == ("e5_onnx" if c["variant"] in ("INT8", "FP32ONNX") else "pytorch_test_eval")
        if c["dimension"] == "reliability":
            assert c["computation"] == ("e5_onnx" if c["variant"] in ("INT8", "FP32ONNX") else "e3_archived_logits")
        if c["dimension"] == "robustness":
            assert c["computation"] == "e4_attacks"
        if c["dimension"] == "interpretability":
            assert c["computation"] == "e6_strict_fp32"
    assert "not_established" in table["computation_provenance"]["pytorch_test_eval"]


def test_selective_rows_and_denominators(table):
    rows = [(r["n"], r["n_accepted"], r["errors_accepted"]) for r in table["checks"]["selective_rows"]]
    assert rows == [(7180, 5697, 46), (7180, 5696, 46), (7180, 5697, 47)]
    by = {c["id"]: c["value"] for c in table["cells"]}
    for v in ("DIR05", "INT8", "FP32ONNX"):
        na, ea = by[f"reliability.n_accepted_at_tau.{v}.seed_0"], by[f"reliability.errors_accepted_at_tau.{v}.seed_0"]
        assert math.isclose(by[f"reliability.accuracy_accepted_at_tau.{v}.seed_0"], 1 - ea / na, abs_tol=1e-12)
        assert math.isclose(by[f"reliability.coverage_at_tau.{v}.seed_0"], na / 7180, abs_tol=1e-12)


def test_tau_and_no_transfer(table):
    for c in table["cells"]:
        if c["indicator"].endswith("_at_tau") and c["variant"] in ("CENT", "IID", "FLAT"):
            assert c["reason_key"] == "no_tau"
        if c["scope"] == "seed_0" and c["variant"] in ("INT8", "FP32ONNX") and c["dimension"] in ("robustness", "interpretability"):
            assert c["reason_key"] in ("onnx_no_e4", "onnx_no_e6")
        if c["scope"] == "seed_0" and c["variant"] == "FLAT" and c["indicator"] in ("ece_after_ts", "nll_after_ts", "aurc_after_ts"):
            assert c["reason_key"] == "flat_calibration"


def test_seed0_and_means_are_separate(table):
    by = {c["id"]: c for c in table["cells"]}
    for v in ("CENT", "IID", "DIR05"):
        m, s0 = by[f"performance.macro_f1.{v}.mean_3_seeds"], by[f"performance.macro_f1.{v}.seed_0"]
        assert m["n_seeds"] == 3 and m["values"][0] == s0["value"] and math.isclose(m["value"], sum(m["values"]) / 3, abs_tol=1e-12)


def test_communication(table):
    ext = json.loads((INPUTS / B.COMM_FILE).read_bytes())
    for r, e in ext["runs"].items():
        assert set(e) >= {"run_id", "config", "rounds_completed", "model_transfer_bytes", "communication_bytes_total"}
        assert not {"checkpoint", "env", "history", "best_pgd_checkpoint", "val_final"} & set(e)
        assert sum(e["communication_bytes_per_round"]) == e["communication_bytes_total"]
    for v in ("IID", "DIR05", "FLAT"):
        c = next(x for x in table["cells"] if x["id"] == f"decentralisation.weights_communicated_bytes.{v}.seed_0")
        assert c["value"] == c["rounds"] * 2 * c["clients"] * c["model_transfer_bytes"] == 1_768_370_880


def test_latency_sessions(table):
    c = next(x for x in table["cells"] if x["id"] == "efficiency.latency_p50_ms_local.INT8.seed_0")
    assert set(c["sessions"]) == {f"{s}.threads_{t}" for s in ("local-pc_session2", "local-pc_session1", "colab-cpu") for t in "01"}
    assert "median" in c["note"] and "VNNI" in c["note"] and table["checks"]["bench_indices_sha256_same_in_3_sessions"]


def test_decision_stability(table):
    s = table["decision_stability_E5"]
    assert (s["class_changes"]["value"], s["status_changes"]["value"], s["accepted_to_flagged"]["value"],
            s["flagged_to_accepted"]["value"], s["status_changes_with_class_change"]["value"],
            s["net_change_accepted"]["value"]) == (24, 139, 69, 70, 0, 1)
    assert all(v is True for k, v in table["checks"].items() if k.startswith("derived_"))


def test_sources_are_public_and_hashed(table):
    assert table["inputs"]["results/freeze.json"] == B.FREEZE_SHA256
    for f, h in table["inputs"].items():
        assert f.startswith("results/") and hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h, f
    text = json.dumps(table)
    for bad in ("runs/", "Downloads", "/content/", "C:\\\\", "Users"):
        assert bad not in text, bad


def test_generator_reads_results_from_sources():
    src = GEN.read_text(encoding="utf-8")
    for lit in ("0.9621", "0.9506", "5697", "5696", "1768370880", "5.233", "7180"):
        assert lit not in src, lit


# ---------------------------------------------------------------- reproduction, line endings, failures
def test_published_outputs_reproduced_exactly(tmp_path):
    outs = []
    for k in (1, 2):
        r = run(RES, tmp_path / f"g{k}")
        assert r.returncode == 0, r.stderr
        outs.append([(tmp_path / f"g{k}" / f).read_bytes() for f in ("QR0_table.json", "QR0_table.md")])
    assert outs[0] == outs[1]
    assert outs[0] == [(RES / "QR0" / f).read_bytes() for f in ("QR0_table.json", "QR0_table.md")]
    for b in outs[0]:
        assert b"\r" not in b
        b.decode("utf-8")
    assert "version de revue" not in outs[0][1].decode("utf-8")


def test_public_inputs_are_lf_utf8():
    for p in INPUTS.glob("*.json"):
        b = p.read_bytes()
        assert b"\r" not in b and b.endswith(b"\n"), p.name
        json.loads(b.decode("utf-8"))


def test_missing_input_stops_publication(results_copy, tmp_path):
    (results_copy / "QR0" / "inputs" / B.COMM_FILE).unlink()
    out = tmp_path / "out"
    r = run(results_copy, out)
    assert r.returncode == 2 and "missing input" in r.stderr and not out.exists()
    r = run(results_copy, out, mode="review")
    t = json.loads((out / "QR0_table.json").read_bytes())
    assert r.returncode == 1 and t["problems"] and any(c.get("reason_key") == "missing_input" for c in t["cells"])
    assert "version de revue" in (out / "QR0_table.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("field,delta", [("flagged_to_accepted", 1), ("class_changes", 1), ("status_changes", -1)])
def test_inconsistent_derived_stops_publication(results_copy, tmp_path, field, delta):
    p = results_copy / "QR0" / "inputs" / B.STAB_FILE
    d = json.loads(p.read_bytes())
    d[field]["value"] += delta
    p.write_bytes((json.dumps(d, indent=1) + "\n").encode())
    out = tmp_path / "out"
    r = run(results_copy, out)
    assert r.returncode == 2 and "check failed" in r.stderr and not out.exists()


def test_derived_from_another_source_version_is_refused(results_copy, tmp_path):
    p = results_copy / "QR0" / "inputs" / B.STAB_FILE
    d = json.loads(p.read_bytes())
    d["inputs"][0]["sha256"] = "0" * 64
    p.write_bytes((json.dumps(d, indent=1) + "\n").encode())
    r = run(results_copy, tmp_path / "out")
    assert r.returncode == 2 and "derived from another version" in r.stderr


def test_crlf_working_copy_is_refused_not_normalised(results_copy, tmp_path):
    p = results_copy / "phase1_data_summary.json"
    p.write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    r = run(results_copy, tmp_path / "out")
    assert r.returncode == 2 and "CRLF" in r.stderr
    f = results_copy / "freeze.json"
    f.write_bytes(f.read_bytes().replace(b"\n", b"\r\n"))
    r = run(results_copy, tmp_path / "out2")
    assert r.returncode == 2 and "freeze.json differs from the published freeze" in r.stderr


def test_byte_exact_benchmark_files_keep_their_bytes(table):
    for f, h in table["inputs"].items():
        if f.startswith("results/E5_benchmark/"):
            assert hashlib.sha256((ROOT / f).read_bytes()).hexdigest() == h


# ---------------------------------------------------------------- non-regression for the second audit
def _refused(results_copy, tmp_path, needle):
    out = tmp_path / "out"
    r = run(results_copy, out)
    assert r.returncode == 2, r.stdout + r.stderr
    assert needle in r.stderr, r.stderr
    assert not out.exists()


def _edit(path, fn):
    d = json.loads(path.read_bytes())
    fn(d)
    path.write_bytes((json.dumps(d, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))


def _resign(results_copy):
    """Update the provenance manifest after an edit of the extract, to reach the arithmetic checks."""
    inp = results_copy / "QR0" / "inputs"
    _edit(inp / B.PROV_FILE, lambda d: d.update(extract_sha256=hashlib.sha256((inp / B.COMM_FILE).read_bytes()).hexdigest()))


def test_provenance_manifest_is_mandatory(results_copy, tmp_path):
    (results_copy / "QR0" / "inputs" / B.PROV_FILE).unlink()
    _refused(results_copy, tmp_path, f"missing input results/QR0/inputs/{B.PROV_FILE}")


def test_provenance_declared_extract_hash(results_copy, tmp_path):
    _edit(results_copy / "QR0" / "inputs" / B.PROV_FILE, lambda d: d.update(extract_sha256="f" * 64))
    _refused(results_copy, tmp_path, "declared extract file or SHA-256 differs")


def test_extract_changed_by_one_byte(results_copy, tmp_path):
    p = results_copy / "QR0" / "inputs" / B.COMM_FILE
    b = p.read_bytes()
    p.write_bytes(b.replace(b'"communication_bytes_total": 1768370880', b'"communication_bytes_total": 1768370881', 1))
    assert p.read_bytes() != b
    _refused(results_copy, tmp_path, "declared extract file or SHA-256 differs")


def test_provenance_runs_freeze_and_status(results_copy, tmp_path):
    inp = results_copy / "QR0" / "inputs"
    _edit(inp / B.PROV_FILE, lambda d: d["runs"].pop())
    _refused(results_copy, tmp_path, "instead of the 7 expected runs")


def test_provenance_unverified_original(results_copy, tmp_path):
    _edit(results_copy / "QR0" / "inputs" / B.PROV_FILE, lambda d: d["runs"][0].update(verification_status="inconsistent"))
    _refused(results_copy, tmp_path, "is not a verified original")


def test_provenance_not_linked_to_freeze(results_copy, tmp_path):
    _edit(results_copy / "QR0" / "inputs" / B.PROV_FILE, lambda d: d.update(freeze_sha256="0" * 64))
    _refused(results_copy, tmp_path, "not linked to the published freeze")


def test_provenance_is_a_referenced_source(table):
    assert "results/QR0/inputs/QR0_histories_provenance.json" in table["inputs"]
    c = next(x for x in table["cells"] if x["id"] == "decentralisation.weights_communicated_bytes.DIR05.seed_0")
    assert c["provenance"] == "results/QR0/inputs/QR0_histories_provenance.json"


@pytest.mark.parametrize("edit,needle", [
    (lambda e: e.update(communication_bytes_total=e["communication_bytes_total"] + 1), "sum of the rounds"),
    (lambda e: e["communication_bytes_per_round"].__setitem__(0, e["communication_bytes_per_round"][0] + 1), "per round"),
    (lambda e: e.update(model_transfer_bytes=e["model_transfer_bytes"] + 1), "per round"),
    (lambda e: e["clients_per_round"].__setitem__(3, 3), "clients per round"),
    (lambda e: e.update(rounds_completed=9), "number of rounds"),
    (lambda e: e["config"].update(seed=5), "seed or lr differ from the freeze"),
])
def test_communication_arithmetic(results_copy, tmp_path, edit, needle):
    p = results_copy / "QR0" / "inputs" / B.COMM_FILE
    _edit(p, lambda d: edit(d["runs"]["E2-DIR05-s1"]))
    _resign(results_copy)
    _refused(results_copy, tmp_path, needle)


def test_consistent_total_change_also_refused(results_copy, tmp_path):
    """+1 byte on the total and on one round keeps the sum but breaks 2 x K x model_transfer_bytes."""
    p = results_copy / "QR0" / "inputs" / B.COMM_FILE
    def edit(d):
        e = d["runs"]["E2-DIR05-s0"]
        e["communication_bytes_total"] += 1
        e["communication_bytes_per_round"][-1] += 1
    _edit(p, edit)
    _resign(results_copy)
    _refused(results_copy, tmp_path, "2 x K x model_transfer_bytes")


@pytest.mark.parametrize("edit,needle", [
    (lambda d: d.update(inputs=[]), "declared inputs"),
    (lambda d: d["inputs"].append(dict(d["inputs"][0])), "declared inputs"),
    (lambda d: d["inputs"].pop(1), "declared inputs"),
    (lambda d: next(i for i in d["inputs"] if i["role"] == "private_logits").update(sha256="a" * 64), "logits of"),
    (lambda d: next(i for i in d["inputs"] if i["role"] == "public_manifest").update(sha256="b" * 64), "derived from another version"),
    (lambda d: next(i for i in d["inputs"] if i["role"] == "e5_summary").update(file="results/other.json"), "declares"),
    (lambda d: d["rule"].update(T_int8=1.0), "temperatures differ from the freeze"),
])
def test_e5_derived_provenance(results_copy, tmp_path, edit, needle):
    _edit(results_copy / "QR0" / "inputs" / B.STAB_FILE, edit)
    _refused(results_copy, tmp_path, needle)


@pytest.mark.parametrize("rel,path", [
    ("E1_test_summary.json", ["per_run", "E1-DEIT-s0", "n"]),
    ("E1_test_summary.json", ["per_run", "E1-DEIT-s2", "n"]),
    ("E2_test_summary.json", ["per_run", "E2-IID-s0", "n"]),
    ("E3_test_summary.json", ["per_variant", "E3-E2-DIR05-s0", "T", "n"]),
    ("E5_test_summary.json", ["per_variant", "E5-E2-DIR05-s0-dynamic", "metrics", "n"]),
    ("E4_test_summary.json", ["attacks", "E4-ATK-E2-DIR05-s0", "pgd10x1_eps4", "n"]),
])
def test_denominators_read_from_each_source(results_copy, tmp_path, rel, path):
    def edit(d):
        o = d
        for k in path[:-1]:
            o = o[k]
        o[path[-1]] -= 1
    _edit(results_copy / rel, edit)
    _refused(results_copy, tmp_path, "n = 7179 in the source")


def test_cells_report_their_own_source_n(table):
    for c in table["cells"]:
        if "n_source" in c and "field" in c["n_source"]:
            assert resolve(c["n_source"]) == c["n"], c["id"]
    flat = next(x for x in table["cells"] if x["id"] == "performance.accuracy.FLAT.seed_0")
    assert "n" not in flat and "not recorded" in flat["n_note"]


def test_e4_experiment_field_distinguished():
    ext = json.loads((INPUTS / B.COMM_FILE).read_bytes())
    e = ext["runs"]["E4-FLAT-DIR05-s0"]
    assert e["experiment"] == "E4" and e["experiment_field_as_recorded"] == "E2" and "PROJECT_STATUS" in e["experiment_field_note"]
    for rid in ("E2-IID-s0", "E2-DIR05-s2"):
        assert ext["runs"][rid]["experiment"] == ext["runs"][rid]["experiment_field_as_recorded"] == "E2"
        assert "experiment_field_note" not in ext["runs"][rid]


def test_markdown_precision_section_in_french():
    md = (RES / "QR0" / "QR0_table.md").read_text(encoding="utf-8")
    sec = md.split("## Précision de calcul", 1)[1].split("## ", 1)[0]
    assert "Établi :" in sec and "Non établi :" in sec
    for en in (" the ", " is not ", " recorded in ", "established", " only "):
        assert en not in sec, en
