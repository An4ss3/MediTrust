"""QR0 scientific table (protocol §6, decisions D7-10 to D7-13), rebuilt from public JSON files only.

    python scripts/build_qr0.py [--results results] [--inputs results/QR0/inputs] [--out results/QR0] [--mode publish|review]

Inputs (JSON only, all in Git once published):

- results/*.json, results/E6/<run>/result.json, results/E5_benchmark/<session>/*.json, results/freeze.json;
- results/QR0/inputs/QR0_communication_inputs.json (minimal extract of 7 verified run summaries,
  scripts/qr0_extract_histories.py) and results/QR0/inputs/QR0_E5_decision_stability.json (aggregated counts,
  scripts/qr0_derived.py). The private files behind them (run summaries, archived logits) are never read here.

No model, no dataset, no NPZ, no inference. Every cell carries a status (archived | computed | structural | inherited
| unavailable), a value (null when unavailable, never 0 for a missing measure), a unit, a source (file + field, or a
formula over cited cells), the model id, the engine, the computation provenance, the data scope and its size.

Mode ``publish`` (default) stops before writing anything if an input is missing, a hash or a consistency check fails,
or a source file in a line-ending-normalised path of Git has been changed by the working copy. Mode ``review`` writes
the table with the failures listed and exits with code 1. Outputs are UTF-8 with LF line endings, without timestamp:
two runs on the same inputs give the same bytes on every platform.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FREEZE_SHA256 = "8ff7b6d680f51662982cfda8047d2277ab12c237323ee87fedbbf13968309596"   # published E5 freeze (75db8f0)
FREEZE_ENTRIES = 45
BYTE_EXACT_DIRS = ("E5_benchmark/",)       # archived byte for byte (results/E5_benchmark/.gitattributes: -text)
COMM_FILE, STAB_FILE, PROV_FILE = "QR0_communication_inputs.json", "QR0_E5_decision_stability.json", "QR0_histories_provenance.json"
COMM_RUNS = {"IID": ["E2-IID-s0", "E2-IID-s1", "E2-IID-s2"], "DIR05": ["E2-DIR05-s0", "E2-DIR05-s1", "E2-DIR05-s2"],
             "FLAT": ["E4-FLAT-DIR05-s0"]}                      # runs whose communication volume enters QR0
E5_PAIR = ("E5-E2-DIR05-s0-fp32", "E5-E2-DIR05-s0-dynamic")

VARIANTS = {
    "CENT": {"label": "E2-CENT", "seed0": "E1-DEIT-s0", "agg": "CENT", "engine": "PyTorch (float32 weights)",
             "note": "centralised DeiT-Tiny; E2-CENT reuses the frozen E1-DEIT runs (seeds 0-2)"},
    "IID": {"label": "E2-IID", "seed0": "E2-IID-s0", "agg": "IID", "engine": "PyTorch (float32 weights)",
            "note": "FedAvg, 4 simulated clients, IID partition"},
    "DIR05": {"label": "E2-DIR05 (M_FL = M*)", "seed0": "E2-DIR05-s0", "agg": "DIR05", "engine": "PyTorch (float32 weights)",
              "note": "FedAvg, 4 simulated clients, Dirichlet 0.5; seed 0 is M_FL and M* (reference checkpoint)"},
    "FLAT": {"label": "M_FL-AT", "seed0": "E4-FLAT-DIR05-s0", "agg": None, "engine": "PyTorch (float32 weights)",
             "note": "federated adversarial training (FGSM-RS, 4/255), DIR05, one seed"},
    "INT8": {"label": "M* INT8 dynamique", "seed0": "E5-E2-DIR05-s0-dynamic", "agg": None, "engine": "ONNX Runtime CPU",
             "note": "dynamic INT8 ONNX graph of M*, evaluated on Colab CPU (E5)"},
    "FP32ONNX": {"label": "M* FP32 ONNX (comparaison)", "seed0": "E5-E2-DIR05-s0-fp32", "agg": None, "engine": "ONNX Runtime CPU",
                 "note": "FP32 ONNX graph of M*, explicit comparison for INT8 (E5)"},
}
ORDER = list(VARIANTS)

# How each family of values was computed, with what is established and what is not (audit point 2).
COMPUTATION = {
    "pytorch_test_eval": {
        "engine": "PyTorch, DeiT-Tiny (timm), float32 weights",
        "established": "src/evaluate.py at the commits of the test log (152b464 for E1, cf59bf1 for E2, 4180f96 for the clean "
                       "test of M_FL-AT): evaluate_test calls predict without changing amp=True, and predict runs the forward "
                       "pass under torch.autocast('cuda', float16) when the device is CUDA; the logits are converted to "
                       "float32 before being saved",
        "not_established": "the device of the test runs is not recorded in E1/E2/E4_test_summary.json (the notebooks select "
                           "CUDA when available): float16 autocast is the code path on GPU, not a recorded fact"},
    "e3_archived_logits": {
        "engine": "NumPy, from the archived E1/E2 test logits (float32)",
        "established": "E3 recomputes calibration, risk-coverage and selective metrics from the archived logits only "
                       "(E3_test_summary.json: source); no model is run on the test set; probabilities in float64",
        "inherits": "pytorch_test_eval (the logits themselves)"},
    "e4_attacks": {
        "engine": "PyTorch, float32 weights",
        "established": "src/robustness.py at fef8ecc: fgsm and pgd use amp=False by default and evaluate_attacks evaluates "
                       "model(x_adv) without autocast",
        "not_established": "device and TF32 settings are not recorded in E4_test_summary.json"},
    "e6_strict_fp32": {
        "engine": "PyTorch, strict FP32 on CUDA",
        "established": "E6_test_summary.json env: precision fp32, Tesla T4, TF32 disabled, deterministic algorithms "
                       "(E6-amendment-1)"},
    "e5_onnx": {
        "engine": "ONNX Runtime CPU",
        "established": "E5_test_summary.json: platform colab-cpu with checked CPU lock, batch 1; FP32 graph or dynamic INT8 "
                       "graph (MatMulInteger); the 24 class and 139 status changes compare these two graphs only"},
    "onnx_file": {"engine": "ONNX file", "established": "size in bytes recorded in results/freeze.json (graph.bytes)"},
    "e5_benchmark": {
        "engine": "ONNX Runtime CPU, batch 1",
        "established": "src/edge.latency: only session.run is timed (perf_counter_ns), inputs prepared before timing"},
    "fedavg_counters": {
        "engine": "simulated FedAvg (src/federated.py)",
        "established": "communication_bytes = 2 x K x model_transfer_bytes per round, model_transfer_bytes = size of the "
                       "float32 state_dict (src/federated.state_bytes); 4 clients simulated sequentially on one Colab GPU; "
                       "no network, no protocol overhead, no compression"},
    "scenario": {"engine": "definition of the scenario", "established": "consequence of the design, not a measurement"},
}

COMPUTATION_FR = {
    "pytorch_test_eval": {
        "engine": "PyTorch, DeiT-Tiny (timm), poids float32",
        "established": "dans src/evaluate.py aux commits du journal de test (152b464 pour E1, cf59bf1 pour E2, 4180f96 pour le "
                       "test propre de M_FL-AT), evaluate_test appelle predict sans modifier amp=True, et predict exécute la "
                       "passe avant sous torch.autocast('cuda', float16) lorsque le périphérique est CUDA ; les logits sont "
                       "convertis en float32 avant d'être sauvegardés",
        "not_established": "le périphérique des évaluations de test n'est pas enregistré dans E1/E2/E4_test_summary.json (les "
                           "notebooks choisissent CUDA lorsqu'il est disponible) : l'autocast float16 est le chemin du code sur "
                           "GPU, pas un fait enregistré"},
    "e3_archived_logits": {
        "engine": "NumPy, à partir des logits de test archivés d'E1/E2 (float32)",
        "established": "E3 recalcule calibration, courbe risque-couverture et métriques sélectives à partir des seuls logits "
                       "archivés (E3_test_summary.json : source) ; aucun modèle n'est exécuté sur le test ; probabilités en float64",
        "inherits": "pytorch_test_eval (pour les logits eux-mêmes)"},
    "e4_attacks": {
        "engine": "PyTorch, poids float32",
        "established": "dans src/robustness.py au commit fef8ecc, fgsm et pgd utilisent amp=False par défaut et "
                       "evaluate_attacks évalue model(x_adv) sans autocast",
        "not_established": "le périphérique et les réglages TF32 ne sont pas enregistrés dans E4_test_summary.json"},
    "e6_strict_fp32": {
        "engine": "PyTorch, FP32 strict sur CUDA",
        "established": "environnement de E6_test_summary.json : précision fp32, Tesla T4, TF32 désactivé, algorithmes "
                       "déterministes (E6-amendment-1)"},
    "e5_onnx": {
        "engine": "ONNX Runtime CPU",
        "established": "E5_test_summary.json : plateforme colab-cpu avec verrou CPU vérifié, lot 1 ; graphe FP32 ou graphe "
                       "INT8 dynamique (MatMulInteger) ; les 24 changements de classe et 139 changements de statut comparent "
                       "uniquement ces deux graphes"},
    "onnx_file": {"engine": "fichier ONNX", "established": "taille en octets inscrite dans results/freeze.json (graph.bytes)"},
    "e5_benchmark": {
        "engine": "ONNX Runtime CPU, lot 1",
        "established": "src/edge.latency : seul session.run est chronométré (perf_counter_ns), les entrées étant préparées "
                       "avant la mesure"},
    "fedavg_counters": {
        "engine": "FedAvg simulé (src/federated.py)",
        "established": "communication_bytes = 2 × K × model_transfer_bytes par round, model_transfer_bytes = taille du "
                       "state_dict float32 (src/federated.state_bytes) ; 4 clients simulés séquentiellement sur un seul GPU "
                       "Colab ; ni réseau, ni surcoût de protocole, ni compression"},
    "scenario": {"engine": "définition du scénario", "established": "conséquence de la conception, pas une mesure"},
}

REASONS = {   # key: (English for the interface, French for the report)
    "one_seed": ("single seed (seed 0): no 3-seed aggregate exists for this variant",
                 "une seule graine (graine 0) : aucune moyenne sur trois graines n'existe pour cette variante"),
    "hist_only_e1e2": ("histogram approximation not saved for this evaluation (only the exact AUROC exists)",
                       "approximation par histogramme non enregistrée pour cette évaluation (seule l'AUROC exacte existe)"),
    "flat_calibration": ("clean test logits of M_FL-AT were not saved when E4_TEST was interrupted (06/12/2026) and were "
                         "not re-evaluated (E3_test_summary.json: unavailable); not reconstructed from E6",
                         "logits de test propres de M_FL-AT non sauvegardés lors de l'interruption d'E4_TEST (06/12/2026), "
                         "non réévalués (E3_test_summary.json : unavailable) ; non reconstruits depuis E6"),
    "e3_seed0": ("E3 calibrated seed 0 of each condition only", "E3 n'a calibré que la graine 0 de chaque condition"),
    "no_tau": ("not applicable: the threshold tau was frozen for M* only (E3) and is not propagated to this variant",
               "sans objet : le seuil τ a été gelé pour M* seulement (E3) et n'est pas propagé à cette variante"),
    "e3e5_seed0": ("E3 / E5 evaluated seed 0 only", "E3 et E5 n'ont évalué que la graine 0"),
    "cent_fgsm_only": ("E4 attacked E1-DEIT-s0 with FGSM only; no PGD-10 measure",
                       "E4 n'a attaqué E1-DEIT-s0 qu'avec FGSM ; aucune mesure PGD-10"),
    "not_attacked": ("not attacked in E4", "non attaqué dans E4"),
    "onnx_no_e4": ("not measured on the ONNX graphs; E4 results apply to the PyTorch models only (not transferred)",
                   "non mesuré sur les graphes ONNX ; les résultats E4 portent sur les modèles PyTorch seulement (non transférés)"),
    "e4_seed0": ("E4 attacked seed 0 only", "E4 n'a attaqué que la graine 0"),
    "not_explained": ("not explained in E6", "non expliqué dans E6"),
    "onnx_no_e6": ("not measured on the ONNX graphs; E6 results apply to the PyTorch models only (not transferred)",
                   "non mesuré sur les graphes ONNX ; les résultats E6 portent sur les modèles PyTorch seulement (non transférés)"),
    "e6_seed0": ("E6 explained seed 0 only", "E6 n'a expliqué que la graine 0"),
    "no_onnx": ("no ONNX export (E5 covers M*, E1-R18-s0 and E1-DEIT-s0)",
                "aucun export ONNX (E5 couvre M*, E1-R18-s0 et E1-DEIT-s0)"),
    "e5_seed0": ("E5 exported seed 0 only", "E5 n'a exporté que la graine 0"),
    "missing_input": ("required input file missing (review mode only)", "fichier d'entrée requis absent (mode revue seulement)"),
}


class Sources:
    """Reads JSON inputs; records the SHA-256 of the exact bytes read and checks line endings."""

    def __init__(self, results: Path, inputs: Path):
        self.results, self.inputs = results, inputs
        self.cache, self.used, self.eol_problems = {}, {}, []

    def path(self, rel: str) -> Path:
        return self.inputs / rel.split("/", 1)[1] if rel.startswith("inputs/") else self.results / rel

    def name(self, rel: str) -> str:
        return f"results/QR0/{rel}" if rel.startswith("inputs/") else f"results/{rel}"

    def exists(self, rel: str) -> bool:
        return self.path(rel).exists()

    def json(self, rel: str):
        if rel not in self.cache:
            raw = self.path(rel).read_bytes()
            if b"\r\n" in raw and not rel.startswith(BYTE_EXACT_DIRS):
                self.eol_problems.append(self.name(rel))
            self.cache[rel] = json.loads(raw)
            self.used[self.name(rel)] = hashlib.sha256(raw).hexdigest()
        return self.cache[rel]

    def get(self, rel: str, path: list):
        o = self.json(rel)
        if rel == "freeze.json":
            o = {e["run_id"]: e["items"] for e in o}
        for k in path:
            o = o[k]
        return o


def cell(dim, ind, var, scope, status, *, value=None, unit=None, src=None, n=None, model=None, computation=None,
         split=None, platform=None, note=None, reason_key=None, **extra):
    c = {"id": f"{dim}.{ind}.{var}.{scope}", "dimension": dim, "indicator": ind, "variant": var,
         "variant_label": VARIANTS[var]["label"], "scope": scope, "status": status}
    if status == "unavailable":
        assert value is None and reason_key in REASONS, c["id"]
        c["value"], c["reason_key"] = None, reason_key
        c["reason"], c["reason_fr"] = REASONS[reason_key]
    else:
        assert value is not None and computation in COMPUTATION and split is not None or dim == "efficiency" and ind == "onnx_size_mb", c["id"]
        c["value"] = value
        c["engine"] = COMPUTATION[computation]["engine"]
        c["computation"] = computation
    for k, v in (("unit", unit), ("source", src), ("n", n), ("model", model), ("split", split), ("platform", platform),
                 ("note", note)):
        if v is not None:
            c[k] = v
    c.update(extra)
    return c


def check_communication(S: Sources, comm_rel: str, prov_rel: str, problems: list) -> None:
    """Provenance manifest (mandatory) and arithmetic of the FedAvg counters of the 7 runs, from archived parameters."""
    ext = S.json(comm_rel)
    expected = [r for runs in COMM_RUNS.values() for r in runs]
    fz = {e["run_id"]: e["items"] for e in S.json("freeze.json")}
    if sorted(ext.get("runs", {})) != sorted(expected):
        problems.append(f"{COMM_FILE}: runs {sorted(ext.get('runs', {}))} instead of {sorted(expected)}")
        return
    if not S.exists(prov_rel):
        problems.append(f"missing input {S.name(prov_rel)}")
    else:
        prov = S.json(prov_rel)
        ids = [r.get("run_id") for r in prov.get("runs", [])]
        if prov.get("extract_file") != S.name(comm_rel) or prov.get("extract_sha256") != S.used[S.name(comm_rel)]:
            problems.append(f"{PROV_FILE}: declared extract file or SHA-256 differs from {S.name(comm_rel)}")
        if prov.get("freeze_sha256") != FREEZE_SHA256:
            problems.append(f"{PROV_FILE}: not linked to the published freeze")
        if sorted(ids) != sorted(expected) or len(ids) != len(set(ids)):
            problems.append(f"{PROV_FILE}: runs {ids} instead of the 7 expected runs")
        for r in prov.get("runs", []):
            if not str(r.get("verification_status", "")).startswith("verified") or len(str(r.get("original_sha256", ""))) != 64:
                problems.append(f"{PROV_FILE}: {r.get('run_id')} is not a verified original")
            if r.get("run_id") in ext["runs"] and r.get("experiment") != ext["runs"][r["run_id"]].get("experiment"):
                problems.append(f"{PROV_FILE}: experiment of {r.get('run_id')} differs from the extract")
    parts = S.get("phase1_data_summary.json", ["partitions"])
    for rid in expected:
        e, f = ext["runs"][rid], fz[rid]
        cfg, rounds, per = e["config"], e["rounds_completed"], e["communication_bytes_per_round"]
        clients, transfer = e["clients_per_round"], e["model_transfer_bytes"]
        k = parts[cfg["scheme"]]["k"] if cfg.get("scheme") in parts else None
        bad = []
        if e.get("run_id") != rid:
            bad.append("run_id")
        if not (rounds == cfg["rounds"] == len(per) == len(clients)):
            bad.append("number of rounds")
        if k is None or cfg.get("k") != k or any(c != k for c in clients):
            bad.append("clients per round")
        if any(b != 2 * c * transfer for b, c in zip(per, clients)):
            bad.append("2 x K x model_transfer_bytes per round")
        if sum(per) != e["communication_bytes_total"]:
            bad.append("sum of the rounds")
        if (cfg["model"], cfg["seed"], cfg["lr"]) != (f["model"], f["seed"], f["lr"]):
            bad.append("model, seed or lr differ from the freeze")
        if e.get("partition_sha256") != f.get("partition_sha256") or e.get("frozen_checkpoint_sha256") != f["checkpoint_sha256"]:
            bad.append("partition or checkpoint differ from the freeze")
        if e.get("experiment") != f["experiment"] or e.get("dataset_md5") != f["dataset_md5"]:
            bad.append("experiment or dataset differ from the freeze")
        if bad:
            problems.append(f"{COMM_FILE} {rid}: inconsistent " + ", ".join(bad))


def check_stability_inputs(S: Sources, d: dict, problems: list) -> None:
    """The derived E5 counts must declare exactly the expected sources, each once, with the hashes of the public files
    read here; the declared hashes of the private logits must equal those of their public manifests. No NPZ is read."""
    fz = {e["run_id"]: e["items"] for e in S.json("freeze.json")}
    expected = {("freeze", None), ("e5_summary", None)} | {(role, rid) for rid in E5_PAIR for role in ("public_manifest", "private_logits")}
    keys = [(i.get("role"), i.get("run_id")) for i in d.get("inputs", [])]
    if sorted(keys, key=str) != sorted(expected, key=str) or len(keys) != len(set(keys)):
        problems.append(f"{STAB_FILE}: declared inputs {keys} instead of {sorted(expected, key=str)}")
        return
    for i in d["inputs"]:
        role, rid = i["role"], i.get("run_id")
        if role == "private_logits":
            man = S.get(f"E5_test/{rid}/manifest.json", [])
            if i["sha256"] != man["logits_sha256"] or i.get("members_read") != ["logits"]:
                problems.append(f"{STAB_FILE}: logits of {rid} differ from results/E5_test/{rid}/manifest.json")
            continue
        rel = {"freeze": "freeze.json", "e5_summary": "E5_test_summary.json"}.get(role, f"E5_test/{rid}/manifest.json")
        if i["file"] != f"results/{rel}":
            problems.append(f"{STAB_FILE}: {role} {rid} declares {i['file']}")
        S.json(rel)
        if S.used[S.name(rel)] != i["sha256"]:
            problems.append(f"{STAB_FILE} was derived from another version of {i['file']}")
    tau = fz[f"E3-{fz[E5_PAIR[1]]['source_run']}"]["tau"]
    r = d["rule"]
    if (r["tau"], r["threshold_bin"], r["bins"]) != (tau["tau"], tau["threshold_bin"], tau["bins"]) \
            or r["T_fp32"] != fz[E5_PAIR[0]]["T_fp32"] or r["T_int8"] != fz[E5_PAIR[1]]["T_int8"]:
        problems.append(f"{STAB_FILE}: threshold or temperatures differ from the freeze")


def build(S: Sources) -> tuple[dict, list[str]]:
    cells, problems = [], []
    fz = lambda rid, *p: S.get("freeze.json", [rid, *p])  # noqa: E731
    src = lambda rel, path: {"file": S.name(rel), "field": ".".join(map(str, path))}  # noqa: E731
    # Reference size of the test split: the dataset summary of phase 1, independent of the evaluation summaries.
    # Each cell then reports the n recorded by its own source, which must equal this reference.
    n_test = S.get("phase1_data_summary.json", ["dataset", "n_samples", "test"])
    tsplit = lambda n: f"test ({n:,} images)"  # noqa: E731
    test_split = tsplit(n_test)
    n_ok = lambda n, where: n == n_test or problems.append(f"{where}: n = {n} in the source, test split has {n_test}")  # noqa: E731
    n_train = S.get("phase1_data_summary.json", ["dataset", "n_samples", "train"])
    k_clients = S.get("phase1_data_summary.json", ["partitions", "DIR05", "k"])
    train_split = f"train ({n_train:,} images, {k_clients} simulated clients)"
    na = lambda dim, ind, v, scope, key: cell(dim, ind, v, scope, "unavailable", reason_key=key)  # noqa: E731

    def arch(dim, ind, var, scope, rel, path, unit, **kw):
        return cell(dim, ind, var, scope, "archived", value=S.get(rel, path), unit=unit, src=src(rel, path), **kw)

    def agg(dim, ind, var, rel, path, unit, **kw):
        a = S.get(rel, path)
        return cell(dim, ind, var, "mean_3_seeds", "archived", value=a["mean"], unit=unit, std=a["std"], values=a["values"],
                    src=src(rel, path + ["mean"]) | {"std_field": ".".join(path + ["std"]), "values_field": ".".join(path + ["values"])},
                    n_seeds=len(a["values"]), **kw)

    # ------------------------------------------------------------------ performance
    agg_runs = {"CENT": ("E1_test_summary.json", S.get("E2_test_summary.json", ["cent_from_frozen_E1"])),
                "IID": ("E2_test_summary.json", ["E2-IID-s0", "E2-IID-s1", "E2-IID-s2"]),
                "DIR05": ("E2_test_summary.json", ["E2-DIR05-s0", "E2-DIR05-s1", "E2-DIR05-s2"])}
    perf_src = {"CENT": ("E1_test_summary.json", ["per_run", "E1-DEIT-s0"]), "IID": ("E2_test_summary.json", ["per_run", "E2-IID-s0"]),
                "DIR05": ("E2_test_summary.json", ["per_run", "E2-DIR05-s0"]), "FLAT": ("E4_test_summary.json", ["m_fl_at_clean"]),
                "INT8": ("E5_test_summary.json", ["per_variant", "E5-E2-DIR05-s0-dynamic", "metrics"]),
                "FP32ONNX": ("E5_test_summary.json", ["per_variant", "E5-E2-DIR05-s0-fp32", "metrics"])}
    for ind, key in (("accuracy", "accuracy"), ("macro_f1", "macro_f1"), ("auroc_macro_exact", "auroc_macro")):
        for v in ORDER:
            rel, p = perf_src[v]
            onnx = v in ("INT8", "FP32ONNX")
            note = None
            if v == "FLAT":
                note = "value logged in test_log.csv with 6 decimals (interrupted E4_TEST run, not repeated)"
                if ind == "auroc_macro_exact":
                    note += "; exact AUROC (same column as the exact per-run AUROC of E1/E2)"
            if onnx and ind == "auroc_macro_exact":
                note = "exact macro AUROC (scikit-learn), E5"
            if v == "FLAT":            # clean metrics of M_FL-AT come from test_log.csv, which records no n
                n_kw = {"n_note": "n not recorded in the source (E4_test_summary.json m_fl_at_clean, from test_log.csv)"}
                split = "test (whole split per the E4 protocol; n not recorded in the source)"
            else:
                n_src = S.get(rel, p + ["n"])
                n_ok(n_src, f"{S.name(rel)} {'.'.join(p)}.n")
                n_kw, split = {"n": n_src, "n_source": src(rel, p + ["n"])}, tsplit(n_src)
            cells.append(arch("performance", ind, v, "seed_0", rel, p + [key], "fraction", model=VARIANTS[v]["seed0"],
                              computation="e5_onnx" if onnx else "pytorch_test_eval", split=split,
                              platform="Colab CPU" if onnx else "Colab", note=note, **n_kw))
            if VARIANTS[v]["agg"]:
                arel, aruns = agg_runs[v]
                ns = [S.get(arel, ["per_run", r, "n"]) for r in aruns]
                for r, n_r in zip(aruns, ns):
                    n_ok(n_r, f"{S.name(arel)} per_run.{r}.n")
                cells.append(agg("performance", ind, v, "E2_test_summary.json", ["aggregates", VARIANTS[v]["agg"], key], "fraction",
                                 n=ns[0], n_per_seed=ns, n_source={"file": S.name(arel), "fields": [f"per_run.{r}.n" for r in aruns]},
                                 computation="pytorch_test_eval", split=tsplit(ns[0]), note="mean and sample std over seeds 0-2"))
            else:
                cells.append(na("performance", ind, v, "mean_3_seeds", "one_seed"))
        if ind == "auroc_macro_exact":
            for v in ORDER:
                if v in ("CENT", "IID", "DIR05"):
                    rel, p = perf_src[v]
                    cells.append(arch("performance", "auroc_macro_hist", v, "seed_0", rel, p + ["auroc_macro_hist"], "fraction",
                                      n=S.get(rel, p + ["n"]), n_source=src(rel, p + ["n"]), model=VARIANTS[v]["seed0"],
                                      computation="pytorch_test_eval", split=tsplit(S.get(rel, p + ["n"])),
                                      hist_max_error=S.get(rel, p + ["auroc_hist_max_error"]),
                                      note="histogram approximation of the macro AUROC (sufficient statistics); not the exact value"))
                else:
                    cells.append(na("performance", "auroc_macro_hist", v, "seed_0", "hist_only_e1e2"))

    # ------------------------------------------------------------------ decentralisation (simulated, train split)
    comm_runs = COMM_RUNS
    comm_rel, prov_rel = f"inputs/{COMM_FILE}", f"inputs/{PROV_FILE}"
    if S.exists(comm_rel):
        check_communication(S, comm_rel, prov_rel, problems)
    sim = "simulated federation (4 clients on one Colab GPU, sequential); no network traffic, no protocol overhead, no privacy guarantee"
    for v in ORDER:
        if v == "CENT":
            for scope in ("seed_0", "mean_3_seeds"):
                cells.append(cell("decentralisation", "images_transferred", v, scope, "structural", value=n_train, unit="images",
                                  src={"file": "results/phase1_data_summary.json", "field": "dataset.n_samples.train",
                                       "formula": "hypothesis: the 4 clients send all their training images to one server"},
                                  computation="scenario", split=train_split, direction="clients -> server",
                                  note="raw-image equivalent of the training set, not a measurement; validation images (10,004) not counted"))
                cells.append(cell("decentralisation", "weights_communicated_bytes", v, scope, "structural", value=0, unit="bytes",
                                  src={"formula": "no model is exchanged in the centralised scenario (definition)"},
                                  computation="scenario", split=train_split, direction="none",
                                  note="0 by definition of the scenario, not a missing measure"))
        elif v in comm_runs:
            for scope, runs in (("seed_0", comm_runs[v][:1]), ("mean_3_seeds", comm_runs[v])):
                if scope == "mean_3_seeds" and len(runs) == 1:
                    cells += [na("decentralisation", "images_transferred", v, scope, "one_seed"),
                              na("decentralisation", "weights_communicated_bytes", v, scope, "one_seed")]
                    continue
                cells.append(cell("decentralisation", "images_transferred", v, scope, "structural", value=0, unit="images",
                                  src={"file": "src/federated.py (run_fedavg)", "formula": "clients send only model weights; raw images never leave a client"},
                                  computation="scenario", split=train_split, direction="none",
                                  note="0 by design of FedAvg, not a missing measure; " + sim))
                if not S.exists(comm_rel):
                    problems.append(f"missing input {S.name(comm_rel)}")
                    cells.append(na("decentralisation", "weights_communicated_bytes", v, scope, "missing_input"))
                    continue
                tot = [S.get(comm_rel, ["runs", r, "communication_bytes_total"]) for r in runs]
                per = S.get(comm_rel, ["runs", runs[0], "model_transfer_bytes"])
                rounds = S.get(comm_rel, ["runs", runs[0], "rounds_completed"])
                kw = dict(unit="bytes", computation="fedavg_counters", split=train_split, provenance=S.name(prov_rel),
                          direction="per round, each client downloads the global model and uploads its update (2 directions)",
                          model_transfer_bytes=per, rounds=rounds, clients=k_clients, per_direction_bytes=tot[0] / 2,
                          note="float32 state_dict incl. buffers, no compression; " + sim)
                if len(runs) == 1:
                    cells.append(cell("decentralisation", "weights_communicated_bytes", v, scope, "archived", value=tot[0],
                                      src=src(comm_rel, ["runs", runs[0], "communication_bytes_total"])
                                      | {"formula": "sum over rounds of 2 x K x model_transfer_bytes"}, model=runs[0], **kw))
                else:
                    cells.append(cell("decentralisation", "weights_communicated_bytes", v, scope, "computed", value=statistics.fmean(tot),
                                      values=tot, src={"file": S.name(comm_rel), "fields": [f"runs.{r}.communication_bytes_total" for r in runs],
                                                       "formula": "mean over seeds 0-2"}, **kw))
        else:   # INT8 and FP32ONNX: conversions of M* after training, no extra client-server exchange
            for ind, unit in (("images_transferred", "images"), ("weights_communicated_bytes", "bytes")):
                ref = next(c for c in cells if c["id"] == f"decentralisation.{ind}.DIR05.seed_0")
                if ref["status"] == "unavailable":
                    cells.append(na("decentralisation", ind, v, "seed_0", "missing_input"))
                else:
                    cells.append(cell("decentralisation", ind, v, "seed_0", "inherited", value=ref["value"], unit=unit,
                                      src={"cell": ref["id"]}, computation=ref["computation"], split=train_split,
                                      direction=ref.get("direction"),
                                      note="cost of training the FP32 source model M*; ONNX export and quantisation happen after "
                                           "training and add no client-server exchange"))
            cells += [na("decentralisation", "images_transferred", v, "mean_3_seeds", "one_seed"),
                      na("decentralisation", "weights_communicated_bytes", v, "mean_3_seeds", "one_seed")]

    # ------------------------------------------------------------------ reliability (after temperature scaling)
    e3 = {"CENT": "E3-E1-DEIT-s0", "IID": "E3-E2-IID-s0", "DIR05": "E3-E2-DIR05-s0"}
    e5 = {"INT8": ("E5-E2-DIR05-s0-dynamic", "calibration_T_int8", "selective_T_int8", "T_int8"),
          "FP32ONNX": ("E5-E2-DIR05-s0-fp32", "calibration_T_fp32", "selective_T_fp32", "T_fp32")}
    tau_v = fz("E3-E2-DIR05-s0", "tau", "tau")
    for v in ORDER:
        for ind, key in (("ece_after_ts", "ece"), ("nll_after_ts", "nll"), ("aurc_after_ts", "aurc")):
            unit = "nats" if key == "nll" else "fraction"
            if v in e3:
                p = ["per_variant", e3[v], "T"] + (["risk_coverage", "aurc"] if key == "aurc" else [key])
                n_src = S.get("E3_test_summary.json", ["per_variant", e3[v], "T", "n"])
                n_ok(n_src, f"results/E3_test_summary.json per_variant.{e3[v]}.T.n")
                cells.append(arch("reliability", ind, v, "seed_0", "E3_test_summary.json", p, unit, n=n_src,
                                  n_source=src("E3_test_summary.json", ["per_variant", e3[v], "T", "n"]), model=VARIANTS[v]["seed0"],
                                  computation="e3_archived_logits", split=tsplit(n_src), T=fz(e3[v], "T"),
                                  note="T fitted on validation (E3); ECE with 15 bins" if key == "ece" else "T fitted on validation (E3)"))
            elif v in e5:
                rid, ck, _, tk = e5[v]
                p = ["per_variant", rid, "metrics", ck] + (["risk_coverage", "aurc"] if key == "aurc" else [key])
                n_src = S.get("E5_test_summary.json", ["per_variant", rid, "metrics", ck, "n"])
                n_ok(n_src, f"results/E5_test_summary.json per_variant.{rid}.metrics.{ck}.n")
                cells.append(arch("reliability", ind, v, "seed_0", "E5_test_summary.json", p, unit, n=n_src,
                                  n_source=src("E5_test_summary.json", ["per_variant", rid, "metrics", ck, "n"]), model=rid,
                                  computation="e5_onnx", split=tsplit(n_src), platform="Colab CPU", T=fz(rid, tk)))
            else:
                cells.append(na("reliability", ind, v, "seed_0", "flat_calibration"))
            cells.append(na("reliability", ind, v, "mean_3_seeds", "e3_seed0" if v in e3 else "one_seed"))
        for ind, key in (("coverage_at_tau", "coverage"), ("accuracy_accepted_at_tau", "accuracy_accepted"),
                         ("n_accepted_at_tau", "n_accepted"), ("errors_accepted_at_tau", "errors_accepted")):
            unit = "fraction" if key in ("coverage", "accuracy_accepted") else "images"
            denom = "accepted images" if key in ("accuracy_accepted", "errors_accepted") else "test images"
            sel_n = {"DIR05": ("E3_test_summary.json", ["per_variant", "E3-E2-DIR05-s0", "T", "n"]),
                     "INT8": ("E5_test_summary.json", ["per_variant", "E5-E2-DIR05-s0-dynamic", "metrics", "calibration_T_int8", "n"]),
                     "FP32ONNX": ("E5_test_summary.json", ["per_variant", "E5-E2-DIR05-s0-fp32", "metrics", "calibration_T_fp32", "n"])}
            if v in sel_n:
                n_src = S.get(*sel_n[v])
                n_ok(n_src, f"{S.name(sel_n[v][0])} {'.'.join(sel_n[v][1])}")
                n_kw = {"n": n_src, "n_source": src(*sel_n[v])}
            if v == "DIR05":
                base = ["per_variant", "E3-E2-DIR05-s0", "T", "selective"]
                if key == "errors_accepted":
                    nacc = S.get("E3_test_summary.json", base + ["n_accepted"])
                    x = nacc * S.get("E3_test_summary.json", base + ["error_accepted"])
                    if abs(x - round(x)) > 1e-6:
                        problems.append(f"E3 accepted errors are not an integer ({x})")
                    cells.append(cell("reliability", ind, v, "seed_0", "computed", value=int(round(x)), unit=unit,
                                      src={"file": "results/E3_test_summary.json", "field": ".".join(base) + ".{n_accepted, error_accepted}",
                                           "formula": "round(n_accepted x error_accepted), integrality checked"},
                                      denominator=denom, model="E2-DIR05-s0", computation="e3_archived_logits",
                                      split=tsplit(n_kw["n"]), tau=tau_v, **n_kw))
                else:
                    cells.append(arch("reliability", ind, v, "seed_0", "E3_test_summary.json", base + [key], unit,
                                      model="E2-DIR05-s0", computation="e3_archived_logits", split=tsplit(n_kw["n"]), tau=tau_v,
                                      denominator=denom, **n_kw))
            elif v in e5:
                rid, _, sk, _ = e5[v]
                cells.append(arch("reliability", ind, v, "seed_0", "E5_test_summary.json", ["per_variant", rid, sk, key], unit,
                                  model=rid, computation="e5_onnx", split=tsplit(n_kw["n"]), platform="Colab CPU", tau=tau_v,
                                  denominator=denom, **n_kw))
            else:
                cells.append(na("reliability", ind, v, "seed_0", "no_tau"))
            cells.append(na("reliability", ind, v, "mean_3_seeds",
                            "no_tau" if v in ("CENT", "IID", "FLAT") else "e3e5_seed0" if v == "DIR05" else "one_seed"))

    # ------------------------------------------------------------------ robustness (PGD-10, 1 restart, whole test split)
    e4 = {"DIR05": "E4-ATK-E2-DIR05-s0", "FLAT": "E4-ATK-E4-FLAT-DIR05-s0"}
    rob = {"CENT": "cent_fgsm_only", "IID": "not_attacked", "INT8": "onnx_no_e4", "FP32ONNX": "onnx_no_e4"}
    for v in ORDER:
        for eps in (2, 4):
            ind = f"pgd10_accuracy_eps{eps}"
            if v in e4:
                p = ["attacks", e4[v], f"pgd10x1_eps{eps}"]
                spec = S.get("E4_test_summary.json", p + ["spec"])
                n = S.get("E4_test_summary.json", p + ["n"])
                n_ok(n, f"results/E4_test_summary.json {'.'.join(p)}.n")
                cells.append(arch("robustness", ind, v, "seed_0", "E4_test_summary.json", p + ["accuracy"], "fraction", n=n,
                                  n_source=src("E4_test_summary.json", p + ["n"]),
                                  model=e4[v], computation="e4_attacks", split=f"test ({n:,} images, white-box attack)",
                                  platform="Colab", attack={"method": "PGD", "steps": spec["steps"], "restarts": spec["restarts"],
                                                            "eps": f"{spec['eps_255']}/255", "norm": "Linf"}))
            else:
                cells.append(na("robustness", ind, v, "seed_0", rob[v]))
            cells.append(na("robustness", ind, v, "mean_3_seeds", "e4_seed0" if v in ("CENT", "IID", "DIR05") else "one_seed"))

    # ------------------------------------------------------------------ interpretability (E6)
    e6 = {"CENT": "E6-E1-DEIT-s0", "DIR05": "E6-E2-DIR05-s0", "FLAT": "E6-E4-FLAT-DIR05-s0"}
    interp = {"IID": "not_explained", "INT8": "onnx_no_e6", "FP32ONNX": "onnx_no_e6"}
    rows = (("deletion_guided_drop_25", ["deletion", "25", "guided_drop"], "probability drop"),
            ("deletion_random_drop_25", ["deletion", "25", "random_drop"], "probability drop"),
            ("deletion_paired_guided_minus_random_25", ["deletion", "25", "paired_guided_minus_random"], "probability drop"),
            ("sanity_spearman_signed", ["sanity", "spearman_native"], "Spearman rho"),
            ("sanity_spearman_abs_mean", ["sanity", "abs_spearman_native"], "|Spearman rho|"))
    for v in ORDER:
        for ind, p, unit in rows:
            if v in e6:
                rel = f"E6/{e6[v]}/result.json"
                d = S.get(rel, p)
                extra = {"ci95": d["ci95"], "n": d["n"]}
                expected_n = S.get(rel, ["sanity", "n_used"]) if ind.startswith("sanity") else S.get(rel, ["n_images"])
                if d["n"] != expected_n:
                    problems.append(f"{S.name(rel)} {'.'.join(p)}.n = {d['n']}, expected {expected_n}")
                if ind.startswith("sanity"):
                    pairs, used = S.get(rel, ["sanity", "n"]), S.get(rel, ["sanity", "n_used"])
                    extra |= {"n_used": used, "n_pairs": pairs, "median": d.get("median"), "status_H6b": S.get(rel, ["H6b_status"]),
                              "split": f"test ({pairs} sanity-check pairs, {used} usable)",
                              "note": "native rollout grid, trained vs weight-randomised model; signed rho and mean |rho| are distinct statistics"}
                else:
                    extra |= {"split": f"test (E6 sample, {S.get(rel, ['n_images'])} images)",
                              "note": "drop of softmax(z/T)[predicted class]; 25 % of the pixels deleted, filled with the image mean colour"}
                    if "paired" in ind:
                        extra["H6a_supported"] = S.get(rel, ["H6a_supported"])
                        extra["sign"] = ("negative: attention-guided deletion lowers the probability less than random deletion"
                                         if d["mean"] < 0 else "positive: guided deletion lowers the probability more than random deletion")
                cells.append(cell("interpretability", ind, v, "seed_0", "archived", value=d["mean"], unit=unit, src=src(rel, p + ["mean"]),
                                  model=e6[v], computation="e6_strict_fp32", method=S.get(rel, ["method"]), **extra))
            else:
                cells.append(na("interpretability", ind, v, "seed_0", interp[v]))
            cells.append(na("interpretability", ind, v, "mean_3_seeds", "e6_seed0" if v in ("CENT", "IID", "DIR05") else "one_seed"))

    # ------------------------------------------------------------------ efficiency (ONNX size, CPU latency batch 1)
    onnx = {"CENT": "E5-E1-DEIT-s0-fp32", "DIR05": "E5-E2-DIR05-s0-fp32", "INT8": "E5-E2-DIR05-s0-dynamic", "FP32ONNX": "E5-E2-DIR05-s0-fp32"}
    sessions = {"local-pc_session2": "local PC, session 2 (descriptive reference, designated after the measurements)",
                "local-pc_session1": "local PC, session 1 (sensitivity analysis)", "colab-cpu": "Colab CPU (CPU lock checked), reported separately"}
    bench_files = {s: f"E5_benchmark/{s}/E5_latency_{'colab-cpu' if s == 'colab-cpu' else 'local-pc'}.json" for s in sessions}
    n_bench = len(fz("E5-decision", "bench_indices"))
    bench_split = f"validation ({n_bench} fixed images, freeze.json E5-decision.bench_indices)"
    for v in ORDER:
        if v in onnx:
            rid = onnx[v]
            b = fz(rid, "graph", "bytes")
            cells.append(cell("efficiency", "onnx_size_mb", v, "seed_0", "computed", value=b / 1e6, unit="MB (10^6 bytes)", bytes=b,
                              src={"file": "results/freeze.json", "field": f"{rid}.graph.bytes", "formula": "bytes / 10^6"},
                              model=rid, computation="onnx_file",
                              note="ONNX FP32 export of the same checkpoint" if v in ("CENT", "DIR05") else None))
            lat = {}
            for s, desc in sessions.items():
                for th in ("0", "1"):
                    d = S.get(bench_files[s], ["latency", rid, th])
                    lat[f"{s}.threads_{th}"] = {"p50_ms": d["p50_ms"], "p95_ms": d["p95_ms"], "mean_ms": d["mean_ms"], "warmup": d["warmup"],
                                                 "runs": d["runs"], "threads": "automatic (ONNX Runtime default)" if th == "0" else "1",
                                                 "source": {"file": S.name(bench_files[s]), "field": f"latency.{rid}.{th}.p50_ms"},
                                                 "platform": desc}
            ref = lat["local-pc_session2.threads_0"]
            cells.append(cell("efficiency", "latency_p50_ms_local", v, "seed_0", "archived", value=ref["p50_ms"], unit="ms",
                              src=ref["source"], model=rid, computation="e5_benchmark", split=bench_split,
                              platform=sessions["local-pc_session2"], warmup=ref["warmup"], runs=ref["runs"],
                              threads="automatic (ONNX Runtime default)", sessions=lat,
                              note="median of the ONNX inference time (session.run) only, batch 1; excludes decoding, conversion, "
                                   "calibration, interface and explanation; no causal reading of CPU differences (e.g. VNNI)"))
        else:
            cells += [na("efficiency", "onnx_size_mb", v, "seed_0", "no_onnx"), na("efficiency", "latency_p50_ms_local", v, "seed_0", "no_onnx")]
        for ind in ("onnx_size_mb", "latency_p50_ms_local"):
            cells.append(na("efficiency", ind, v, "mean_3_seeds", "e5_seed0" if v in ("CENT", "IID", "DIR05") else "one_seed"))

    # ------------------------------------------------------------------ E5 decision stability (aggregated input, D7-11)
    stab_rel = f"inputs/{STAB_FILE}"
    stability = None
    if S.exists(stab_rel):
        d = S.json(stab_rel)
        stability = {k: d[k] for k in ("n", "class_changes", "class_agreement", "status_changes", "accepted_to_flagged",
                                       "flagged_to_accepted", "status_changes_with_class_change", "net_change_accepted",
                                       "n_accepted", "rule", "not_computed")}
        stability["source"] = S.name(stab_rel)
        stability["comparison"] = "E5 ONNX FP32 vs ONNX INT8 dynamic graphs of M*, same test images, frozen tau and temperatures"
        stability["declared_inputs"] = d["inputs"]
        check_stability_inputs(S, d, problems)
    else:
        problems.append(f"missing input {S.name(stab_rel)}")

    # ------------------------------------------------------------------ consistency checks (values are read, not imposed)
    by = {c["id"]: c for c in cells}
    sel = lambda v, ind: by[f"reliability.{ind}.{v}.seed_0"]["value"]  # noqa: E731
    checks = {"selective_rows": [{"source": label, "n": n_test, "n_accepted": sel(v, "n_accepted_at_tau"),
                                  "errors_accepted": sel(v, "errors_accepted_at_tau")}
                                 for label, v in (("E3 · logits PyTorch archivés de M*", "DIR05"), ("E5 · M* ONNX FP32", "FP32ONNX"),
                                                  ("E5 · M* ONNX INT8 dynamique", "INT8"))]}
    for v in ("DIR05", "INT8", "FP32ONNX"):
        nacc, err = sel(v, "n_accepted_at_tau"), sel(v, "errors_accepted_at_tau")
        if abs(sel(v, "coverage_at_tau") - nacc / n_test) > 1e-12 or abs(sel(v, "accuracy_accepted_at_tau") - (1 - err / nacc)) > 1e-12:
            problems.append(f"selective denominators inconsistent for {v}")
    for c in cells:
        if "n_source" in c and "field" in c["n_source"]:
            f = c["n_source"]["file"][len("results/"):]
            if S.get(f, c["n_source"]["field"].split(".")) != c["n"]:
                problems.append(f"{c['id']}: reported n differs from its source")
    agreement = S.get("E5_test_summary.json", ["paired", "E5-E2-DIR05-s0-dynamic", "paired", "agreement", "point"])
    x = (1 - agreement) * n_test
    checks["class_changes_from_E5_agreement"] = int(round(x))
    if abs(x - round(x)) > 1e-6:
        problems.append("E5 agreement does not give an integer number of class changes")
    bench_shas = {S.get(f, ["bench_indices_sha256"]) for f in bench_files.values()}
    checks["bench_indices_sha256_same_in_3_sessions"] = len(bench_shas) == 1
    if len(bench_shas) != 1:
        problems.append("the three benchmark sessions do not use the same validation images")
    if stability:
        s = stability
        a2f, f2a, sw = s["accepted_to_flagged"]["value"], s["flagged_to_accepted"]["value"], s["status_changes"]["value"]
        checks |= {
            "derived_n_equals_n_test": s["n"] == n_test,
            "derived_n_accepted_equal_E5_json": s["n_accepted"]["fp32"] == sel("FP32ONNX", "n_accepted_at_tau")
                                                and s["n_accepted"]["int8"] == sel("INT8", "n_accepted_at_tau"),
            "derived_class_changes_equal_E5_agreement": s["class_changes"]["value"] == checks["class_changes_from_E5_agreement"],
            "derived_transitions_add_up": a2f + f2a == sw,
            "derived_net_change_equals_accepted_difference": f2a - a2f == s["n_accepted"]["int8"] - s["n_accepted"]["fp32"]
                                                            == s["net_change_accepted"]["value"],
            "derived_status_changes_without_class_change": s["status_changes_with_class_change"]["value"] == 0,
        }
        problems += [f"check failed: {k}" for k, v in checks.items() if v is False]
    freeze_raw_sha = S.used.get("results/freeze.json")
    if freeze_raw_sha != FREEZE_SHA256 or len(S.json("freeze.json")) != FREEZE_ENTRIES:
        problems.append("results/freeze.json differs from the published freeze (no line-ending normalisation is applied)")
    problems += [f"{f}: CRLF line endings in a path that Git stores with LF (use a clean clone)" for f in S.eol_problems]

    scopes = {
        "test_metrics": f"test split, {n_test:,} images (performance, reliability, PGD robustness)",
        "e6_deletion": "test split, E6 sample of {} images".format(S.get("E6/E6-E2-DIR05-s0/result.json", ["n_images"])),
        "e6_sanity": "test split, {} sanity-check pairs per variant (number of usable pairs given in each cell)".format(
            S.get("E6/E6-E2-DIR05-s0/result.json", ["sanity", "n"])),
        "latency": f"{n_bench} validation images, ONNX inference only (session.run), batch 1, "
                   f"{ref['warmup']} warm-up runs and {ref['runs']} timed runs, automatic threads; local session 2 is the reference "
                   "designated after the measurements, session 1 is a sensitivity analysis, Colab CPU is reported separately",
        "decentralisation": f"train split, {n_train:,} images, {k_clients} simulated clients; volumes are counters of the simulation",
    }
    table = {
        "run_id": "QR0-table",
        "generator": "scripts/build_qr0.py",
        "protocol": "docs/PROTOCOLE_EXPERIMENTAL.md §6; decisions D7-10 to D7-13",
        "rules": {"statuses": {"archived": "value read from a JSON field", "computed": "formula over archived values (given in source)",
                               "structural": "follows from the design of the scenario, not a measurement",
                               "inherited": "same value as a cited cell, with the reason", "unavailable": "no justified value; value is null and a reason is given"},
                  "units": {"fraction": "0-1", "MB": "10^6 bytes", "ms": "milliseconds", "nats": "natural-log NLL", "bytes": "bytes"},
                  "M_star": "E2-DIR05-s0", "scopes": {"seed_0": "seed 0 run (reference checkpoint)", "mean_3_seeds": "mean over seeds 0-2 (E2 test aggregates)"},
                  "precision": "full precision kept in this JSON; the Markdown table rounds for reading only",
                  "hashes": "SHA-256 of the exact bytes read (clean clone); results/E5_benchmark is archived byte for byte"},
        "data_scopes": scopes,
        "computation_provenance": COMPUTATION,
        "computation_provenance_fr": COMPUTATION_FR,
        "variants": VARIANTS,
        "cells": cells,
        "decision_stability_E5": stability,
        "checks": checks,
        "inputs": dict(sorted(S.used.items())),
    }
    return table, problems


# ---------------------------------------------------------------------- Markdown (French)
LABELS = {"accuracy": "Accuracy", "macro_f1": "Macro-F1", "auroc_macro_exact": "AUROC macro exacte",
          "auroc_macro_hist": "AUROC macro (approximation par histogramme)", "images_transferred": "Images transférées",
          "weights_communicated_bytes": "Poids communiqués", "ece_after_ts": "ECE après TS", "nll_after_ts": "NLL après TS",
          "aurc_after_ts": "AURC après TS", "coverage_at_tau": "Couverture à τ", "accuracy_accepted_at_tau": "Accuracy sélective à τ",
          "n_accepted_at_tau": "Images acceptées à τ", "errors_accepted_at_tau": "Erreurs parmi les acceptées",
          "pgd10_accuracy_eps2": "Accuracy PGD-10, ε = 2/255", "pgd10_accuracy_eps4": "Accuracy PGD-10, ε = 4/255",
          "deletion_guided_drop_25": "Baisse guidée à 25 %", "deletion_random_drop_25": "Baisse aléatoire à 25 %",
          "deletion_paired_guided_minus_random_25": "Différence appariée (guidée − aléatoire)",
          "sanity_spearman_signed": "Spearman signé (contrôle par randomisation)",
          "sanity_spearman_abs_mean": "Moyenne des valeurs absolues de Spearman",
          "onnx_size_mb": "Taille du fichier ONNX", "latency_p50_ms_local": "Latence médiane, PC local, session 2"}
DIMS = {
    "performance": ("Performance", "Test, 7 180 images. AUROC exacte (scikit-learn) distinguée de l'approximation par histogramme."),
    "decentralisation": ("Décentralisation", "Entraînement simulé : 89 996 images d'entraînement réparties entre 4 clients simulés "
                         "sur un seul GPU Colab. Poids : à chaque round, chaque client télécharge le modèle global puis envoie sa "
                         "mise à jour (2 sens) ; volume = 10 rounds × 4 clients × 2 sens × taille d'un transfert (state_dict float32, "
                         "22 104 636 octets). Aucun trafic réseau réel n'est mesuré et aucune garantie de confidentialité n'est "
                         "démontrée. E2-CENT : équivalent de transfert des images d'entraînement (hypothèse, pas une mesure)."),
    "reliability": ("Fiabilité", "Test, 7 180 images ; températures ajustées sur la validation. Le seuil τ = 0,9968 n'est appliqué "
                    "qu'à M* et à ses deux graphes ONNX."),
    "robustness": ("Robustesse", "Test, 7 180 images ; PGD-10, 1 redémarrage, norme L∞, attaque en boîte blanche sur les modèles "
                   "PyTorch. Non transféré aux graphes ONNX."),
    "interpretability": ("Interprétabilité", "Test de suppression E6 sur 900 images du test ; contrôle par randomisation des "
                         "poids sur 100 paires (nombre de paires exploitables indiqué). Le Spearman signé et la moyenne des "
                         "valeurs absolues sont deux statistiques distinctes. Non transféré aux graphes ONNX."),
    "efficiency": ("Efficacité", "Taille : octets du fichier ONNX (1 Mo = 10⁶ octets). Latence : médiane du temps d'inférence "
                   "ONNX seul (session.run), lot 1, sur 50 images de validation, 50 préchauffages et 500 mesures, threads "
                   "automatiques. La session locale 2 est la référence descriptive, désignée après les mesures ; la session 1 "
                   "sert d'analyse de sensibilité et Colab CPU est rapporté séparément (JSON). 5,23 ms est donc une médiane "
                   "d'inférence, sans prétraitement, interface ni explication. Aucune conclusion causale sur VNNI."),
}
STATUS_MARK = {"archived": "", "computed": " ᶜ", "structural": " ˢ", "inherited": " ʰ"}


def num(x: float, d: int) -> str:
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def fmt(c) -> str:
    v, u = c["value"], c.get("unit")
    if c["indicator"] == "aurc_after_ts":
        s = num(v, 5)
    elif u == "fraction":
        s = num(v * 100, 2) + " %"
        if "std" in c:
            s += " ± " + num(c["std"] * 100, 2)
    elif u == "bytes":
        s = "0" if v == 0 else num(v, 0) + " octets"
    elif u == "images":
        s = num(v, 0)
    elif u and u.startswith("MB"):
        s = num(v, 2) + " Mo"
    elif u == "ms":
        s = num(v, 2) + " ms"
    else:
        s = num(v, 4)
    if "ci95" in c:
        s += f" [{num(c['ci95'][0], 3)} ; {num(c['ci95'][1], 3)}]"
    if c["indicator"].startswith("sanity"):
        s += f" (n = {c['n_used']}/{c['n_pairs']})"
    return s + STATUS_MARK[c["status"]]


def source_lines(cells) -> list[str]:
    out = []
    for ind in dict.fromkeys(c["indicator"] for c in cells):
        parts = []
        for scope in ("seed_0", "mean_3_seeds"):
            for c in cells:
                if c["indicator"] != ind or c["scope"] != scope or c["status"] == "unavailable":
                    continue
                s = c.get("source", {})
                where = (f"`{s['file']}` · `{s.get('field') or ', '.join(s.get('fields', []))}`" if "file" in s
                         else f"cellule `{s['cell']}`" if "cell" in s else s.get("formula", ""))
                if "formula" in s and "file" in s:
                    where += f" ({s['formula']})"
                parts.append(f"{c['variant_label']}{' (moy.)' if scope == 'mean_3_seeds' else ''} : {where}")
        if parts:
            out.append(f"- **{LABELS[ind]}** — " + " ; ".join(parts) + ".")
    return out


def markdown(t: dict, mode: str) -> str:
    by = {(c["dimension"], c["indicator"], c["variant"], c["scope"]): c for c in t["cells"]}
    L = ["# Tableau QR0" + (" (version de revue)" if mode == "review" else ""), "",
         "Généré par `scripts/build_qr0.py` à partir des seuls fichiers JSON listés en fin de document (aucun modèle, aucun "
         "jeu de données, aucune inférence). Chaque ligne donne la valeur de la graine 0 ; la ligne « moyenne sur 3 graines » "
         "donne la moyenne ± écart-type des graines 0 à 2 quand elle existe. Les valeurs complètes et leurs sources sont dans "
         "`QR0_table.json`.", "",
         "Marques : ᶜ calculé par formule, ˢ structurel (conséquence du scénario, pas une mesure), ʰ repris d'une autre "
         "cellule, — indisponible (motif numéroté). Entre crochets : IC 95 %. M* = `E2-DIR05-s0`.", ""]
    head = "| Indicateur | " + " | ".join(VARIANTS[v]["label"] for v in ORDER) + " |"
    sep = "|---|" + "---|" * len(ORDER)
    notes = {}
    for dim, (title, scope_txt) in DIMS.items():
        L += [f"## {title}", "", f"*Périmètre :* {scope_txt}", "", head, sep]
        dim_cells = [c for c in t["cells"] if c["dimension"] == dim]
        for ind in dict.fromkeys(c["indicator"] for c in dim_cells):
            for scope, suffix in (("seed_0", ""), ("mean_3_seeds", " · moyenne sur 3 graines")):
                row = [by.get((dim, ind, v, scope)) for v in ORDER]
                if scope == "mean_3_seeds" and all(c is None or c["status"] == "unavailable" for c in row):
                    continue
                vals = []
                for c in row:
                    if c is None:
                        vals.append("")
                    elif c["status"] == "unavailable":
                        notes.setdefault(c["reason_fr"], len(notes) + 1)
                        vals.append(f"— ⁽{notes[c['reason_fr']]}⁾")
                    else:
                        vals.append(fmt(c))
                L.append(f"| {LABELS[ind]}{suffix} | " + " | ".join(vals) + " |")
        L += ["", "*Sources :*", ""] + source_lines(dim_cells) + [""]
    L += ["## Motifs des cellules indisponibles", ""]
    L += [f"{n}. {r}" for r, n in notes.items()]
    L += ["", "Les moyennes sur 3 graines absentes des tableaux (lignes omises quand aucune variante n'en a) ont les motifs "
          "suivants : une seule graine évaluée pour E3, E4, E5 et E6 ; M_FL-AT et les graphes ONNX n'ont qu'une graine.", ""]
    L += ["## Précision de calcul", ""]
    for k, p in t["computation_provenance_fr"].items():
        line = f"- `{k}` — {p['engine']}. Établi : {p['established']}."
        if p.get("not_established"):
            line += f" Non établi : {p['not_established']}."
        if p.get("inherits"):
            line += f" Hérite de : {p['inherits']}."
        L.append(line)
    L += ["", "Conséquence : les colonnes E2-CENT, E2-IID, E2-DIR05 et M_FL-AT ne sont pas étiquetées « PyTorch FP32 ». "
          "L'écart d'une acceptation entre E3 (logits PyTorch archivés) et E5 ONNX FP32 n'est attribué à aucune cause unique.", ""]
    s = t["decision_stability_E5"]
    L += ["## Stabilité individuelle des décisions (E5, graphes ONNX FP32 et INT8 dynamique de M*)", ""]
    if s:
        L += [f"- Changements de classe : **{s['class_changes']['value']}** sur {num(s['n'], 0)} images.",
              f"- Changements de statut au seuil τ : **{s['status_changes']['value']}** ({s['accepted_to_flagged']['value']} acceptées → revue, "
              f"{s['flagged_to_accepted']['value']} revue → acceptées) ; solde des acceptations {s['net_change_accepted']['value']:+d} ; "
              f"{s['status_changes_with_class_change']['value']} image cumule les deux changements.",
              f"- La couverture globale varie de {s['net_change_accepted']['value']:+d} image alors que la décision de revue change pour "
              f"{num(100 * s['status_changes']['value'] / s['n'], 2)} % des images.",
              f"- Source : `{s['source']}`, dérivé des logits de test archivés d'E5 (membre `logits` seulement, sans étiquette ni "
              "image). Le sens des changements de classe (correct → incorrect) demande les étiquettes du test et n'est pas recalculé.", ""]
    L += ["## Contrôles", "", "| Source | Images | Acceptées | Erreurs parmi les acceptées |", "|---|---:|---:|---:|"]
    for r in t["checks"]["selective_rows"]:
        L.append(f"| {r['source']} | {num(r['n'], 0)} | {num(r['n_accepted'], 0)} | {r['errors_accepted']} |")
    L += ["", "La comparaison de quantification porte sur les deux lignes E5. La ligne E3 provient des logits PyTorch archivés "
          "(voir « Précision de calcul »).", "",
          f"- Changements de classe déduits de l'accord archivé d'E5 : {t['checks']['class_changes_from_E5_agreement']}.",
          f"- Mêmes images de banc dans les trois sessions : {'oui' if t['checks']['bench_indices_sha256_same_in_3_sessions'] else 'non'}.", ""]
    L += ["## Dictionnaire des sources", "", "| Fichier | SHA-256 des octets lus |", "|---|---|"]
    L += [f"| `{f}` | `{h}` |" for f, h in t["inputs"].items()]
    return "\n".join(L) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=REPO / "results", type=Path)
    ap.add_argument("--inputs", default=None, type=Path, help="default: <results>/QR0/inputs")
    ap.add_argument("--out", default=None, type=Path, help="default: <results>/QR0")
    ap.add_argument("--mode", choices=("publish", "review"), default="publish")
    a = ap.parse_args()
    inputs = a.inputs or a.results / "QR0" / "inputs"
    out = a.out or a.results / "QR0"
    S = Sources(a.results, inputs)
    try:
        table, problems = build(S)
    except (FileNotFoundError, KeyError) as e:
        print(f"QR0: required input or field missing: {e}", file=sys.stderr)
        return 2
    if problems and a.mode == "publish":
        print("QR0: publication stopped before writing:\n  " + "\n  ".join(problems), file=sys.stderr)
        return 2
    table["mode"] = a.mode
    table["problems"] = problems
    out.mkdir(parents=True, exist_ok=True)
    (out / "QR0_table.json").write_bytes((json.dumps(table, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    (out / "QR0_table.md").write_bytes(markdown(table, a.mode).encode("utf-8"))
    n = {s: sum(c["status"] == s for c in table["cells"]) for s in ("archived", "computed", "structural", "inherited", "unavailable")}
    print("cells:", len(table["cells"]), n, "| inputs:", len(table["inputs"]), "| problems:", len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
