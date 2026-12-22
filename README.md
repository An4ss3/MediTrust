# MediTrust

**A Trustworthy Medical AI Pipeline Integrating Federated Learning, Confidence Calibration, Adversarial Robustness, Explainability, and Edge Deployment.**

Academic research prototype, course *Intelligence Artificielle Avancée*, ENSA Fès (3IACN), 2026/2027. Author: Anasse Harki.

> ⚠️ Research prototype only. Not a medical device, not clinically validated, not for diagnostic use.

## Status

Phases 1–6 are complete (18/12/2026). Every test-set evaluation was run once, after its decisions were frozen on
validation and published: the freeze register `results/freeze.json` has 45 entries and the test log
`results/test_log.csv` has 38 rows, one per evaluated run. Detailed results, limits and evidence are in
[`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md). Main test results (PathMNIST, 7,180 images from unseen patients;
one seed per variant unless stated; confidence intervals are image-level, not patient-level):

| Experiment | Result |
|---|---|
| E1 — CNN vs ViT (3 seeds) | macro-F1 0.942 for DeiT-Tiny vs 0.910 for ResNet-18; DeiT-Tiny chosen on validation before testing |
| E2 — federated learning (FedAvg, 4 simulated clients, 3 seeds) | macro-F1 0.947 (IID) and 0.949 (non-IID) vs 0.942 centralised and 0.898 for local-only training |
| E4 — adversarial robustness (PGD-10, ε = 4/255) | federated model 0% accuracy, federated adversarially trained model 64% at a lower clean macro-F1 (0.847 vs 0.953); final model M* = federated non-IID model `E2-DIR05-s0` (rule fixed on validation) |
| E3 — calibration and abstention (M*) | ECE 0.0212 → 0.0206 after temperature scaling; at the frozen threshold, coverage 79.35% with 99.19% accuracy on accepted images |
| E6 — explanations (900 test images) | deletion test: guided deletion beats random deletion only for the adversarially trained model (paired effect +0.113); weight-randomisation sanity check passed for the three ViTs, not conclusive for ResNet-18 (73/100 usable pairs); attention entropy decreases with depth for the three ViTs |
| E5 — ONNX FP32 and INT8 on CPU (8 variants) | dynamic INT8 M\*: file 3.5 times smaller, macro-F1 0.951 vs 0.953, 99.67% identical predictions; static INT8 ResNet-18 loses 3.5 points of macro-F1; ONNX inference per image (batch 1) 1.2 to 2.0 times faster for dynamic INT8 depending on the CPU and threads; pre-registered hypotheses: size ratio ≥ 3 for 4 of 5 INT8 variants, agreement > 99% for 3 of 5, ResNet-18 static loss < 1 point not supported |

Phase 7 (local Gradio application and QR0 dashboard) is in progress: steps 7.0 to 7.6 are done. The QR0 table
([`results/QR0/QR0_table.md`](results/QR0/QR0_table.md), French) is rebuilt from the archived JSON files only by
`scripts/build_qr0.py`, with the source, scope and computation provenance of every cell. The application has five
spaces: **Overview** and **Image analysis** run the real frozen models; **Federated learning** (E1, E2), **Trust &
robustness** (E3, E4, E6) and **Edge AI** (E5) present archived results only, each value with its file and field. The
manual check CR9 is partial (see [CR9](#manual-check-cr9) below) and Phase 7 is not closed; E7 has not started. M\* remains the FP32 model `E2-DIR05-s0`; its
dynamic INT8 version is a deployment variant, and the robustness (E4) and explanation (E6) results apply to the FP32 model. The federated
setting is simulated (no formal privacy guarantee), robustness is empirical (no certification), and nothing here is
clinically validated.

## Documentation (French)

| File | Content |
|---|---|
| [`docs/CAHIER_DES_CHARGES.md`](docs/CAHIER_DES_CHARGES.md) | Requirements, architecture, decisions |
| [`docs/PROTOCOLE_EXPERIMENTAL.md`](docs/PROTOCOLE_EXPERIMENTAL.md) | Experiments E1–E7, metrics, test-set discipline |
| [`docs/ROADMAP.md`](docs/ROADMAP.md) | Phases and checklists |
| [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md) | Current progress |
| [`docs/CR9_VERIFICATION.md`](docs/CR9_VERIFICATION.md) | Manual check of the application (CR9), validation images only |

## Layout

```
app/         local Gradio application (phase 7): services, interface, fonts
docs/        specification documents, figures/ (scientific figures), screenshots/ (application)
src/         reusable code (data, models, training, federated, robustness, calibration, explain, edge)
notebooks/   thin Colab notebooks calling src/
scripts/     QR0 build, figures, application helpers (artefact check, validation examples, diagnostics)
tests/       pytest tests (tests/application and tests/qr0 run in the application environment)
results/     small versioned results (partitions, metrics, figures, QR0 table); never modified by phase 7
```

Architecture of the application (`app/`):

| Module | Role |
|---|---|
| `app.py`, `__main__.py` | Gradio Blocks page bound to `127.0.0.1`, routes `/`, `/analysis`, `/federated`, `/trust`, `/edge` |
| `api.py` | server functions called by the interface (one service object, cached payloads, errors returned as messages) |
| `artifacts.py`, `config.py` | artefact paths and SHA-256 check of every model file against `results/freeze.json` |
| `inference.py`, `preprocessing.py`, `display.py`, `explanation.py` | ONNX Runtime FP32/INT8 sessions, frozen T and τ, display rule, attention rollout (PyTorch FP32) |
| `qr0.py`, `results_store.py` | read-only access to the published QR0 table (SHA-256 checked) and to the archived JSON files |
| `edge_space.py`, `research_spaces.py` | data of the Edge AI, Trust & robustness and Federated learning spaces |
| `examples.py`, `privacy.py`, `labels.py`, `errors.py` | validation examples, in-memory upload handling, class names, error types |
| `ui/app.js`, `ui/styles.css` | the interface (plain JavaScript and CSS, no external resource) |

Datasets, checkpoints and ONNX files are never committed. They live in `data/` locally or on Google Drive.

## Quick start

Local (Python ≥ 3.10):

```bash
pip install numpy matplotlib pytest          # torch optional locally
python -c "from src.data import download; download('data')"   # ~1.1 GB, MD5-checked
pytest -q
```

Google Colab: open [`notebooks/01_data.ipynb`](notebooks/01_data.ipynb) ("Open in Colab" from GitHub) and run all cells. It clones this repository, downloads the data to the VM (optional cache on Google Drive) and runs the integrity checks. CPU runtime is enough for Phase 1; approximate run time 5–10 min, mostly the download.

## Local application (Phase 7)

A local Gradio application runs the frozen M\* models on CPU and presents the archived results. It listens on
`127.0.0.1` only (`share=False`), with Gradio telemetry disabled.

| Space | Content | Data |
|---|---|---|
| Overview | E5 test metrics of the INT8 and FP32 models, coverage at τ, benchmark latency, atlas of validation examples | QR0 table, E5 files |
| Image analysis | live prediction (dynamic INT8 by default, FP32, or both in Compare mode), calibrated confidence with the frozen temperature, expert review below τ, attention rollout of the PyTorch FP32 checkpoint, latency of the benchmark and of the current run | ONNX files, checkpoint, validation images |
| Federated learning | four simulated clients and FedAvg round, test macro F1 by regime with paired bootstrap, non-IID partition and local-only models, communication volume; validation learning curves only when the verified run summaries are present locally | E2 summary, phase 1 partitions, QR0 communication inputs |
| Trust & robustness | risk–coverage curve and errors at τ, coverage shift on the test set, reliability diagram, three evaluations of the same rule; accuracy under PGD-10 and FGSM; deletion test and weight-randomisation sanity check | E3, E4, E6 summaries, freeze, QR0 |
| Edge AI | FP32 vs dynamic INT8 of M\*: size, p50/p95 latency of three sessions on two platforms, test performance and calibration, decision stability, H5a/H5d | QR0 table, E5 files |

Every value of the three research spaces is read from a public JSON file, shown with its file and field (*View
sources*); the application trains nothing and reads no test image or label.

### Screenshots

| Overview | Image analysis |
|---|---|
| ![Overview](docs/screenshots/overview.png) | ![Image analysis](docs/screenshots/analysis.png) |
| **Federated learning** | **Trust & robustness** |
| ![Federated learning](docs/screenshots/federated.png) | ![Trust & robustness](docs/screenshots/trust.png) |
| **Edge AI** | |
| ![Edge AI](docs/screenshots/edge.png) | |

**The model weights are not public.** The checkpoint and the ONNX files are not in this repository; they are kept on
the author's Google Drive. Without them the application stops at start-up with a message naming the missing file.

### 1. Dedicated environment (Windows, Python 3.13)

```powershell
py -3.13 -m venv .venv-app
.venv-app\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0+cpu torchvision==0.29.2
.venv-app\Scripts\python.exe -m pip install -r requirements-app.txt
.venv-app\Scripts\python.exe -m playwright install chromium     # only for the visual checks
```

### 2. External artefacts (not in Git)

Copy these files from `MyDrive/MediTrust/` to the paths below (or set `MEDITRUST_ARTIFACTS` to another folder with
the same layout):

| File on Drive | Local path | Used for |
|---|---|---|
| `results/E5/onnx/E5-E2-DIR05-s0-dynamic.onnx` | `runs/results/E5/onnx/` | INT8 prediction |
| `results/E5/onnx/E5-E2-DIR05-s0-fp32.onnx` | `runs/results/E5/onnx/` | FP32 prediction |
| `checkpoints/E2-DIR05-s0/last.pt` | `runs/checkpoints/E2-DIR05-s0/` | attention rollout |
| `results/E5/E5_val_logits.npz` | `runs/E5_report/` | choice of the validation examples |

The PathMNIST file `pathmnist_64.npz` goes to `data/` (see *Quick start*); only its validation split is read. Then:

```powershell
.venv-app\Scripts\python.exe scripts\verify_artifacts.py    # SHA-256 of each file against results/freeze.json
.venv-app\Scripts\python.exe scripts\build_examples.py      # 18 validation examples, deterministic rule
```

A file that differs from the frozen one is refused. The examples are written to `runs/app_cache/examples/` with a
manifest of their hashes; no test image or label is ever read.

### 3. Launch and tests

```powershell
.venv-app\Scripts\python.exe -m app --inbrowser              # http://127.0.0.1:7860 (--port N for another port)
.venv-app\Scripts\python.exe -m pytest -q tests/application tests/qr0   # application and QR0 tests
$env:MEDITRUST_ARTIFACTS="$env:TEMP\none"; .venv-app\Scripts\python.exe -m pytest -q tests/application tests/qr0   # public part only
.venv-app\Scripts\python.exe scripts\build_qr0.py --out "$env:TEMP\qr0"   # QR0 table rebuilt from the JSON files (compare with results/QR0/)
.venv-app\Scripts\python.exe scripts\make_figures.py        # figures of docs/figures/ from the public JSON files
```

The scientific suite (`src/`, without the data) runs in the scientific environment: `pytest -q` at the repository root.
Without the external artefacts, the tests that need them are skipped and the public tests still run.

After this preparation the application works offline: the fonts are embedded, no external resource is loaded and the
Hugging Face Hub is disabled. Uploaded images are decoded in memory and never stored; the browser keeps only the
selected variant, example and tab for the current tab.

### Manual check CR9

CR9 (specification §14) asks for the application launched locally, predicting with the real models and showing the
calibrated confidence, the expert review, the explanation and the latency. Status (21/12/2026): **partial, not closed**.

- Verified by Anasse: local launch and step A of [`docs/CR9_VERIFICATION.md`](docs/CR9_VERIFICATION.md) (validation
  image #7384, accepted and correct).
- Verified by automated checks only: the other steps (B to L) through the application tests, Playwright runs at four
  window widths with external requests blocked (no request left `127.0.0.1`, no JavaScript error), and
  `scripts/cr9_expected.py`.
- Remaining: the complete manual run of the procedure, on validation images only (decision D7-9).

### Limits of the prototype

- Research prototype, not for clinical use. The model always answers with one of the nine PathMNIST classes; the
  input checks are heuristics, not an out-of-distribution detector.
- Attention maps describe the PyTorch FP32 model, are not class-specific and were not validated medically; the E6
  deletion test does not support H6a for M\*.
- Live INT8 values can differ slightly from the archived Colab CPU values on another processor (no class or status
  change on the 18 examples); the latency of one run is not a benchmark.
- Federated learning is simulated on one machine (four clients, synthetic Dirichlet label skew, no real inter-hospital
  shift, no differential privacy or secure aggregation). The validation learning curves need the verified run
  summaries kept outside the repository (D7-10); a fresh clone shows a note instead. Bootstrap intervals are
  image-level (7,180 patches of 50 patients), not patient-level.
- Trust & robustness: the review threshold τ was frozen for 90 % coverage on validation; on the test set coverage is
  79.35 %, 10.65 points below the target and 10.78 below the 90.13 % observed on validation. Robustness is empirical
  (white-box PGD-10, one restart), not certified, and was measured on the PyTorch models only; nothing from E4 or E6
  is transferred to the INT8 graph. The ResNet-18 sanity check is not conclusive (73/100 usable pairs).
- Edge AI shows archived results only: test metrics (E5, Colab CPU, 7,180 test images) and benchmark latencies (50
  validation images, ONNX inference only, three sessions on two platforms) are kept apart; 5.23 ms is a median of ONNX
  inference, not the latency of the application. The application refuses a QR0 table that differs from the published
  one (SHA-256 reference in `app/qr0.py`, to update with each QR0 publication).
- No public deployment.

## Figures

Drawn by `scripts/make_figures.py` from the public JSON files only (the same functions as the application), in
[`docs/figures/`](docs/figures/). Test-set figures of phases 1–6 stay in `results/figures/`.

| Figure | Content |
|---|---|
| [`E2_test_regimes_partition.png`](docs/figures/E2_test_regimes_partition.png) | test macro F1 by training regime (seeds), paired bootstrap; non-IID partition with local-only recall |
| [`E3_test_risk_coverage_reliability.png`](docs/figures/E3_test_risk_coverage_reliability.png) | risk–coverage curve of M\* with the decision at τ; reliability diagram after temperature scaling |
| [`E4_test_attack_curves.png`](docs/figures/E4_test_attack_curves.png) | accuracy under PGD-10 and FGSM for M_FL and M_FL-AT |
| [`E5_size_latency.png`](docs/figures/E5_size_latency.png) | ONNX size of M\* FP32 and INT8; p50/p95 latency by session and threads |
| [`E6_test_deletion_sanity_summary.png`](docs/figures/E6_test_deletion_sanity_summary.png) | deletion test at 25 % and weight-randomisation sanity check of the four explained models |

Inter font by The Inter Project Authors, SIL Open Font License 1.1 (`app/assets/fonts/OFL.txt`).

## Data

PathMNIST+ 64×64 from MedMNIST v3 (Zenodo [10.5281/zenodo.10519652](https://doi.org/10.5281/zenodo.10519652)), official splits 89,996 / 10,004 / 7,180, nine tissue classes. Derived from NCT-CRC-HE-100K and CRC-VAL-HE-7K (Kather et al., Zenodo [10.5281/zenodo.1214456](https://doi.org/10.5281/zenodo.1214456)). License CC BY 4.0.

Please cite: Yang et al., *MedMNIST v2*, Scientific Data 10, 41 (2023), and Kather et al., *PLOS Medicine* (2019).
