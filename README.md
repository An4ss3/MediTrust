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

Phase 7 (local Gradio application and QR0 dashboard) is in progress. Steps 7.0 to 7.3 are done. The QR0 table
([`results/QR0/QR0_table.md`](results/QR0/QR0_table.md), French) is rebuilt from the archived JSON files only by
`scripts/build_qr0.py`, with the source, scope and computation provenance of every cell. Step 7.4 is done. In the application, the
**Overview** and **Image analysis** spaces work with the real frozen models, and **Edge AI** presents the FP32 / dynamic
INT8 comparison of M* (E5) from the published QR0 table and the archived E5 files; **Federated learning** and **Trust &
robustness** are placeholder pages that show no result yet. The manual check CR9 is partial (see
[`docs/CR9_VERIFICATION.md`](docs/CR9_VERIFICATION.md)) and Phase 7 is not closed. M\* remains the FP32 model `E2-DIR05-s0`; its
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
docs/        specification documents
src/         reusable code (data, models, training, federated, robustness, calibration, explain, edge)
notebooks/   thin Colab notebooks calling src/
scripts/     application helpers (artefact check, validation examples, diagnostics)
tests/       pytest tests (tests/application: application tests, run in the application environment)
results/     small versioned results (partitions, metrics, figures)
```

Datasets, checkpoints and ONNX files are never committed. They live in `data/` locally or on Google Drive.

## Quick start

Local (Python ≥ 3.10):

```bash
pip install numpy matplotlib pytest          # torch optional locally
python -c "from src.data import download; download('data')"   # ~1.1 GB, MD5-checked
pytest -q
```

Google Colab: open [`notebooks/01_data.ipynb`](notebooks/01_data.ipynb) ("Open in Colab" from GitHub) and run all cells. It clones this repository, downloads the data to the VM (optional cache on Google Drive) and runs the integrity checks. CPU runtime is enough for Phase 1; approximate run time 5–10 min, mostly the download.

## Local application (Phase 7, steps 7.0–7.2)

A local Gradio application runs the frozen M\* models on CPU: ONNX Runtime for the predictions (dynamic INT8 by
default, FP32, or both in Compare mode), calibrated confidence with the frozen temperature, expert review below the
frozen threshold τ, attention rollout computed by the PyTorch FP32 checkpoint, and latency (official benchmark median
and the time of the current run, labelled separately). It listens on `127.0.0.1` only (`share=False`), with Gradio
telemetry disabled.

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
.venv-app\Scripts\python.exe -m pytest -q tests/application  # application tests
```

After this preparation the application works offline: the fonts are embedded, no external resource is loaded and the
Hugging Face Hub is disabled. Uploaded images are decoded in memory and never stored; the browser keeps only the
selected variant and example for the current tab.

### Limits of the prototype

- Research prototype, not for clinical use. The model always answers with one of the nine PathMNIST classes; the
  input checks are heuristics, not an out-of-distribution detector.
- Attention maps describe the PyTorch FP32 model, are not class-specific and were not validated medically; the E6
  deletion test does not support H6a for M\*.
- Live INT8 values can differ slightly from the archived Colab CPU values on another processor (no class or status
  change on the 18 examples); the latency of one run is not a benchmark.
- Federated learning and Trust & robustness are placeholders. No public deployment.
- Edge AI shows archived results only: test metrics (E5, Colab CPU, 7,180 test images) and benchmark latencies (50
  validation images, ONNX inference only, three sessions on two platforms) are kept apart; 5.23 ms is a median of ONNX
  inference, not the latency of the application. The application refuses a QR0 table that differs from the published
  one (SHA-256 reference in `app/qr0.py`, to update with each QR0 publication).

Inter font by The Inter Project Authors, SIL Open Font License 1.1 (`app/assets/fonts/OFL.txt`).

## Data

PathMNIST+ 64×64 from MedMNIST v3 (Zenodo [10.5281/zenodo.10519652](https://doi.org/10.5281/zenodo.10519652)), official splits 89,996 / 10,004 / 7,180, nine tissue classes. Derived from NCT-CRC-HE-100K and CRC-VAL-HE-7K (Kather et al., Zenodo [10.5281/zenodo.1214456](https://doi.org/10.5281/zenodo.1214456)). License CC BY 4.0.

Please cite: Yang et al., *MedMNIST v2*, Scientific Data 10, 41 (2023), and Kather et al., *PLOS Medicine* (2019).
