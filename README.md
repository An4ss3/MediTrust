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

Next step: Phase 7 (Gradio demonstration and QR0 dashboard), not started. M\* remains the FP32 model `E2-DIR05-s0`; its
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

## Layout

```
docs/        specification documents
src/         reusable code (data, models, training, federated, robustness, calibration, explain, edge)
notebooks/   thin Colab notebooks calling src/
tests/       pytest tests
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

## Data

PathMNIST+ 64×64 from MedMNIST v3 (Zenodo [10.5281/zenodo.10519652](https://doi.org/10.5281/zenodo.10519652)), official splits 89,996 / 10,004 / 7,180, nine tissue classes. Derived from NCT-CRC-HE-100K and CRC-VAL-HE-7K (Kather et al., Zenodo [10.5281/zenodo.1214456](https://doi.org/10.5281/zenodo.1214456)). License CC BY 4.0.

Please cite: Yang et al., *MedMNIST v2*, Scientific Data 10, 41 (2023), and Kather et al., *PLOS Medicine* (2019).
