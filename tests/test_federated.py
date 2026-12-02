"""Tests for src/federated.py (CPU, random weights, tiny synthetic data: no download, no GPU)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from src import data as D, federated as FL, train as T  # noqa: E402

rng = np.random.default_rng(0)
N_TR, N_VA = 72, 27
TRAIN = (rng.integers(0, 256, (N_TR, 64, 64, 3), dtype=np.uint8), np.arange(N_TR) % 9)
VAL = (rng.integers(0, 256, (N_VA, 64, 64, 3), dtype=np.uint8), np.arange(N_VA) % 9)
PART = D.make_partition(TRAIN[1], VAL[1], "DIR05", k=4, seed=0, min_train=5)
CFG = {"model": "R18", "lr": 0.01, "rounds": 2, "batch_size": 8, "pretrained": False, "seed": 0}


def test_fedavg_weighted_mean():
    a = {"w": torch.tensor([1.0, 2.0]), "n": torch.tensor(5)}
    b = {"w": torch.tensor([3.0, 6.0]), "n": torch.tensor(9)}
    out = FL.fedavg([a, b], [1, 3])
    assert torch.allclose(out["w"], torch.tensor([2.5, 5.0]))
    assert out["w"].dtype == torch.float32 and out["n"].item() == 5  # integer buffer from client 0
    same = FL.fedavg([a, a, a], [10, 20, 30])
    assert torch.equal(same["w"], a["w"])


def test_fedavg_on_real_state_dicts():
    from src.models import build_model
    s1 = build_model("DEIT", pretrained=False).state_dict()
    torch.manual_seed(1)
    s2 = build_model("DEIT", pretrained=False).state_dict()
    out = FL.fedavg([s1, s2], [3, 1])
    k = [x for x in s1 if x.endswith("head.weight")][0]
    assert torch.allclose(out[k], 0.75 * s1[k] + 0.25 * s2[k], atol=1e-6)
    assert FL.state_bytes(s1) == sum(t.numel() * t.element_size() for t in s1.values())


def test_train_one_epoch_reads_only_its_subset():
    from src.models import build_model
    model = build_model("R18", pretrained=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    images = torch.from_numpy(TRAIN[0])
    subset = torch.as_tensor(PART["train"][1])
    labels = torch.full((N_TR,), 10_000, dtype=torch.long)  # invalid class: any read outside subset fails
    labels[subset] = torch.as_tensor(TRAIN[1])[subset]
    out = T.train_one_epoch(model, opt, scaler, images, labels, torch.Generator().manual_seed(0), 8, 1.0,
                            False, subset=subset)
    assert out["seen"] == len(subset)


def test_clients_receive_their_own_partition(tmp_path, monkeypatch):
    seen = []
    real = FL.train_one_epoch

    def spy(*args, subset=None, **kw):
        seen.append(subset.clone())
        return real(*args, subset=subset, **kw)

    monkeypatch.setattr(FL, "train_one_epoch", spy)
    FL.run_fedavg({**CFG, "rounds": 1}, TRAIN, VAL, PART, "iso", tmp_path, tmp_path, "cpu", max_steps_per_epoch=1)
    assert len(seen) == 4
    for k, s in enumerate(seen):
        assert np.array_equal(s.numpy(), PART["train"][k])
    D.check_partition([s.numpy() for s in seen], N_TR)  # disjoint and exhaustive


def test_one_client_one_round_equals_fit(tmp_path):
    """K = 1, one round of one local epoch = one centralised epoch (same seed, init, batches)."""
    part1 = {"scheme": "ONE", "k": 1, "seed": 0, "n_draws": 0, "alpha": None,
             "train": [np.arange(N_TR)], "val": [np.arange(N_VA)]}
    cfg = {**CFG, "model": "DEIT", "rounds": 1}
    fl = FL.run_fedavg(cfg, TRAIN, VAL, part1, "fl", tmp_path / "a", tmp_path / "r", "cpu", max_steps_per_epoch=3)
    ce = T.fit({"model": "DEIT", "lr": 0.01, "epochs": 1, "batch_size": 8, "pretrained": False, "seed": 0},
               TRAIN, VAL, "ce", tmp_path / "b", tmp_path / "r", "cpu", max_steps_per_epoch=3)
    wf = torch.load(tmp_path / "a" / "fl" / "last.pt", weights_only=False)["model"]
    wc = torch.load(tmp_path / "b" / "ce" / "last.pt", weights_only=False)["model"]
    assert all(torch.equal(wf[k], wc[k]) for k in wc)
    assert fl["history"][0]["clients"][0]["train_loss"] == pytest.approx(ce["history"][0]["train_loss"], rel=1e-6)
    assert fl["val_final"]["accuracy"] == pytest.approx(ce["val_final"]["accuracy"])


def test_federated_validation_equals_pooled(tmp_path):
    from src.evaluate import exact_metrics, predict
    from src.models import build_model
    model = build_model("R18", pretrained=False).eval()
    glob, per_client = FL.federated_validation(model, VAL[0], VAL[1], PART["val"], "cpu")
    pooled = exact_metrics(predict(model, VAL[0], device="cpu"), VAL[1])
    for k in ("accuracy", "macro_f1", "nll", "brier", "ece"):
        assert glob[k] == pytest.approx(pooled[k], abs=1e-6), k
    assert abs(glob["auroc_macro_hist"] - pooled["auroc_macro"]) <= glob["auroc_hist_max_error"] + 1e-9
    assert sum(c["n"] for c in per_client) == N_VA


def test_interrupt_resume_matches_uninterrupted(tmp_path):
    a = FL.run_fedavg(CFG, TRAIN, VAL, PART, "run", tmp_path / "a", tmp_path / "r", "cpu",
                      stop_after_round=1, max_steps_per_epoch=1)
    assert a["status"] == "interrupted" and a["rounds_completed"] == 1
    b = FL.run_fedavg(CFG, TRAIN, VAL, PART, "run", tmp_path / "a", tmp_path / "r", "cpu", max_steps_per_epoch=1)
    assert b["status"] == "complete" and b["resumed_from_round"] == 1 and len(b["history"]) == 2
    ref = FL.run_fedavg(CFG, TRAIN, VAL, PART, "ref", tmp_path / "b", tmp_path / "r", "cpu", max_steps_per_epoch=1)
    wa = torch.load(tmp_path / "a" / "run" / "last.pt", weights_only=False)["model"]
    wb = torch.load(tmp_path / "b" / "ref" / "last.pt", weights_only=False)["model"]
    assert all(torch.allclose(wa[k].float(), wb[k].float(), atol=1e-6) for k in wa)
    # A completed run is not retrained; costs are logged.
    again = FL.run_fedavg(CFG, TRAIN, VAL, PART, "run", tmp_path / "a", tmp_path / "r", "cpu", max_steps_per_epoch=1)
    assert len(again["history"]) == 2
    saved = json.loads((tmp_path / "r" / "run.json").read_text())
    assert saved["communication_bytes_total"] == 2 * 2 * 4 * saved["model_transfer_bytes"]
    assert saved["config"]["init"].startswith("timm ImageNet") and saved["partition_sha256"] == D.partition_hash(PART)
    assert [h["lr"] for h in saved["history"]] == [T.cosine_lr(0.01, r, 2) for r in range(2)]


def test_resume_rejects_other_partition_or_config(tmp_path):
    FL.run_fedavg(CFG, TRAIN, VAL, PART, "run", tmp_path, tmp_path, "cpu", stop_after_round=1, max_steps_per_epoch=1)
    iid = D.make_partition(TRAIN[1], VAL[1], "IID", k=4, seed=0)
    with pytest.raises(ValueError):
        FL.run_fedavg(CFG, TRAIN, VAL, iid, "run", tmp_path, tmp_path, "cpu", max_steps_per_epoch=1)
    with pytest.raises(ValueError):
        FL.run_fedavg({**CFG, "lr": 0.03}, TRAIN, VAL, PART, "run", tmp_path, tmp_path, "cpu", max_steps_per_epoch=1)
