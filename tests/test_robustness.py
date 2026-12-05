"""Tests for src/robustness.py and adversarial FedAvg (CPU, random weights, synthetic data)."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from src import data as D, evaluate as Ev, federated as FL, robustness as R  # noqa: E402
from src.models import build_model  # noqa: E402

rng = np.random.default_rng(0)


class Tiny(torch.nn.Module):
    """Small differentiable classifier on 64x64 images (fast attack tests)."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.conv = torch.nn.Conv2d(3, 4, 5, stride=4)
        self.fc = torch.nn.Linear(4 * 15 * 15, 9)

    def forward(self, x):
        return self.fc(torch.relu(self.conv(x)).flatten(1))


X = torch.rand(16, 3, 64, 64)
X[0] = 0.0
X[1] = 1.0  # edge images: projection on [0, 1] must hold
Y = torch.arange(16) % 9


@pytest.mark.parametrize("eps_255", [1, 4, 8, 16])
def test_bounds(eps_255):
    m, eps = Tiny().eval(), eps_255 / 255
    g = torch.Generator().manual_seed(0)
    for xa in (R.fgsm(m, X, Y, eps), R.pgd(m, X, Y, eps, restarts=2, generator=g),
               R.fgsm_rs(m, X, Y, eps, 1.25 * eps, torch.Generator().manual_seed(1))):
        assert (xa - X).abs().max() <= eps + 1e-6
        assert xa.min() >= 0 and xa.max() <= 1
        assert not xa.requires_grad


def test_eps_zero_is_clean():
    m = Tiny().eval()
    assert torch.equal(R.fgsm(m, X, Y, 0), X) and torch.equal(R.pgd(m, X, Y, 0), X)


def test_attacks_increase_loss():
    m = Tiny().eval()
    clean = torch.nn.functional.cross_entropy(m(X), Y)
    for xa in (R.fgsm(m, X, Y, 8 / 255), R.pgd(m, X, Y, 8 / 255, generator=torch.Generator().manual_seed(0))):
        assert torch.nn.functional.cross_entropy(m(xa), Y) > clean


def test_reproducible_random_start():
    m = Tiny().eval()
    a = R.pgd(m, X, Y, 4 / 255, generator=torch.Generator().manual_seed(3))
    b = R.pgd(m, X, Y, 4 / 255, generator=torch.Generator().manual_seed(3))
    c = R.pgd(m, X, Y, 4 / 255, generator=torch.Generator().manual_seed(4))
    assert torch.equal(a, b) and not torch.equal(a, c)
    d = R.fgsm_rs(m, X, Y, 4 / 255, 5 / 255, torch.Generator().manual_seed(3))
    e = R.fgsm_rs(m, X, Y, 4 / 255, 5 / 255, torch.Generator().manual_seed(3))
    assert torch.equal(d, e)


def test_pgd_worst_case_across_restarts():
    """restarts=3 keeps, per image, the single restart that misclassifies (else max loss)."""
    m, eps = Tiny().eval(), 4 / 255
    multi = R.pgd(m, X, Y, eps, restarts=3, generator=torch.Generator().manual_seed(7))
    g = torch.Generator().manual_seed(7)  # same draws, in the same order
    singles = [R.pgd(m, X, Y, eps, restarts=1, generator=g) for _ in range(3)]
    with torch.no_grad():
        keys = []
        for s in singles:
            lg = m(s)
            keys.append((lg.argmax(1) != Y).float() * 1e6 + torch.nn.functional.cross_entropy(lg, Y, reduction="none"))
        keys = torch.stack(keys)                         # 3 x N
        best = keys.argmax(0)                            # first max, as in pgd (strict >)
        expected = torch.stack(singles)[best, torch.arange(len(Y))]
        assert torch.equal(multi, expected)
        wrong_multi = m(multi).argmax(1) != Y
        wrong_any = torch.stack([m(s).argmax(1) != Y for s in singles]).any(0)
        assert torch.equal(wrong_multi, wrong_any)


def test_attack_leaves_model_untouched():
    m = Tiny().train()
    before = {k: v.clone() for k, v in m.state_dict().items()}
    R.pgd(m, X, Y, 4 / 255, generator=torch.Generator().manual_seed(0))
    R.fgsm_rs(m, X, Y, 4 / 255, 5 / 255, torch.Generator().manual_seed(0), amp=True)  # AMP is a no-op on CPU
    assert all(p.grad is None for p in m.parameters())
    assert all(torch.equal(before[k], v) for k, v in m.state_dict().items())
    assert m.training
    res = R.evaluate_attacks(m, (X.permute(0, 2, 3, 1) * 255).round().byte().numpy(), Y.numpy(),
                             [{"method": "fgsm", "eps_255": 4}], device="cpu")
    assert m.training and res["fgsm_eps4"]["n"] == 16  # mode restored after eval-mode attacks


def test_evaluate_attacks_parts_equal_pooled_and_seeded():
    m = Tiny()
    imgs = rng.integers(0, 256, (30, 64, 64, 3), dtype=np.uint8)
    y = np.arange(30) % 9
    specs = R.protocol_grid(eps_255=(2, 4))
    pooled = R.evaluate_attacks(m, imgs, y, specs, device="cpu", batch_size=7)
    parts = [np.arange(0, 30, 2), np.arange(1, 30, 2)]
    fed = R.evaluate_attacks(m, imgs, y, specs[:2] , parts=parts, device="cpu", batch_size=7)  # FGSM: deterministic
    for k in ("fgsm_eps2", "fgsm_eps4"):
        assert fed[k]["accuracy"] == pytest.approx(pooled[k]["accuracy"])
        assert fed[k]["macro_f1"] == pytest.approx(pooled[k]["macro_f1"])
    again = R.evaluate_attacks(m, imgs, y, specs[::-1], device="cpu", batch_size=7)  # order-independent seeding
    assert again["pgd10x1_eps4"]["accuracy"] == pooled["pgd10x1_eps4"]["accuracy"]
    assert set(pooled) == {"fgsm_eps2", "fgsm_eps4", "pgd10x1_eps2", "pgd10x1_eps4"}
    assert 0 < pooled["fgsm_eps4"]["mean_confidence"] <= 1


def test_deit_input_gradient_through_resize():
    m = build_model("DEIT", pretrained=False).eval()
    x = torch.rand(2, 3, 64, 64)
    xa = R.fgsm(m, x, torch.tensor([0, 1]), 4 / 255)
    assert xa.shape == x.shape and (xa - x).abs().max() <= 4 / 255 + 1e-6 and not torch.equal(xa, x)


def test_d6_rule():
    ok = R.d6_decision({"M_FL": 0.99, "M_FL_AT": 0.975}, {"M_FL": 0.10, "M_FL_AT": 0.40}, False)
    assert ok["selected"] == "M_FL_AT"
    assert R.d6_decision({"M_FL": 0.99, "M_FL_AT": 0.965}, {"M_FL": 0.1, "M_FL_AT": 0.4}, False)["selected"] == "M_FL"
    assert R.d6_decision({"M_FL": 0.99, "M_FL_AT": 0.98}, {"M_FL": 0.10, "M_FL_AT": 0.14}, False)["selected"] == "M_FL"
    assert R.d6_decision({"M_FL": 0.99, "M_FL_AT": 0.98}, {"M_FL": 0.1, "M_FL_AT": 0.4}, True)["selected"] == "M_FL"
    edge = R.d6_decision({"M_FL": 0.99, "M_FL_AT": 0.97}, {"M_FL": 0.10, "M_FL_AT": 0.15}, False)
    assert edge["max_f1_loss"] == 0.02 and edge["min_pgd_gain"] == 0.05
    # Real E4 validation clean values (05/12/2026): the clean criterion fails whatever the PGD gain.
    real = R.d6_decision({"M_FL": 0.9936392841, "M_FL_AT": 0.9024168452}, {"M_FL": 0.0, "M_FL_AT": 1.0}, False)
    assert real["selected"] == "M_FL" and not real["clean_criterion_met"] and real["pgd_criterion_met"]
    assert real["clean_macro_f1_loss"] == pytest.approx(0.0912224389)


def test_nan_input_gradient_is_neutralised():
    class NaNGrad(torch.nn.Module):  # d/dx sqrt(x - x) = inf * 0 = NaN
        def forward(self, x):
            u = x.flatten(1)[:, :9]
            return (u - u).sqrt() + torch.arange(9.0)
    x = torch.rand(4, 3, 64, 64)
    xa = R.fgsm_rs(NaNGrad(), x, torch.zeros(4, dtype=torch.long), 4 / 255, 5 / 255, torch.Generator().manual_seed(0))
    assert torch.isfinite(xa).all() and (xa - x).abs().max() <= 4 / 255 + 1e-6


def test_fgsm_rs_eps0_is_clean_training_for_deit():
    """With eps = 0 and a model without BatchNorm (DeiT), FGSM-RS training equals clean training
    given the same random draws (the attack draws one uniform tensor per batch)."""
    from src import train as T
    images = torch.from_numpy(rng.integers(0, 256, (20, 64, 64, 3), dtype=np.uint8))
    labels = torch.arange(20) % 9

    def run(transform):
        torch.manual_seed(0)
        m = build_model("DEIT", pretrained=False)
        opt = torch.optim.SGD(m.parameters(), lr=0.01, momentum=0.9)
        T.train_one_epoch(m, opt, torch.amp.GradScaler("cuda", enabled=False), images, labels,
                          torch.Generator().manual_seed(0), 10, 1.0, False, max_steps=2, batch_transform=transform)
        return m.state_dict()

    def same_draws(model, x, y, gen):
        torch.rand(x.shape, generator=gen)
        return x

    a, b = run(R.fgsm_rs_transform(eps_255=0, amp=False)), run(same_draws)
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)


def test_catastrophic_overfitting_rule():
    assert R.select_at_checkpoint([0.20, 0.30, 0.35, 0.34])["choice"] == "last"  # drop 1 point
    r = R.select_at_checkpoint([0.20, 0.35, 0.36, 0.05])
    assert r["choice"] == "best_pgd" and r["best_round"] == 3 and r["drop"] == pytest.approx(0.31)
    assert R.select_at_checkpoint([0.30, 0.30, 0.25])["choice"] == "last"  # exactly 5 points: not more than 5
    assert R.select_at_checkpoint([0.31, 0.31, 0.25])["best_round"] == 1  # first maximum, as saved in best_pgd.pt


def test_consistency_checks_are_warnings():
    res = {"fgsm_eps4": {"accuracy": 0.3}, "pgd10x1_eps2": {"accuracy": 0.5},
           "pgd10x1_eps4": {"accuracy": 0.4}, "pgd10x1_eps8": {"accuracy": 0.45}}
    c = R.consistency_checks(res)
    assert c == {"pgd_le_fgsm_at_4": False, "pgd_non_increasing": False}


# ----------------------------- FedAvg integration ----------------------------- #

N_TR, N_VA = 72, 27
TRAIN = (rng.integers(0, 256, (N_TR, 64, 64, 3), dtype=np.uint8), np.arange(N_TR) % 9)
VAL = (rng.integers(0, 256, (N_VA, 64, 64, 3), dtype=np.uint8), np.arange(N_VA) % 9)
PART = D.make_partition(TRAIN[1], VAL[1], "DIR05", k=4, seed=0, min_train=5)
CFG = {"model": "R18", "lr": 0.01, "rounds": 2, "batch_size": 8, "pretrained": False, "seed": 0}
ADV = {"method": "fgsm_rs", "eps_255": 4, "alpha_factor": 1.25, "amp": True,
       "monitor_n": 10, "monitor_steps": 2, "monitor_seed": 0}


def _w(path):
    return torch.load(path, weights_only=False)["model"]


def test_clean_fedavg_unchanged_by_adv_option(tmp_path):
    a = FL.run_fedavg(CFG, TRAIN, VAL, PART, "a", tmp_path, tmp_path, "cpu", max_steps_per_epoch=1)
    b = FL.run_fedavg({**CFG, "adv": None}, TRAIN, VAL, PART, "b", tmp_path, tmp_path, "cpu", max_steps_per_epoch=1)
    wa, wb = _w(tmp_path / "a" / "last.pt"), _w(tmp_path / "b" / "last.pt")
    assert all(torch.equal(wa[k], wb[k]) for k in wa)
    assert "monitor" not in a["history"][0] and not (tmp_path / "a" / "best_pgd.pt").exists()
    assert "monitor_best_round" not in a


def test_old_checkpoint_without_adv_key_resumes(tmp_path):
    FL.run_fedavg(CFG, TRAIN, VAL, PART, "old", tmp_path, tmp_path, "cpu", stop_after_round=1, max_steps_per_epoch=1)
    ck = tmp_path / "old" / "last.pt"
    st = torch.load(ck, weights_only=False)
    del st["config"]["adv"]  # as written by the E2 code
    torch.save(st, ck)
    s = FL.run_fedavg(CFG, TRAIN, VAL, PART, "old", tmp_path, tmp_path, "cpu", max_steps_per_epoch=1)
    assert s["status"] == "complete" and s["resumed_from_round"] == 1


def test_adversarial_fedavg_monitor_best_and_resume(tmp_path):
    cfg = {**CFG, "adv": ADV}
    a = FL.run_fedavg(cfg, TRAIN, VAL, PART, "at", tmp_path / "x", tmp_path / "r", "cpu",
                      stop_after_round=1, max_steps_per_epoch=1)
    assert a["history"][0]["monitor"]["n"] == 10 and a["history"][0]["monitor"]["best_so_far"]
    b = FL.run_fedavg(cfg, TRAIN, VAL, PART, "at", tmp_path / "x", tmp_path / "r", "cpu", max_steps_per_epoch=1)
    ref = FL.run_fedavg(cfg, TRAIN, VAL, PART, "ref", tmp_path / "y", tmp_path / "r", "cpu", max_steps_per_epoch=1)
    assert b["status"] == "complete" and b["resumed_from_round"] == 1
    wa, wr = _w(tmp_path / "x" / "at" / "last.pt"), _w(tmp_path / "y" / "ref" / "last.pt")
    assert all(torch.allclose(wa[k].float(), wr[k].float(), atol=1e-6) for k in wa)
    assert b["monitor_pgd_accuracy"] == ref["monitor_pgd_accuracy"] and len(b["monitor_pgd_accuracy"]) == 2
    best = torch.load(tmp_path / "x" / "at" / "best_pgd.pt", weights_only=False)
    assert best["round"] == b["monitor_best_round"]
    clean = FL.run_fedavg(CFG, TRAIN, VAL, PART, "cl", tmp_path / "z", tmp_path / "r", "cpu", max_steps_per_epoch=1)
    wc = _w(tmp_path / "z" / "cl" / "last.pt")
    assert any(not torch.equal(wc[k], wa[k]) for k in wc)  # adversarial training changes the weights
    with pytest.raises(ValueError):  # resume refused if the adversarial configuration changes
        FL.run_fedavg({**cfg, "adv": {**ADV, "eps_255": 8}}, TRAIN, VAL, PART, "at", tmp_path / "x", tmp_path / "r", "cpu",
                      max_steps_per_epoch=1)
    assert json.loads((tmp_path / "r" / "at.json").read_text())["config"]["adv"] == ADV


def test_attack_test_lock(tmp_path):
    m = Tiny()
    imgs = rng.integers(0, 256, (12, 64, 64, 3), dtype=np.uint8)
    y = np.arange(12) % 9
    ck = tmp_path / "w.pt"
    ck.write_bytes(b"weights")
    freeze, log = tmp_path / "freeze.json", tmp_path / "log.csv"
    specs = R.protocol_grid(eps_255=(4,))
    with pytest.raises(PermissionError):
        R.evaluate_test_attacks("E4-ATK-x", m, imgs, y, specs, "c", freeze, log, ck, "cpu")
    Ev.freeze("E4-ATK-x", {"checkpoint_sha256": Ev.sha256_file(ck), "attack_config": specs}, "c", freeze)
    with pytest.raises(PermissionError):  # attack configuration differs from the freeze
        R.evaluate_test_attacks("E4-ATK-x", m, imgs, y, R.protocol_grid(eps_255=(8,)), "c", freeze, log, ck, "cpu")
    other = tmp_path / "o.pt"
    other.write_bytes(b"other")
    with pytest.raises(PermissionError):  # checkpoint differs
        R.evaluate_test_attacks("E4-ATK-x", m, imgs, y, specs, "c", freeze, log, other, "cpu")
    assert not log.exists()
    res = R.evaluate_test_attacks("E4-ATK-x", m, imgs, y, specs, "c", freeze, log, ck, "cpu")
    rows = log.read_text().strip().splitlines()
    assert len(rows) == 2 and rows[1].split(",")[1] == "E4-ATK-x" and rows[1].split(",")[5] == ""
    assert f"{res['pgd10x1_eps4']['accuracy']:.6f}" == rows[1].split(",")[3]
    with pytest.raises(PermissionError):  # single access
        R.evaluate_test_attacks("E4-ATK-x", m, imgs, y, specs, "c", freeze, log, ck, "cpu")
