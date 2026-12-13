"""CPU tests of src/explain.py (E6). Random weights and synthetic data only: no checkpoint, no test set."""

import csv
import json

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import explain as ex
from src.evaluate import freeze, logged_runs, sha256_file
from src.models import build_model, set_fused_attention


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

class _Backbone(nn.Module):
    """Tiny stand-in with a `layer4` (7x7 activations) so that Grad-CAM and run_variant run in milliseconds."""

    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(7)
        self.layer4 = nn.Conv2d(3, 8, 3, padding=1)
        self.fc = nn.Linear(8, 9)

    def forward(self, x):
        return self.fc(F.relu(self.layer4(self.pool(x))).mean((2, 3)))


class Tiny(nn.Module):
    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.backbone = _Backbone()

    def forward(self, x):
        return self.backbone(x)


def _images(n, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (n, 64, 64, 3), dtype=np.uint8)


def _stochastic(shape, seed):
    a = torch.rand(*shape, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    return a / a.sum(-1, keepdim=True)


# --------------------------------------------------------------------------- #
# Basic helpers, Grad-CAM
# --------------------------------------------------------------------------- #

def test_k_pixels_and_upsample():
    assert [ex.k_pixels(f) for f in ex.FRACTIONS] == [410, 1024, 2048]
    up = ex.upsample(np.full((2, 7, 7), 3.0))
    assert up.shape == (2, 64, 64) and np.allclose(up, 3.0)
    x = ex.to_float(_images(2))
    assert x.shape == (2, 3, 64, 64) and x.dtype == torch.float32 and 0 <= x.min() and x.max() <= 1


def test_gradcam_r18_shapes_targets_and_no_side_effect():
    torch.manual_seed(0)
    model = build_model("R18", pretrained=False).eval()
    before = ex.state_sha256(model)
    x = ex.to_float(_images(4))
    out = ex.gradcam(model, x)
    assert out["maps"].shape == (4, 7, 7) and np.isfinite(out["maps"]).all() and (out["maps"] >= 0).all()
    assert np.array_equal(out["target"], out["logits"].argmax(1).numpy())
    forced = ex.gradcam(model, x, target=[3, 3, 3, 3])
    assert (forced["target"] == 3).all()
    assert ex.state_sha256(model) == before and all(p.grad is None for p in model.parameters())
    assert not model.training


def test_gradcam_constant_and_nonfinite_maps():
    model = Tiny().eval()
    with torch.no_grad():
        model.backbone.fc.weight.zero_()          # zero gradient -> constant (all-zero) map
    out = ex.gradcam(model, ex.to_float(_images(2)))
    assert out["constant"].all() and (out["maps"] == 0).all()

    model = Tiny().eval()
    h = model.backbone.layer4.register_forward_hook(lambda m, i, o: o * float("nan"))
    try:
        out = ex.gradcam(model, ex.to_float(_images(2)))
    finally:
        h.remove()
    assert (out["n_nonfinite"] > 0).all() and np.isfinite(out["maps"]).all() and out["constant"].all()


# --------------------------------------------------------------------------- #
# Attention, rollout, entropy
# --------------------------------------------------------------------------- #

def test_rollout_hand_computed_three_layers():
    atts = [_stochastic((1, 2, 4, 4), s) for s in (1, 2, 3)]

    def layer(w):
        a = 0.5 * w[0].mean(0) + 0.5 * torch.eye(4, dtype=torch.float64)
        return a / a.sum(-1, keepdim=True)

    A1, A2, A3 = (layer(w) for w in atts)
    expected = (A3 @ A2 @ A1).numpy()
    got = ex.rollout_from_attentions(atts)[0]
    assert np.allclose(got, expected, atol=1e-12)
    assert not np.allclose(got, (A1 @ A2 @ A3).numpy())  # the order matters
    assert np.allclose(got.sum(-1), 1.0)


def test_attention_analysis_deit_parity_rollout_and_rows():
    torch.manual_seed(0)
    model = build_model("DEIT", pretrained=False).eval()
    x = ex.to_float(_images(2))
    set_fused_attention(model, True)
    with torch.no_grad():
        fused = model(x)
    out = ex.attention_analysis(model, x, keep_full=True)
    assert out["parity_max_abs"] < 1e-5 and out["n_prefix"] == 1
    assert torch.allclose(out["logits"], fused, atol=1e-5)
    assert out["cls_rows"].shape == (2, 12, 3, 197) and np.allclose(out["cls_rows"].sum(-1), 1.0)
    assert out["rollout"].shape == (2, 14, 14) and (out["rollout"] > 0).all()
    ref = ex.rollout_from_attentions(out["full"])[:, 0, 1:].reshape(2, 14, 14)
    assert np.allclose(out["rollout"], ref, atol=1e-12)


def test_entropy_known_distributions():
    rows = np.zeros((3, 197))
    rows[0, 1:] = 1 / 196                       # uniform over patches, no CLS mass
    rows[1, 5] = 1.0                            # one-hot on a patch
    rows[2, 0], rows[2, 1:] = 0.5, 0.5 / 196    # half on CLS, uniform on patches
    e = ex.attention_entropy(rows)
    assert np.allclose(e["entropy"], [np.log(196), 0.0, np.log(196)])
    assert np.allclose(e["entropy_norm"], [1.0, 0.0, 1.0])
    assert np.allclose(e["cls_self_mass"], [0.0, 0.0, 0.5])
    full = -(0.5 * np.log(0.5) + 0.5 * np.log(0.5 / 196))
    assert np.allclose(e["entropy_full_row"], [np.log(196), 0.0, full])


# --------------------------------------------------------------------------- #
# Deletion
# --------------------------------------------------------------------------- #

def test_delete_pixels_exact_count_and_fill():
    x = ex.to_float(_images(1))[0]
    x0 = x.clone()
    mean = x.reshape(3, -1).mean(1)
    order = ex.random_orders(7)[0]
    for k in (410, 1024, 2048):
        out = ex.delete_pixels(x, order[:k])
        changed = (out != x).any(0).reshape(-1).numpy()
        assert changed.sum() == k and set(np.flatnonzero(changed)) == set(order[:k].tolist())
        assert torch.allclose(out.reshape(3, -1)[:, order[:k]], mean[:, None].expand(-1, k))
    assert torch.equal(x, x0)


def test_random_orders_reproducible_shared_and_nested():
    a, b = ex.random_orders(11), ex.random_orders(11)
    assert len(a) == 5 and all(np.array_equal(u, v) for u, v in zip(a, b))
    assert all(np.array_equal(np.sort(o), np.arange(4096)) for o in a)
    assert not np.array_equal(a[0], a[1]) and not np.array_equal(a[0], ex.random_orders(12)[0])
    assert set(a[0][:410]) <= set(a[0][:1024]) <= set(a[0][:2048])


def test_guided_order_and_ties():
    flat = np.zeros((64, 64))
    o1, o2 = ex.guided_order(flat, 3), ex.guided_order(flat, 3)
    assert np.array_equal(o1, o2) and np.array_equal(o1, np.argsort(ex.tiebreak_rank(3)))
    assert not np.array_equal(o1, ex.guided_order(flat, 4))
    assert ex.tie_straddles_cut(flat, o1, 410)
    distinct = np.random.default_rng(0).permutation(4096).reshape(64, 64).astype(float)
    od = ex.guided_order(distinct, 3)
    assert np.array_equal(distinct.reshape(-1)[od], np.arange(4095, -1, -1))
    assert not ex.tie_straddles_cut(distinct, od, 410)


def test_deletion_scores_fixed_target():
    model = Tiny().eval()
    x = ex.to_float(_images(2))
    maps64 = np.random.default_rng(1).random((2, 64, 64))
    targets, labels, ids, T = np.array([4, 7]), np.array([4, 0]), np.array([10, 20]), 1.3
    d = ex.deletion_scores(model, x, maps64, targets, labels, ids, T)
    assert d["guided_p"].shape == (3, 2) and d["random_p"].shape == (3, 5, 2)
    for i in range(2):
        xg = ex.delete_pixels(x[i], ex.guided_order(maps64[i], ids[i])[:1024])
        xr = ex.delete_pixels(x[i], ex.random_orders(ids[i])[2][:2048])
        with torch.no_grad():
            pg = torch.softmax(model(xg[None]).double() / T, 1)[0]
            pr = torch.softmax(model(xr[None]).double() / T, 1)[0]
        assert np.isclose(d["guided_p"][1, i], pg[targets[i]].item(), atol=1e-6)   # target fixed, not re-argmaxed
        assert np.isclose(d["random_p"][2, 2, i], pr[targets[i]].item(), atol=1e-6)
        assert d["guided_correct"][1, i] == (pg.argmax().item() == labels[i])


# --------------------------------------------------------------------------- #
# Sanity check, statistics
# --------------------------------------------------------------------------- #

def test_randomized_copy_leaves_trained_model_unchanged():
    torch.manual_seed(123)
    trained = build_model("R18", pretrained=False).eval()
    with torch.no_grad():
        trained.backbone.bn1.running_mean.fill_(0.3)
    before, rng = ex.state_sha256(trained), torch.get_rng_state()
    rnd = ex.randomized_copy("R18")
    assert rnd is not trained and ex.state_sha256(trained) == before
    assert ex.state_sha256(rnd) != before and ex.state_sha256(rnd) == ex.state_sha256(ex.randomized_copy("R18"))
    assert torch.equal(torch.get_rng_state(), rng)
    assert (rnd.backbone.bn1.running_mean == 0).all() and (rnd.backbone.bn1.running_var == 1).all()
    assert not rnd.training


def test_randomized_copy_has_no_pretrained_weights(monkeypatch):
    calls = []
    real = ex.build_model
    monkeypatch.setattr(ex, "build_model", lambda name, pretrained=True: calls.append((name, pretrained)) or real(name, pretrained=pretrained))
    ex.randomized_copy("R18")
    assert calls == [("R18", False)]


def test_random_deletion_positions_identical_across_models(monkeypatch):
    seen = {}
    real = ex.delete_pixels
    for seed in (0, 1):
        seen[seed] = []
        monkeypatch.setattr(ex, "delete_pixels", lambda x, pos, s=seed: seen[s].append(np.array(pos)) or real(x, pos))
        x = ex.to_float(_images(2))
        maps64 = np.random.default_rng(seed + 10).random((2, 64, 64))  # different relevance maps per model
        ex.deletion_scores(Tiny(seed).eval(), x, maps64, np.array([0, 1]), np.array([0, 1]), np.array([5, 9]), 1.0)
    per_image = 3 * (1 + ex.N_RANDOM)
    for i in range(2):
        a, b = seen[0][i * per_image:(i + 1) * per_image], seen[1][i * per_image:(i + 1) * per_image]
        assert all(np.array_equal(u, v) for u, v in zip(a[3:], b[3:]))   # random orders: same positions
        assert not np.array_equal(a[1], b[1])                            # guided orders follow each model's map


def test_spearman_and_bootstrap():
    a = np.arange(10.0)
    assert ex.spearman(a, a) == pytest.approx(1.0) and ex.spearman(a, -a) == pytest.approx(-1.0)
    assert np.isnan(ex.spearman(a, np.ones(10))) and np.isnan(ex.spearman(a, np.r_[a[:-1], np.nan]))
    assert ex.spearman([1, 1, 2], [1, 2, 3]) == pytest.approx(np.corrcoef([1.5, 1.5, 3], [1, 2, 3])[0, 1])
    b1, b2 = ex.bootstrap_mean([1.0, 2.0, np.nan, 3.0]), ex.bootstrap_mean([1.0, 2.0, np.nan, 3.0])
    assert b1 == b2 and b1["n"] == 3 and b1["mean"] == pytest.approx(2.0)
    assert b1["ci95"][0] <= 2.0 <= b1["ci95"][1]
    assert ex.bootstrap_mean([np.nan])["mean"] is None


def _sanity(rho, trained_const=None, random_const=None):
    n = len(rho)
    return ({"spearman_native": np.asarray(rho, float), "spearman_64": np.asarray(rho, float),
             "random_constant": np.zeros(n, bool) if random_const is None else random_const,
             "random_n_nonfinite": np.zeros(n, int)},
            np.zeros(n, bool) if trained_const is None else trained_const)


def test_h6b_rule_uses_absolute_spearman_and_minimum_pairs():
    assert ex.h6b_status(0.49, 100) == "supported" and ex.h6b_status(0.5, 100) == "not_supported"  # strict
    assert ex.h6b_status(0.1, 79) == "insufficient_pairs" and ex.h6b_status(None, 100) == "insufficient_pairs"
    rng = np.random.default_rng(0)
    # strong negative correlations: the signed CI is far below 0.5, but H6b must not be supported
    s = ex.sanity_summary(*_sanity(-0.9 + 0.02 * rng.standard_normal(100)))
    assert s["spearman_native"]["ci95"][1] < 0.5 and s["abs_spearman_native"]["mean"] > 0.85
    assert s["H6b_status"] == "not_supported"
    # positive and negative correlations cancel in the signed mean, not in the mean |rho|
    s = ex.sanity_summary(*_sanity(np.r_[np.full(50, 0.8), np.full(50, -0.8)]))
    assert abs(s["spearman_native"]["mean"]) < 1e-12 and s["spearman_native"]["median"] == pytest.approx(0.0)
    assert s["abs_spearman_native"]["mean"] == pytest.approx(0.8) and s["H6b_status"] == "not_supported"
    # weak correlations on 100 usable pairs: supported
    s = ex.sanity_summary(*_sanity(0.1 * rng.standard_normal(100)))
    assert s["H6b_status"] == "supported" and s["n_used"] == 100 and s["n_undefined"] == 0
    # weak but too few usable pairs (constant maps): not demonstrated, counts reported
    rho = 0.1 * rng.standard_normal(100)
    rho[:21] = np.nan
    tc, rc = np.zeros(100, bool), np.zeros(100, bool)
    tc[:5], rc[5:21] = True, True
    s = ex.sanity_summary(*_sanity(rho, tc, rc))
    assert (s["n_used"], s["n_undefined"], s["n_constant_trained"], s["n_constant_random"]) == (79, 21, 5, 16)
    assert s["H6b_status"] == "insufficient_pairs" and s["abs_spearman_native"]["n"] == 79


# --------------------------------------------------------------------------- #
# Selection rules
# --------------------------------------------------------------------------- #

def _labels():
    return np.random.default_rng(5).permutation(np.repeat(np.arange(9), 130))


def test_e6_sample_and_sanity_positions():
    y = _labels()
    s = ex.e6_sample(y)
    assert len(s) == 900 and len(set(s)) == 900 and np.array_equal(s, ex.e6_sample(y))
    assert all((y[s[c * 100:(c + 1) * 100]] == c).all() for c in range(9))
    assert all(np.all(np.diff(s[c * 100:(c + 1) * 100]) > 0) for c in range(9))
    with pytest.raises(ValueError):
        ex.e6_sample(np.r_[y[y != 2], np.full(50, 2)])
    p = ex.sanity_positions(900)
    assert len(p) == 100 and len(set(p)) == 100 and np.all(np.diff(p) > 0) and p.max() < 900
    assert np.array_equal(p, ex.sanity_positions(900))


def test_plate_selection_rule():
    y = _labels()
    s = ex.e6_sample(y)
    z = np.full((len(y), 9), -5.0)
    z[np.arange(len(y)), y] = 10.0                       # all correct and confident
    cls0 = s[y[s] == 0]
    z[cls0[3]] = 0.0
    z[cls0[3], 1] = 10.0                                 # class 0: first error at sample position 3
    cls1 = s[y[s] == 1]
    z[cls1[2], 1] = 0.5                                  # class 1: no error, first flagged at position 2
    tau = {"threshold_bin": 9968, "bins": 10000}
    plate = ex.plate_selection(s, y, z, 1.0, tau)
    assert len(plate) == 18 and plate == ex.plate_selection(s, y, z, 1.0, tau)
    assert plate[0] == {"index": int(cls0[3]), "class": 0, "category": "error_Mstar"}
    assert plate[1] == {"index": int(cls0[0]), "class": 0, "category": "correct_accepted_Mstar"}
    assert plate[2] == {"index": int(cls1[2]), "class": 1, "category": "flagged_Mstar"}
    assert plate[4]["index"] == int(s[y[s] == 2][0]) and plate[5]["index"] == int(s[y[s] == 2][1])
    assert [p["class"] for p in plate] == [c for c in range(9) for _ in range(2)]


# --------------------------------------------------------------------------- #
# run_variant: end to end, lock, resume
# --------------------------------------------------------------------------- #

SPEC = {"method": "gradcam", "model": "TINY", "source_run": "E1-R18-s0"}


@pytest.fixture
def tiny_env(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "randomized_copy", lambda name, seed=0, device="cpu": Tiny(seed=99).eval().to(device))
    ckpt = tmp_path / "last.pt"
    ckpt.write_bytes(b"frozen checkpoint")
    sha = sha256_file(ckpt)
    fz, log = tmp_path / "freeze.json", tmp_path / "test_log.csv"
    freeze("E6-TINY", {"checkpoint_sha256": sha}, "abc", fz)
    imgs, y = _images(30), np.arange(30) % 9
    kw = dict(spec=SPEC, model=Tiny().eval(), T=1.25, images_u8=imgs, labels=y, sample=np.arange(0, 18),
              sanity_pos=np.array([0, 5, 9]), plate_pos=np.array([1, 2]), out_dir=tmp_path / "out", commit="abc",
              config_sha256=ex.config_sha256(), checkpoint_sha256=sha, freeze_path=fz, log_path=log,
              checkpoint_path=ckpt)
    return kw, tmp_path


def _log_rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_run_variant_locked_end_to_end_and_repeat(tiny_env):
    kw, tmp = tiny_env
    res = ex.run_variant("E6-TINY", **kw)
    assert res["n_images"] == 18 and set(res["deletion"]) == {"10", "25", "50"}
    assert res["deletion"]["25"]["k_pixels"] == 1024 and res["sanity"]["n"] == 3
    assert isinstance(res["H6a_supported"], bool) and isinstance(res["H6b_supported"], bool)
    assert res["H6b_status"] == "insufficient_pairs" and not res["H6b_supported"]   # 3 pairs < 80
    assert {"n_used", "n_constant_trained", "n_constant_random", "abs_spearman_native"} <= set(res["sanity"])
    rows = _log_rows(kw["log_path"])
    assert [r["run_id"] for r in rows] == ["E6-TINY"] and rows[0]["checkpoint_sha256"] == kw["checkpoint_sha256"]
    man = json.load(open(tmp / "out" / "E6-TINY" / "manifest.json", encoding="utf-8"))
    assert set(man["stages"]) == {"maps", "deletion", "sanity"} and "result_sha256" in man
    # logged with a saved result: returned from disk, nothing recomputed, no second log line
    called = []
    again = ex.run_variant("E6-TINY", **{**kw, "stage_hook": called.append})
    assert again == json.loads(json.dumps(res)) and called == [] and len(_log_rows(kw["log_path"])) == 1
    # logged without a saved result: refused
    (tmp / "out" / "E6-TINY" / "result.json").unlink()
    with pytest.raises(PermissionError):
        ex.run_variant("E6-TINY", **kw)


def test_run_variant_sanity_uses_same_gradcam_target(tiny_env, monkeypatch):
    kw, tmp = tiny_env
    calls = []
    real = ex.gradcam
    monkeypatch.setattr(ex, "gradcam", lambda model, x, target=None: calls.append(None if target is None else np.asarray(target)) or real(model, x, target))
    ex.run_variant("E6-TINY", **{**kw, "locked": False})
    with np.load(tmp / "out" / "E6-TINY" / "maps.npz") as z:
        trained_target = z["target"]
    assert calls[0] is None                                              # trained model: predicted class
    assert np.array_equal(calls[-1], trained_target[kw["sanity_pos"]])   # randomised model: same class


def test_run_variant_refuses_unfrozen_and_wrong_checkpoint(tiny_env):
    kw, tmp = tiny_env
    with pytest.raises(PermissionError):
        ex.run_variant("E6-OTHER", **kw)
    assert not (tmp / "out" / "E6-OTHER" / "manifest.json").exists()
    bad = tmp / "bad.pt"
    bad.write_bytes(b"another checkpoint")
    with pytest.raises(PermissionError):
        ex.run_variant("E6-TINY", **{**kw, "checkpoint_path": bad})
    with pytest.raises(PermissionError):
        ex.run_variant("E6-TINY", **{**kw, "checkpoint_sha256": "0" * 64})
    assert "E6-TINY" not in logged_runs(kw["log_path"])
    assert not (tmp / "out" / "E6-TINY" / "maps.npz").exists()


def test_run_variant_resume_after_interruption(tiny_env):
    kw, tmp = tiny_env

    def stop_at_deletion(name):
        if name == "deletion":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ex.run_variant("E6-TINY", **{**kw, "stage_hook": stop_at_deletion})
    d = tmp / "out" / "E6-TINY"
    assert (d / "maps.npz").exists() and not (d / "deletion.npz").exists()
    assert "E6-TINY" not in logged_runs(kw["log_path"])
    maps_sha = sha256_file(d / "maps.npz")
    # a changed configuration cannot reuse the saved stage
    with pytest.raises(PermissionError):
        ex.run_variant("E6-TINY", **{**kw, "T": 1.0})
    called = []
    ex.run_variant("E6-TINY", **{**kw, "stage_hook": called.append})
    assert called == ["deletion", "sanity"] and sha256_file(d / "maps.npz") == maps_sha
    assert len(_log_rows(kw["log_path"])) == 1
    # the resumed result equals an uninterrupted run
    fresh = ex.run_variant("E6-TINY", **{**kw, "out_dir": tmp / "fresh", "locked": False})
    res = json.load(open(d / "result.json", encoding="utf-8"))
    for k in ("deletion", "sanity", "H6a_supported", "accuracy_intact_sample"):
        assert res[k] == json.loads(json.dumps(fresh[k]))


def test_run_variant_refuses_tampered_stage(tiny_env):
    kw, tmp = tiny_env

    def stop_at_sanity(name):
        if name == "sanity":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ex.run_variant("E6-TINY", **{**kw, "stage_hook": stop_at_sanity})
    p = tmp / "out" / "E6-TINY" / "deletion.npz"
    with np.load(p) as z:
        arrays = {k: z[k] for k in z.files}
    arrays["guided_p"] = arrays["guided_p"] + 0.1
    np.savez_compressed(p, **arrays)
    with pytest.raises(PermissionError):
        ex.run_variant("E6-TINY", **kw)
    assert "E6-TINY" not in logged_runs(kw["log_path"])


def test_run_variant_refuses_missing_stage_file(tiny_env):
    kw, tmp = tiny_env

    def stop_at_sanity(name):
        if name == "sanity":
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        ex.run_variant("E6-TINY", **{**kw, "stage_hook": stop_at_sanity})
    (tmp / "out" / "E6-TINY" / "maps.npz").unlink()          # recorded in the manifest, then lost
    called = []
    with pytest.raises(FileNotFoundError):
        ex.run_variant("E6-TINY", **{**kw, "stage_hook": called.append})
    assert called == [] and "E6-TINY" not in logged_runs(kw["log_path"])


def test_run_variant_saved_but_not_logged_is_logged_once(tiny_env):
    kw, tmp = tiny_env
    res = ex.run_variant("E6-TINY", **{**kw, "locked": False})   # simulates a crash between save and log
    assert not kw["log_path"].exists()
    called = []
    again = ex.run_variant("E6-TINY", **{**kw, "stage_hook": called.append})
    assert called == [] and again == json.loads(json.dumps(res))
    assert [r["run_id"] for r in _log_rows(kw["log_path"])] == ["E6-TINY"]


@pytest.mark.parametrize("name,method", [("R18", "gradcam"), ("DEIT", "rollout")])
def test_run_variant_real_architectures_small(tmp_path, name, method):
    torch.manual_seed(1)
    model = build_model(name, pretrained=False).eval()
    res = ex.run_variant(f"E6-{name}", {"method": method, "model": name, "source_run": name}, model, 1.1,
                         _images(4), np.array([0, 1, 2, 3]), np.arange(3), np.array([0, 2]), np.array([1]),
                         tmp_path, "abc", ex.config_sha256(), "x" * 64, locked=False)
    assert res["n_images"] == 3 and res["sanity"]["n"] == 2
    if method == "rollout":
        assert res["attention"]["parity_max_abs"] < 1e-5
        assert np.array(res["attention"]["entropy_layer_head_mean"]).shape == (12, 3)
        assert isinstance(res["H6c_supported"], bool)
        with np.load(tmp_path / f"E6-{name}" / "maps.npz") as z:
            assert z["maps_native"].shape == (3, 14, 14) and z["cls_rows_plate"].shape == (1, 12, 3, 197)
    else:
        assert "H6c_supported" not in res and "attention" not in res   # H6c applies to DeiT variants only
        with np.load(tmp_path / f"E6-{name}" / "maps.npz") as z:
            assert z["maps_native"].shape == (3, 7, 7)


def test_paired_comparison_and_config():
    rng = np.random.default_rng(0)
    m = {"p0_target": rng.random(6), "maps_native": rng.random((6, 7, 7))}
    d = {"guided_p": rng.random((3, 6)), "random_p": rng.random((3, 5, 6))}
    out = ex.paired_variant_comparison(m, d, m, d)
    assert out["effect_difference"]["mean"] == pytest.approx(0.0) and out["map_spearman"]["mean"] == pytest.approx(1.0)
    assert ex.config_sha256() == ex.config_sha256(json.loads(json.dumps(ex.E6_CONFIG)))
    assert ex.E6_CONFIG["deletion"]["k_pixels"] == [410, 1024, 2048]


# --------------------------------------------------------------------------- #
# Device handling and the CPU/GPU comparison (CUDA tests run on the Colab T4 only)
# --------------------------------------------------------------------------- #

def _stages(run_dir):
    out = {}
    for s in ("maps", "deletion", "sanity"):
        with np.load(run_dir / f"{s}.npz") as z:
            out[s] = {k: z[k] for k in z.files}
    return out


def _tiny_run(tmp_path, name, device="cpu", seed=1):
    torch.manual_seed(seed)
    model = build_model(name, pretrained=False).eval().to(device)
    method = "gradcam" if name == "R18" else "rollout"
    ex.run_variant(f"E6-{name}", {"method": method, "model": name, "source_run": name}, model, 1.1, _images(6),
                   np.arange(6) % 9, np.arange(6), np.array([0, 2, 4]), np.array([1, 3]), tmp_path, "abc",
                   ex.config_sha256(), "x" * 64, locked=False)
    return _stages(tmp_path / f"E6-{name}"), method


def test_device_label_fp32_check_and_tolerances_outside_config():
    assert ex.device_label("cpu") == "cpu"
    ex.check_fp32("cpu")                                          # no-op on CPU
    assert ex.config_sha256() == "7c1d4e10df9211fb284c93e1771e8123ae2969766ddb5bacd77037295d9d4326"  # frozen E6_CONFIG
    assert "E6_GPU_TOLERANCES" not in json.dumps(ex.E6_CONFIG)
    assert ex.E6_GPU_TOLERANCES["gpu_repeat_bitwise_identical"] and ex.E6_GPU_TOLERANCES["parity_max_abs"] == 1e-5


def test_manifest_records_device(tiny_env):
    kw, tmp = tiny_env
    ex.run_variant("E6-TINY", **{**kw, "locked": False})
    man = json.load(open(tmp / "out" / "E6-TINY" / "manifest.json", encoding="utf-8"))
    assert man["ident"]["device"] == "cpu"


@pytest.mark.parametrize("name", ["R18", "DEIT"])
def test_compare_runs_identical_and_perturbed(tmp_path, name):
    ref, method = _tiny_run(tmp_path / "a", name)
    same, _ = _tiny_run(tmp_path / "b", name)
    assert ex.stages_bitwise_identical(ref, same)["identical"]
    out = ex.compare_runs(ref, same, method)
    assert out["passed"] and all(c["pass"] for c in out["checks"].values())
    if method == "rollout":
        assert {"entropy_max_abs", "parity_max_abs", "cls_rows_plate_max_abs"} <= set(out["checks"])
    bad = {s: {k: v.copy() for k, v in d.items()} for s, d in same.items()}
    bad["deletion"]["random_p"] = bad["deletion"]["random_p"] + 2e-3          # beyond 1e-3
    bad["maps"]["target"] = (bad["maps"]["target"] + 1) % 9
    res = ex.compare_runs(ref, bad, method)
    assert not res["passed"]
    assert not res["checks"]["random_p_max_abs"]["pass"] and not res["checks"]["targets_identical"]["pass"]
    assert res["checks"]["p0_target_max_abs"]["pass"]
    diff = ex.stages_bitwise_identical(ref, bad)
    assert not diff["identical"] and "deletion.random_p" in diff["differing_arrays"]


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available (runs on the Colab T4)")


@cuda
def test_cuda_fp32_settings_and_refusal():
    s = ex.cuda_fp32_settings()
    assert not s["matmul_allow_tf32"] and not s["cudnn_allow_tf32"] and s["cudnn_deterministic"] and not s["cudnn_benchmark"]
    ex.check_fp32("cuda")
    torch.backends.cudnn.allow_tf32 = True
    with pytest.raises(RuntimeError):
        ex.check_fp32("cuda")
    ex.cuda_fp32_settings()


@cuda
def test_cuda_randomized_copy_has_cpu_weights():
    cpu = ex.randomized_copy("R18")
    gpu = ex.randomized_copy("R18", device="cuda")
    assert ex.model_device(gpu).type == "cuda" and ex.state_sha256(cpu) == ex.state_sha256(gpu)


@cuda
@pytest.mark.parametrize("name", ["R18", "DEIT"])
def test_cuda_run_matches_cpu_within_tolerance_and_repeats(tmp_path, name):
    ex.cuda_fp32_settings()
    ref, method = _tiny_run(tmp_path / "cpu", name)
    g1, _ = _tiny_run(tmp_path / "g1", name, device="cuda")
    g2, _ = _tiny_run(tmp_path / "g2", name, device="cuda")
    out = ex.compare_runs(ref, g1, method)
    assert out["passed"], {k: v for k, v in out["checks"].items() if not v["pass"]}
    assert ex.stages_bitwise_identical(g1, g2)["identical"]
    man = json.load(open(tmp_path / "g1" / f"E6-{name}" / "manifest.json", encoding="utf-8"))
    assert man["ident"]["device"].startswith("cuda:")
