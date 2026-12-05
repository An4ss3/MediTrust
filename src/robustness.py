"""Adversarial robustness for MediTrust, experiment E4 (protocol E4; cahier des charges D5, D6).

Threat model: white-box, L-infinity, untargeted, on the 64x64 image in [0, 1]; gradients flow
through the resize and normalisation inside `MediTrustModel`. Epsilons are given as integers
k meaning k/255. Evaluation attacks run in FP32 with the model in eval mode; FGSM-RS for
adversarial training may run under AMP (only the sign of the input gradient is used, and the
loss is scaled before the gradient to avoid fp16 underflow). Input gradients are taken with
`torch.autograd.grad`, so model parameter gradients are never touched by an attack.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from src.evaluate import merge_stats, metrics_from_stats, sufficient_stats

EVAL_EPS_255 = (1, 2, 4, 8)   # plus eps = 0 (clean, from frozen predictions) and the 16/255 control
CONTROL_EPS_255 = 16
TRAIN_EPS_255 = 4
AMP_LOSS_SCALE = 2.0 ** 12


def _input_grad(model, x, y, amp: bool):
    """Sign-safe gradient of the summed cross-entropy w.r.t. the input x (not the parameters)."""
    x = x.detach().requires_grad_(True)
    use_amp = amp and x.device.type == "cuda"
    with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
        loss = F.cross_entropy(model(x), y, reduction="sum")
    if use_amp:
        loss = loss * AMP_LOSS_SCALE
    (g,) = torch.autograd.grad(loss, x)
    # fp16 overflow can turn some input gradients into NaN (inf - inf); sign(NaN) would make the
    # adversarial image NaN. Such pixels get no step (sign 0); infinities keep their sign.
    return torch.nan_to_num(g, nan=0.0)


def _uniform(shape, eps, generator, device):
    """U(-eps, eps), drawn on CPU from `generator` for reproducibility across devices."""
    return ((torch.rand(shape, generator=generator) * 2 - 1) * eps).to(device)


def fgsm(model, x, y, eps: float, amp: bool = False):
    """FGSM without random start: x + eps * sign(grad), clipped to [0, 1]."""
    if eps == 0:
        return x.clone()
    g = _input_grad(model, x, y, amp)
    return (x + eps * g.sign()).clamp(0, 1).detach()


def pgd(model, x, y, eps: float, steps: int = 10, step_size: float | None = None, restarts: int = 1,
        random_start: bool = True, generator=None, amp: bool = False):
    """PGD (Madry et al., 2018), L-infinity, projection on the eps-ball and on [0, 1].

    Default step size eps/4 (protocol E4). With several restarts, each image keeps the restart
    that misclassifies it if one does, otherwise the one with the highest final loss
    (worst case per image). Restart r draws its random start from `generator` in order.
    """
    if eps == 0:
        return x.clone()
    step_size = eps / 4 if step_size is None else step_size
    best_x, best_key = x.clone(), None
    for _ in range(restarts):
        delta = _uniform(x.shape, eps, generator, x.device) if random_start else torch.zeros_like(x)
        x_adv = (x + delta).clamp(0, 1)
        for _ in range(steps):
            g = _input_grad(model, x_adv, y, amp)
            x_adv = torch.min(torch.max(x_adv + step_size * g.sign(), x - eps), x + eps).clamp(0, 1).detach()
        with torch.no_grad():
            logits = model(x_adv).float()
            key = (logits.argmax(1) != y).float() * 1e6 + F.cross_entropy(logits, y, reduction="none")
        if best_key is None:
            best_x, best_key = x_adv, key
        else:
            better = key > best_key
            best_x = torch.where(better[:, None, None, None], x_adv, best_x)
            best_key = torch.where(better, key, best_key)
    return best_x.detach()


def fgsm_rs(model, x, y, eps: float, alpha: float, generator, amp: bool = False):
    """FGSM with random start for adversarial training (Wong et al., 2020)."""
    delta = _uniform(x.shape, eps, generator, x.device)
    x0 = (x + delta).clamp(0, 1)
    g = _input_grad(model, x0, y, amp)
    delta = (x0 - x + alpha * g.sign()).clamp(-eps, eps)
    return (x + delta).clamp(0, 1).detach()


def fgsm_rs_transform(eps_255: int = TRAIN_EPS_255, alpha_factor: float = 1.25, amp: bool = True):
    """Batch transform for `train_one_epoch`: replaces each batch by its FGSM-RS example.

    The random start is drawn from the per-(seed, epoch, client) training generator. The model
    stays in train mode (DeiT-Tiny has no BatchNorm or dropout).
    """
    eps = eps_255 / 255

    def transform(model, x, y, generator):
        return fgsm_rs(model, x, y, eps, alpha_factor * eps, generator, amp=amp)
    return transform


# --------------------------------------------------------------------------- #
# Evaluation under attack
# --------------------------------------------------------------------------- #

def attack_name(spec: dict) -> str:
    if spec["method"] == "fgsm":
        return f"fgsm_eps{spec['eps_255']}"
    return f"pgd{spec['steps']}x{spec['restarts']}_eps{spec['eps_255']}"


def protocol_grid(methods=("fgsm", "pgd"), eps_255=EVAL_EPS_255 + (CONTROL_EPS_255,)) -> list[dict]:
    """Evaluation attacks of protocol E4: FGSM (no random start), PGD-10 (step eps/4, 1 restart)."""
    specs = []
    for m in methods:
        for e in eps_255:
            specs.append({"method": "fgsm", "eps_255": e} if m == "fgsm" else
                         {"method": "pgd", "eps_255": e, "steps": 10, "restarts": 1})
    return specs


def evaluate_attacks(model, images, labels, specs: list[dict], parts=None, device=None,
                     batch_size: int = 128, seed: int = 0) -> dict:
    """Metrics under each attack, FP32, model in eval mode.

    images: uint8 N x H x W x C; parts: optional list of index arrays (clients) whose additive
    statistics are summed (federated validation, protocol 1.3); seed: attack seed (protocol: 0),
    one generator per attack so results do not depend on the order of the specs.
    Returns {attack_name: metrics + mean_confidence}.
    """
    device = device or next(model.parameters()).device
    labels = np.asarray(labels)
    groups = [np.arange(len(labels))] if parts is None else [np.asarray(p) for p in parts]
    was_training = model.training
    model.eval()
    out = {}
    try:
        for spec in specs:
            eps = spec["eps_255"] / 255
            gen = torch.Generator().manual_seed(seed)
            stats, conf_sum, n = [], 0.0, 0
            for idx in groups:
                logits_all = []
                for i in range(0, len(idx), batch_size):
                    b = idx[i:i + batch_size]
                    x = torch.from_numpy(np.ascontiguousarray(images[b])).to(device).permute(0, 3, 1, 2).float().div_(255)
                    y = torch.as_tensor(labels[b], device=device)
                    if spec["method"] == "fgsm":
                        xa = fgsm(model, x, y, eps)
                    else:
                        xa = pgd(model, x, y, eps, steps=spec["steps"], restarts=spec["restarts"], generator=gen)
                    with torch.no_grad():
                        logits_all.append(model(xa).float().cpu())
                lg = torch.cat(logits_all).numpy()
                stats.append(sufficient_stats(lg, labels[idx]))
                p = torch.from_numpy(lg).softmax(1).max(1).values
                conf_sum += float(p.sum()); n += len(idx)
            m = metrics_from_stats(merge_stats(stats))
            m = {k: m[k] for k in ("n", "accuracy", "macro_f1", "nll", "ece", "recall_per_class", "confusion")}
            m["mean_confidence"] = conf_sum / n
            m["spec"] = spec
            out[attack_name(spec)] = m
    finally:
        model.train(was_training)
    return out


def select_at_checkpoint(monitor_pgd_accuracy: list[float], max_drop: float = 0.05) -> dict:
    """Catastrophic-overfitting rule for M_FL-AT (proposed in session 13, pre-registered before FULL_E4).

    Use `best_pgd.pt` (first round with the maximum monitored PGD-10 accuracy) if the last round is
    more than `max_drop` (5 points) below that maximum; otherwise use `last.pt`. Validation only.
    """
    best = max(monitor_pgd_accuracy)
    best_round = monitor_pgd_accuracy.index(best) + 1
    drop = best - monitor_pgd_accuracy[-1]
    choice = "best_pgd" if drop > max_drop else "last"
    return {"choice": choice, "best_round": best_round, "best_pgd_accuracy": best,
            "last_pgd_accuracy": monitor_pgd_accuracy[-1], "drop": drop, "max_drop": max_drop}


def consistency_checks(results: dict, eps_255=(2, 4, 8), fgsm_eps: int = 4) -> dict:
    """Protocol warnings (not proofs): PGD-10 <= FGSM at 4/255; PGD accuracy non-increasing in eps."""
    pgd_acc = [results[f"pgd10x1_eps{e}"]["accuracy"] for e in eps_255]
    return {
        "pgd_le_fgsm_at_4": results[f"pgd10x1_eps{fgsm_eps}"]["accuracy"] <= results[f"fgsm_eps{fgsm_eps}"]["accuracy"],
        "pgd_non_increasing": all(a >= b for a, b in zip(pgd_acc, pgd_acc[1:])),
    }


def d6_decision(clean_f1: dict, pgd4_acc: dict, alert_unresolved: bool,
                max_f1_loss: float = 0.02, min_pgd_gain: float = 0.05) -> dict:
    """Pre-registered rule D6 (approved 04/12/2026), validation only.

    clean_f1, pgd4_acc: {"M_FL": value, "M_FL_AT": value}; pgd4_acc uses the strongest attack
    actually run on both models. Thresholds: 2 points of clean macro-F1, 5 points of PGD accuracy.
    """
    loss = clean_f1["M_FL"] - clean_f1["M_FL_AT"]
    gain = pgd4_acc["M_FL_AT"] - pgd4_acc["M_FL"]
    clean_ok, pgd_ok = loss <= max_f1_loss, gain >= min_pgd_gain
    select_at = (not alert_unresolved) and clean_ok and pgd_ok
    return {"clean_macro_f1_loss": loss, "pgd4_accuracy_gain": gain, "alert_unresolved": alert_unresolved,
            "clean_criterion_met": clean_ok, "pgd_criterion_met": pgd_ok,
            "max_f1_loss": max_f1_loss, "min_pgd_gain": min_pgd_gain,
            "selected": "M_FL_AT" if select_at else "M_FL"}



def evaluate_test_attacks(run_id: str, model, test_images, test_labels, specs: list[dict], commit: str,
                          freeze_path, log_path, checkpoint_path, device=None, seed: int = 0) -> dict:
    """Test-set evaluation under attack, through the same lock as `evaluate_test`.

    `run_id` is a dedicated E4 identifier (e.g. `E4-ATK-E2-DIR05-s0`), frozen beforehand with
    the checkpoint SHA-256 and `attack_config` = `specs` (refused if they differ). Clean test
    metrics are not recomputed here: they come from the frozen E1/E2 summaries. One log line
    per access: accuracy and macro-F1 under the headline attack (PGD-10 at 4/255 if present,
    else FGSM at 4/255); AUROC left empty.
    """
    from src.evaluate import append_test_log, check_test_access, frozen_items

    items = frozen_items(run_id, freeze_path)
    if items is not None and items.get("attack_config") != specs:
        raise PermissionError(f"test evaluation refused: attack configuration differs from the freeze of {run_id}")
    sha = check_test_access(run_id, freeze_path, log_path, checkpoint_path)
    res = evaluate_attacks(model, test_images, test_labels, specs, device=device, seed=seed)
    head = res.get("pgd10x1_eps4") or res["fgsm_eps4"]
    append_test_log(log_path, run_id, commit, head["accuracy"], head["macro_f1"], None, sha)
    return res
