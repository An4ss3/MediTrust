"""Simulated federated learning (FedAvg) for MediTrust, experiment E2.

Protocol: docs/PROTOCOLE_EXPERIMENTAL.md, sections 1.2, 1.3, 4 and E2; cahier des charges D4.
K clients are trained one after another on one GPU. Each round: every client starts from the
global weights, trains E_local epochs on its own indices only with a fresh SGD optimizer
(momentum reset), the server averages the weights weighted by n_k (train size). The learning
rate follows the E1 cosine schedule, constant within a round (10 rounds = 10 epochs).
Validation is federated: each client returns additive sufficient statistics on its local
validation split, the server sums them (exact for accuracy, NLL, Brier, macro-F1, ECE).
Initialisation is always the timm ImageNet weights, never an E1 checkpoint.
The test set is never used here.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from src.data import partition_hash
from src.evaluate import merge_stats, metrics_from_stats, predict, sufficient_stats
from src.models import build_model, count_parameters
from src.train import _save_atomic, _write_json, cosine_lr, env_info, set_seed, train_one_epoch

FL_DEFAULTS = {
    "model": "DEIT",
    "lr": 0.01,             # frozen for DEIT on 29/11/2026
    "rounds": 10,
    "local_epochs": 1,
    "batch_size": 128,
    "momentum": 0.9,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "amp": True,
    "seed": 0,
    "pretrained": True,
    "init": "timm ImageNet-1k pretrained weights",
    "adv": None,            # E4: {"method": "fgsm_rs", "eps_255": 4, "alpha_factor": 1.25, "amp": True,
                            #      "monitor_n": 1000, "monitor_steps": 10, "monitor_seed": 0}
}
FL_RESUME_KEYS = ("model", "lr", "rounds", "local_epochs", "batch_size", "momentum", "weight_decay",
                  "grad_clip", "seed", "pretrained", "scheme", "adv")
VAL_KEYS = ("accuracy", "macro_f1", "nll", "brier", "ece", "auroc_macro_hist", "auroc_hist_max_error")


def fedavg(states: list[dict], weights) -> dict:
    """Weighted average of state_dicts. Floating tensors are averaged in float64 and cast
    back; integer buffers (e.g. BatchNorm `num_batches_tracked`) are taken from client 0."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    out = {}
    for key, ref in states[0].items():
        if ref.is_floating_point():
            acc = sum(float(wk) * s[key].double() for wk, s in zip(w, states))
            out[key] = acc.to(ref.dtype)
        else:
            out[key] = ref.clone()
    return out


def state_bytes(state: dict) -> int:
    """Size of one model transfer (all tensors of the state_dict, in their storage dtype)."""
    return sum(t.numel() * t.element_size() for t in state.values())


def client_seed(seed: int, global_epoch: int, client: int) -> int:
    """Generator seed per (seed, local epoch index, client). For client 0 it equals the seed used
    by `fit` for the same epoch, so one client with one local epoch per round reproduces E1's
    batch order and augmentations."""
    return seed * 100_003 + global_epoch + 1_000_003 * client


def federated_validation(model, val_images, val_labels, val_parts, device) -> tuple[dict, list[dict]]:
    """Global metrics from summed client statistics, and per-client metrics (macro-F1 over the
    classes present at the client, protocol 1.3)."""
    stats = []
    for idx in val_parts:
        logits = predict(model, val_images[idx], device=device)
        stats.append(sufficient_stats(logits, val_labels[idx]))
    glob = metrics_from_stats(merge_stats(stats))
    per_client = []
    for k, s in enumerate(stats):
        m = metrics_from_stats(s, present_only=True)
        per_client.append({"client": k, "n": m["n"], "accuracy": m["accuracy"], "macro_f1_present": m["macro_f1"]})
    return glob, per_client


def monitor_indices(n_val: int, n: int = 1000, seed: int = 0) -> np.ndarray:
    """Fixed validation subset for the per-round PGD monitoring of adversarial training."""
    return np.sort(np.random.default_rng(seed).permutation(n_val)[:n])


def run_fedavg(config: dict, train, val, partition: dict, run_id: str, ckpt_root, results_dir,
               device=None, meta: dict | None = None, stop_after_round: int | None = None,
               max_steps_per_epoch: int | None = None) -> dict:
    """Run (or resume) one FedAvg experiment and write `<results_dir>/<run_id>.json` after every round.

    train, val: (uint8 images, int64 labels) of the official splits; partition: from
    `src.data.load_partition` (indices into train and val). Resumes from
    `<ckpt_root>/<run_id>/last.pt` (global weights after the last completed round).
    `stop_after_round` simulates an interruption; `max_steps_per_epoch` is for CPU tests only.
    """
    cfg = {**FL_DEFAULTS, **config, "scheme": partition["scheme"], "k": partition["k"]}
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    use_amp = cfg["amp"] and device.type == "cuda"
    phash = partition_hash(partition)
    set_seed(cfg["seed"])

    run_dir = Path(ckpt_root) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "last.pt"
    json_path = Path(results_dir) / f"{run_id}.json"

    model = build_model(cfg["model"], pretrained=cfg["pretrained"]).to(device)
    start_round, history, train_seconds, resumed_from = 0, [], 0.0, None
    if ckpt_path.exists():
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        # Checkpoints written before E4 have no "adv" key: they are clean runs (adv = None).
        mismatch = {k: (state["config"].get(k), cfg[k]) for k in FL_RESUME_KEYS if state["config"].get(k) != cfg[k]}
        if mismatch or state["partition_sha256"] != phash:
            raise ValueError(f"checkpoint {ckpt_path} has a different configuration or partition: {mismatch}")
        model.load_state_dict(state["model"])
        start_round, history, train_seconds = state["round"], state["history"], state["train_seconds"]
        resumed_from = start_round

    images = torch.from_numpy(np.ascontiguousarray(train[0])).to(device)
    labels = torch.from_numpy(np.asarray(train[1])).to(device)
    val_images, val_labels = val[0], np.asarray(val[1])
    parts = [torch.as_tensor(p, dtype=torch.long) for p in partition["train"]]
    n_k = [len(p) for p in parts]
    E, K = cfg["local_epochs"], len(parts)
    adv = cfg["adv"]
    transform, mon_idx, best_path = None, None, run_dir / "best_pgd.pt"
    if adv is not None:
        from src.robustness import fgsm_rs_transform, pgd
        if adv["method"] != "fgsm_rs":
            raise ValueError(f"unknown adversarial training method {adv['method']!r}")
        transform = fgsm_rs_transform(adv["eps_255"], adv["alpha_factor"], adv["amp"] and use_amp)
        mon_idx = monitor_indices(len(val_labels), adv["monitor_n"], adv["monitor_seed"])

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    summary = None
    for rnd in range(start_round, cfg["rounds"]):
        lr = cosine_lr(cfg["lr"], rnd, cfg["rounds"])
        global_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        client_states, clients = [], []
        t_round = time.perf_counter()
        for k in range(K):
            model.load_state_dict(global_state)
            opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=cfg["momentum"],
                                  weight_decay=cfg["weight_decay"])  # momentum reset every round
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
            local = []
            for e in range(E):
                gen = torch.Generator().manual_seed(client_seed(cfg["seed"], rnd * E + e, k))
                local.append(train_one_epoch(model, opt, scaler, images, labels, gen, cfg["batch_size"],
                                             cfg["grad_clip"], use_amp, subset=parts[k],
                                             max_steps=max_steps_per_epoch, batch_transform=transform))
            client_states.append({key: v.detach().clone() for key, v in model.state_dict().items()})
            clients.append({"client": k, "n_train": n_k[k], "seconds": sum(x["seconds"] for x in local),
                            "steps": sum(x["steps"] for x in local),
                            "train_loss": local[-1]["loss"], "train_accuracy": local[-1]["accuracy"]})
        t_agg = time.perf_counter()
        model.load_state_dict(fedavg(client_states, n_k))
        agg_seconds = time.perf_counter() - t_agg
        del client_states
        round_train_seconds = sum(c["seconds"] for c in clients)
        train_seconds += round_train_seconds

        t_val = time.perf_counter()
        glob, per_client = federated_validation(model, val_images, val_labels, partition["val"], device)
        val_seconds = time.perf_counter() - t_val
        transfer = state_bytes(global_state)
        monitor = None
        if adv is not None:  # PGD-10 at eps_train on a fixed validation subset, FP32, eval mode
            t_mon = time.perf_counter()
            eps = adv["eps_255"] / 255
            gen = torch.Generator().manual_seed(adv["monitor_seed"])
            model.eval()
            correct_clean = correct_pgd = 0
            for i in range(0, len(mon_idx), cfg["batch_size"]):
                b = mon_idx[i:i + cfg["batch_size"]]
                x = torch.from_numpy(np.ascontiguousarray(val_images[b])).to(device).permute(0, 3, 1, 2).float().div_(255)
                y = torch.as_tensor(val_labels[b], device=device)
                xa = pgd(model, x, y, eps, steps=adv["monitor_steps"], generator=gen)
                with torch.no_grad():
                    correct_clean += int((model(x).argmax(1) == y).sum())
                    correct_pgd += int((model(xa).argmax(1) == y).sum())
            monitor = {"n": len(mon_idx), "clean_accuracy": correct_clean / len(mon_idx),
                       "pgd_accuracy": correct_pgd / len(mon_idx), "seconds": time.perf_counter() - t_mon}
            prev_best = max((h["monitor"]["pgd_accuracy"] for h in history), default=-1.0)
            if monitor["pgd_accuracy"] > prev_best:
                _save_atomic({"config": cfg, "round": rnd + 1, "partition_sha256": phash,
                              "model": model.state_dict()}, best_path)
                monitor["best_so_far"] = True
            else:
                monitor["best_so_far"] = False
        peak_mb = torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
        history.append({
            "round": rnd + 1, "lr": lr, "clients": clients, "train_seconds": round_train_seconds,
            "aggregation_seconds": agg_seconds, "val_seconds": val_seconds,
            "round_seconds": time.perf_counter() - t_round, "peak_gpu_mb": peak_mb,
            "communication_bytes": 2 * K * transfer,  # each client downloads and uploads the model once
            "val": {k: glob[k] for k in VAL_KEYS}, "val_per_client": per_client,
            **({"monitor": monitor} if monitor is not None else {}),
        })
        _save_atomic({"config": cfg, "round": rnd + 1, "history": history, "train_seconds": train_seconds,
                      "partition_sha256": phash, "model": model.state_dict()}, ckpt_path)

        done = rnd + 1 == cfg["rounds"]
        interrupted = stop_after_round is not None and rnd + 1 == stop_after_round and not done
        summary = {
            "run_id": run_id, "experiment": (meta or {}).get("experiment") or ("E4" if adv is not None else "E2"),
            "status": "complete" if done else ("interrupted" if interrupted else "running"),
            "config": cfg, "partition_sha256": phash, "n_train_per_client": n_k,
            "rounds_completed": rnd + 1, "resumed_from_round": resumed_from,
            "parameters": count_parameters(model), "model_transfer_bytes": transfer,
            "communication_bytes_total": sum(h["communication_bytes"] for h in history),
            "train_seconds_total": train_seconds,
            "peak_gpu_mb": max((h["peak_gpu_mb"] or 0) for h in history) or None,
            "checkpoint": str(ckpt_path), "checkpoint_mb": ckpt_path.stat().st_size / 2**20,
            "val_final": glob, "history": history, "env": env_info(device), "meta": meta or {},
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        if adv is not None:
            pa = [h["monitor"]["pgd_accuracy"] for h in history]
            summary["monitor_best_round"] = int(np.argmax(pa)) + 1  # first round with the max PGD accuracy
            summary["monitor_pgd_accuracy"] = pa
            summary["best_pgd_checkpoint"] = str(best_path)
        _write_json(summary, json_path)
        if interrupted:
            break
    if summary is None:  # already complete before this call
        with open(json_path, encoding="utf-8") as f:
            summary = json.load(f)
    return summary
