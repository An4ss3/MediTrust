"""Evaluation for MediTrust: metrics from additive statistics, and the test-set lock.

Metrics are computed from additive sufficient statistics (protocol, section 1.3): each
client (or the whole validation set when K = 1) returns sums and counts, the server adds
them and computes the metric. This is exact for accuracy, NLL, Brier, macro-F1 and ECE,
and approximate (with a reported bound) for the histogram AUROC. The same function is
used for centralised and federated evaluation.

The test set is only read through `evaluate_test`, which refuses any run that has not
been frozen first (protocol, section 7).
"""

from __future__ import annotations

import csv
import json
import os
import time
from pathlib import Path

import numpy as np

N_CLASSES = 9
ECE_BINS = 15
AUC_BINS = 1000


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #

def predict(model, images, batch_size: int = 512, device=None, amp: bool = True) -> np.ndarray:
    """Logits (float32 numpy, N x C) for uint8 images N x H x W x C (numpy or torch)."""
    import torch

    device = device or next(model.parameters()).device
    use_amp = amp and torch.device(device).type == "cuda"
    model.eval()
    out = []
    with torch.inference_mode():
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            if isinstance(batch, np.ndarray):
                batch = torch.from_numpy(np.ascontiguousarray(batch))
            x = batch.to(device, non_blocking=True).permute(0, 3, 1, 2).float().div_(255.0)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out.append(model(x).float().cpu())
    return torch.cat(out).numpy()


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64) - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


# --------------------------------------------------------------------------- #
# Additive sufficient statistics
# --------------------------------------------------------------------------- #

def sufficient_stats(logits: np.ndarray, labels: np.ndarray, n_classes: int = N_CLASSES) -> dict:
    """Additive statistics of one set of predictions. Sum them with `merge_stats`."""
    labels = np.asarray(labels).reshape(-1)
    n = len(labels)
    z = logits.astype(np.float64) - logits.max(1, keepdims=True)
    log_p = z - np.log(np.exp(z).sum(1, keepdims=True))
    p = np.exp(log_p)
    pred = p.argmax(1)
    conf = p.max(1)
    correct = pred == labels
    onehot = np.eye(n_classes)[labels]

    confusion = np.zeros((n_classes, n_classes), np.int64)
    np.add.at(confusion, (labels, pred), 1)

    b = np.minimum((conf * ECE_BINS).astype(int), ECE_BINS - 1)
    ece_count = np.bincount(b, minlength=ECE_BINS)
    ece_conf = np.bincount(b, weights=conf, minlength=ECE_BINS)
    ece_correct = np.bincount(b, weights=correct, minlength=ECE_BINS)

    hb = np.minimum((p * AUC_BINS).astype(int), AUC_BINS - 1)  # N x C
    auc_pos = np.zeros((n_classes, AUC_BINS), np.int64)
    auc_neg = np.zeros((n_classes, AUC_BINS), np.int64)
    for c in range(n_classes):
        pos = labels == c
        auc_pos[c] = np.bincount(hb[pos, c], minlength=AUC_BINS)
        auc_neg[c] = np.bincount(hb[~pos, c], minlength=AUC_BINS)

    return {
        "n": n,
        "correct": int(correct.sum()),
        "nll_sum": float(-log_p[np.arange(n), labels].sum()),
        "brier_sum": float(((p - onehot) ** 2).sum()),
        "confusion": confusion,
        "ece_count": ece_count, "ece_conf": ece_conf, "ece_correct": ece_correct,
        "auc_pos": auc_pos, "auc_neg": auc_neg,
    }


def merge_stats(stats: list[dict]) -> dict:
    """Sum the statistics of several clients."""
    return {k: sum(s[k] for s in stats) for k in stats[0]}


def _histogram_auroc(pos: np.ndarray, neg: np.ndarray) -> tuple[float, float]:
    """AUROC from score histograms (ties within a bin count 1/2) and its error bound."""
    n_pos, n_neg = pos.sum(), neg.sum()
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    neg_below = np.concatenate([[0], np.cumsum(neg)[:-1]])
    same_bin = (pos * neg).sum()
    auc = ((pos * neg_below).sum() + 0.5 * same_bin) / (n_pos * n_neg)
    return float(auc), float(0.5 * same_bin / (n_pos * n_neg))


def metrics_from_stats(s: dict, present_only: bool = False) -> dict:
    """Metrics from (merged) sufficient statistics.

    `present_only=True` averages per-class F1 over the classes present in the labels,
    as specified for per-client metrics in E2.
    """
    n = s["n"]
    cm = s["confusion"].astype(np.float64)
    tp = np.diag(cm)
    support, predicted = cm.sum(1), cm.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        recall = np.where(support > 0, tp / support, 0.0)
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    classes = support > 0 if present_only else np.ones_like(support, bool)
    aucs, bounds = zip(*(_histogram_auroc(s["auc_pos"][c], s["auc_neg"][c]) for c in range(len(tp))))
    ece = np.abs(s["ece_correct"] - s["ece_conf"]).sum() / n
    return {
        "n": int(n),
        "accuracy": s["correct"] / n,
        "macro_f1": float(f1[classes].mean()),
        "nll": s["nll_sum"] / n,
        "brier": s["brier_sum"] / n,
        "ece": float(ece),
        "auroc_macro_hist": float(np.nanmean(aucs)),
        "auroc_hist_max_error": float(np.nanmax(bounds)),
        "recall_per_class": recall.tolist(),
        "precision_per_class": precision.tolist(),
        "f1_per_class": f1.tolist(),
        "confusion": s["confusion"].tolist(),
    }


def ovr_auroc(labels: np.ndarray, probs: np.ndarray) -> dict:
    """One-vs-rest AUROC per class with the fixed 9-class label mapping (column c = class c).

    A class without positives or without negatives in `labels` has an undefined AUROC,
    recorded as None. `auroc_macro` is the standard macro average and is only defined when
    all classes are defined (it then equals scikit-learn's multi_class="ovr" macro AUROC);
    otherwise it is None and `auroc_macro_present` gives the mean over defined classes.
    """
    from sklearn.metrics import roc_auc_score

    labels = np.asarray(labels).reshape(-1)
    per_class = []
    for c in range(probs.shape[1]):
        pos = labels == c
        if pos.all() or not pos.any():
            per_class.append(None)
        else:
            per_class.append(float(roc_auc_score(pos, probs[:, c])))
    defined = [a for a in per_class if a is not None]
    undefined = [c for c, a in enumerate(per_class) if a is None]
    return {
        "auroc_per_class": per_class,
        "auroc_undefined_classes": undefined,
        "auroc_macro": float(np.mean(defined)) if not undefined else None,
        "auroc_macro_present": float(np.mean(defined)) if defined else None,
    }


def exact_metrics(logits: np.ndarray, labels: np.ndarray) -> dict:
    """Metrics from the stats, plus exact one-vs-rest AUROC (see `ovr_auroc`)."""
    m = metrics_from_stats(sufficient_stats(logits, labels))
    m.update(ovr_auroc(labels, softmax(logits)))
    return m


def evaluate(model, images, labels, batch_size: int = 512, device=None) -> dict:
    """Validation metrics and inference time (seconds) for one split."""
    t0 = time.perf_counter()
    logits = predict(model, images, batch_size, device)
    elapsed = time.perf_counter() - t0
    m = exact_metrics(logits, np.asarray(labels))
    m["inference_seconds"] = elapsed
    return m


# --------------------------------------------------------------------------- #
# Freeze register and test lock (protocol, section 7)
# --------------------------------------------------------------------------- #

FREEZE_PATH = "results/freeze.json"
TEST_LOG_PATH = "results/test_log.csv"


def _load_freezes(path) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def freeze(run_id: str, items: dict, commit: str, path=FREEZE_PATH) -> None:
    """Record the frozen decisions for `run_id`. A run can only be frozen once."""
    records = _load_freezes(path)
    if any(r["run_id"] == run_id for r in records):
        raise ValueError(f"{run_id} is already frozen; freezes are immutable")
    records.append({"run_id": run_id, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "commit": commit, "items": items})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=1)


def is_frozen(run_id: str, path=FREEZE_PATH) -> bool:
    return frozen_items(run_id, path) is not None


def frozen_items(run_id: str, path=FREEZE_PATH) -> dict | None:
    """The frozen items of `run_id`, or None if the run is not frozen."""
    for r in _load_freezes(path):
        if r["run_id"] == run_id:
            return r["items"]
    return None


def sha256_file(path, chunk_size: int = 1 << 22) -> str:
    import hashlib

    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def logged_runs(log_path) -> set:
    if not os.path.exists(log_path):
        return set()
    with open(log_path, newline="", encoding="utf-8") as f:
        return {row["run_id"] for row in csv.DictReader(f)}


def evaluate_test(run_id: str, model, test_images, test_labels, commit: str,
                  freeze_path=FREEZE_PATH, log_path=TEST_LOG_PATH, device=None,
                  checkpoint_path=None, allow_repeat: bool = False, return_logits: bool = False) -> dict:
    """The only function allowed to read the test set (protocol, section 7).

    Refuses a run that is not frozen; if the freeze records a checkpoint SHA-256, refuses
    unless `checkpoint_path` is given and matches it; refuses a second evaluation of the
    same run unless `allow_repeat=True` (reserved for a documented code-defect correction,
    protocol 7.1 rule 6). Every evaluation is appended to `log_path`.
    """
    sha = check_test_access(run_id, freeze_path, log_path, checkpoint_path, allow_repeat)
    logits = predict(model, test_images, device=device)
    m = exact_metrics(logits, np.asarray(test_labels))
    append_test_log(log_path, run_id, commit, m["accuracy"], m["macro_f1"], m["auroc_macro"], sha)
    if return_logits:
        m["logits"] = logits
    return m


def check_test_access(run_id: str, freeze_path, log_path, checkpoint_path=None, allow_repeat: bool = False):
    """Lock shared by every test access (clean or under attack). Returns the checkpoint SHA-256."""
    items = frozen_items(run_id, freeze_path)
    if items is None:
        raise PermissionError(f"test evaluation refused: {run_id} is not in {freeze_path}")
    sha = None
    if "checkpoint_sha256" in items:
        if checkpoint_path is None:
            raise PermissionError(f"test evaluation refused: {run_id} was frozen with a checkpoint hash; "
                                  "pass checkpoint_path")
        sha = sha256_file(checkpoint_path)
        if sha != items["checkpoint_sha256"]:
            raise PermissionError(f"test evaluation refused: {checkpoint_path} differs from the frozen checkpoint")
    if not allow_repeat and run_id in logged_runs(log_path):
        raise PermissionError(f"test evaluation refused: {run_id} is already in {log_path}")
    return sha


def append_test_log(log_path, run_id, commit, accuracy, macro_f1, auroc_macro, sha) -> None:
    new = not os.path.exists(log_path)
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    fmt = lambda v: "" if v is None else f"{v:.6f}"
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "run_id", "commit", "accuracy", "macro_f1", "auroc_macro", "checkpoint_sha256"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), run_id, commit,
                    fmt(accuracy), fmt(macro_f1), fmt(auroc_macro), sha or ""])


# --------------------------------------------------------------------------- #
# Aggregation over seeds and paired bootstrap (protocol, section 10)
# --------------------------------------------------------------------------- #

def aggregate_runs(metrics: list[dict], keys=("accuracy", "macro_f1", "auroc_macro", "nll", "ece")) -> dict:
    """Mean and sample standard deviation (ddof=1) of each metric over runs (seeds)."""
    out = {}
    for k in keys:
        v = np.array([m[k] for m in metrics], dtype=np.float64)
        out[k] = {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                  "values": v.tolist()}
    return out


def macro_f1_from_preds(labels: np.ndarray, preds: np.ndarray, n_classes: int = N_CLASSES) -> float:
    cm = np.bincount(labels * n_classes + preds, minlength=n_classes ** 2).reshape(n_classes, n_classes)
    tp, denom = np.diag(cm), cm.sum(0) + cm.sum(1)
    return float(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean())


def paired_bootstrap(labels, preds_a: list, preds_b: list, n_boot: int = 1000, seed: int = 0) -> dict:
    """95% CI of (mean over runs of A) - (mean over runs of B), for macro-F1 and accuracy.

    The same resampled test indices are used for every run of A and B (paired bootstrap).
    """
    labels = np.asarray(labels)
    preds_a, preds_b = [np.asarray(p) for p in preds_a], [np.asarray(p) for p in preds_b]

    def stat(idx):
        y = labels[idx]
        f = lambda ps: (np.mean([macro_f1_from_preds(y, p[idx]) for p in ps]),
                        np.mean([(p[idx] == y).mean() for p in ps]))
        (fa, aa), (fb, ab) = f(preds_a), f(preds_b)
        return fa - fb, aa - ab

    n = len(labels)
    point = stat(np.arange(n))
    rng = np.random.default_rng(seed)
    boots = np.array([stat(rng.integers(0, n, n)) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return {"macro_f1": {"diff": float(point[0]), "ci95": [float(lo[0]), float(hi[0])]},
            "accuracy": {"diff": float(point[1]), "ci95": [float(lo[1]), float(hi[1])]},
            "n_boot": n_boot, "seed": seed}
