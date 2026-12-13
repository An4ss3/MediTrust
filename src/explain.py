"""Explainability and attention analysis for MediTrust, experiment E6 (protocol E6; CdC OS2, OS5, EF8, EF9).

Post-hoc only, FP32, models in eval mode, no training. Methods (parameters fixed by the protocol):
- Grad-CAM (ResNet-18): activations of `backbone.layer4` (7x7), gradient of the logit of the initially
  predicted class, channel weights = spatial mean of the gradients, ReLU of the weighted sum, bilinear
  upsampling to 64x64. A temperature T > 0 only rescales the map (same ranking), so the map does not depend on T.
- Raw attention (DeiT-Tiny): softmax(Q K^T / sqrt(d_h)) recomputed explicitly from the qkv projections of
  each block (`src.models.manual_attention`, fused attention disabled), checked against timm at run time;
  CLS -> patch rows for the 12 layers x 3 heads.
- Attention rollout (Abnar & Zuidema, 2020): per layer, mean over heads, 0.5 A + 0.5 I, row renormalisation,
  product in layer order R = A_12 ... A_2 A_1 (float64), CLS row without the CLS column -> 14x14 -> 64x64.
- Attention entropy (pre-registered definition): distribution = CLS query row restricted to the 196 patch
  tokens and renormalised to sum to 1; Shannon entropy in nats; also normalised by log(196). The CLS -> CLS
  mass and the entropy of the full 197-token row are reported separately.
- Deletion (faithfulness): 900 test images (100 per class, seed 0), fractions 10/25/50 % of the 4096 pixel
  positions (k = round(f * 4096) = 410, 1024, 2048; the 3 channels of a position are replaced together) by the
  image mean colour; guided order = descending 64x64 relevance with ties broken by a fixed random permutation
  of the image; 5 random orders per image (shared by all models; masks nested across fractions). Score = drop
  of the calibrated probability softmax(z / T)[target], target = class predicted on the intact image, kept
  fixed after deletion; accuracy after deletion is also reported.
- Sanity check (Adebayo et al., 2018): full randomisation = the same architecture rebuilt with timm's default
  initialisation (all parameters; BatchNorm running statistics reset to 0 / 1) under a fixed seed, as a new
  object (the trained model is never modified); Spearman between the trained and randomised maps on 100 images,
  same image and same target class (Grad-CAM). Reported: signed Spearman (mean, median, 95 % CI) and mean |Spearman|
  (95 % CI); H6b uses the mean |Spearman| (CI upper bound < 0.5, an operational threshold fixed a priori) and needs at
  least 80 usable correlations.

Seeds: one value (0) with separate streams `default_rng([0, stream])`: sample 0 -> rng(0) (protocol), sanity
subset -> stream 1, tie-break -> stream 2, random deletion orders -> stream 3; weight randomisation torch seed 0.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.models import attention_modules, build_model, manual_attention, set_fused_attention

IMG = 64
N_PIX = IMG * IMG
N_CLASSES = 9
FRACTIONS = (0.10, 0.25, 0.50)
N_RANDOM = 5
SAMPLE_PER_CLASS = 100
SAMPLE_SEED = 0
SANITY_N = 100
BASE_SEED = 0
STREAM_SANITY, STREAM_TIEBREAK, STREAM_RANDOM = 1, 2, 3
RANDOMIZATION_TORCH_SEED = 0
ROLLOUT_ALPHA = 0.5
N_BOOT, BOOT_SEED = 1000, 0
H6B_MAX_ABS_RHO = 0.5  # H6b: operational threshold on the mean |Spearman|, fixed a priori (not a universal norm)
H6B_MIN_PAIRS = 80     # H6b: minimum number of usable (defined) correlations among the 100 sanity images


def k_pixels(f: float) -> int:
    return int(round(f * N_PIX))


def to_float(images_u8) -> torch.Tensor:
    """uint8 N x 64 x 64 x 3 -> float32 N x 3 x 64 x 64 in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(images_u8)).permute(0, 3, 1, 2).float().div_(255.0)


def upsample(maps: np.ndarray, size: int = IMG) -> np.ndarray:
    """Bilinear upsampling (align_corners=False, as for the model input) of N x h x w maps."""
    t = torch.from_numpy(np.ascontiguousarray(maps, dtype=np.float64))[:, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[:, 0].numpy()


def calibrated_probs(logits: torch.Tensor, T: float) -> np.ndarray:
    return torch.softmax(logits.detach().cpu().double() / T, dim=1).numpy()   # always on CPU, float64


def model_device(model) -> torch.device:
    return next(model.parameters()).device


def device_label(device) -> str:
    """'cpu', or 'cuda:<GPU name>' (recorded in the manifest identity: a run never mixes devices)."""
    device = torch.device(device)
    return "cpu" if device.type == "cpu" else f"cuda:{torch.cuda.get_device_name(device)}"


def cuda_fp32_settings() -> dict:
    """Strict FP32 on CUDA for E6 (no AMP, no TF32, deterministic cuDNN). `use_deterministic_algorithms` is in
    warn-only mode because the CUDA backward of AdaptiveAvgPool2d (R18 Grad-CAM) has no deterministic flag; run-to-run
    identity is checked empirically by the GPU benchmark. Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA starts."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)
    return fp32_state()


def fp32_state() -> dict:
    return {"matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32, "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
            "float32_matmul_precision": torch.get_float32_matmul_precision(), "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}


def check_fp32(device) -> None:
    """Refuse a CUDA run unless TF32 is off, matmul precision is 'highest', cuDNN is deterministic and AMP is off."""
    if torch.device(device).type != "cuda":
        return
    s = fp32_state()
    bad = [k for k, ok in (("matmul_allow_tf32", not s["matmul_allow_tf32"]), ("cudnn_allow_tf32", not s["cudnn_allow_tf32"]),
                           ("float32_matmul_precision", s["float32_matmul_precision"] == "highest"),
                           ("cudnn_deterministic", s["cudnn_deterministic"]), ("cudnn_benchmark", not s["cudnn_benchmark"]),
                           ("autocast", not torch.is_autocast_enabled("cuda"))) if not ok]
    if bad:
        raise RuntimeError(f"CUDA run refused: not strict FP32 ({bad}); call cuda_fp32_settings() first")


# --------------------------------------------------------------------------- #
# Grad-CAM
# --------------------------------------------------------------------------- #

def gradcam(model, x: torch.Tensor, target=None) -> dict:
    """Grad-CAM on `backbone.layer4` for the given (or predicted) class. x: float B x 3 x 64 x 64."""
    layer = model.backbone.layer4
    dev = model_device(model)
    store = {}
    handle = layer.register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    was_training = model.training
    model.eval()
    try:
        with torch.enable_grad():
            logits = model(x.detach().float().to(dev).requires_grad_(True))  # graph exists even with frozen parameters
            act = store["a"]
            tgt = logits.argmax(1) if target is None else torch.as_tensor(np.asarray(target), dtype=torch.long, device=dev)
            score = logits.gather(1, tgt[:, None]).sum()  # images are independent in eval mode
            (grad,) = torch.autograd.grad(score, act)     # parameter gradients are not touched
    finally:
        handle.remove()
        model.train(was_training)
    cam = F.relu((grad.mean((2, 3), keepdim=True) * act).sum(1)).detach().cpu().double().numpy()
    nonfinite = ~np.isfinite(cam)
    n_nonfinite = nonfinite.reshape(len(cam), -1).sum(1)
    cam[nonfinite] = 0.0
    return {"maps": cam, "target": tgt.cpu().numpy(), "logits": logits.detach().cpu(), "n_nonfinite": n_nonfinite,
            "constant": np.ptp(cam.reshape(len(cam), -1), axis=1) == 0}


# --------------------------------------------------------------------------- #
# Attention, rollout, entropy (T1)
# --------------------------------------------------------------------------- #

def rollout_from_attentions(attentions, alpha: float = ROLLOUT_ALPHA) -> np.ndarray:
    """Reference rollout from a list (layer order) of B x H x N x N attention tensors. Returns B x N x N."""
    R = None
    for w in attentions:
        a = torch.as_tensor(w, dtype=torch.float64).mean(1)
        a = alpha * a + (1 - alpha) * torch.eye(a.shape[-1], dtype=torch.float64)
        a = a / a.sum(-1, keepdim=True)
        R = a if R is None else a @ R
    return R.numpy()


def attention_analysis(model, x: torch.Tensor, keep_full: bool = False) -> dict:
    """DeiT: one forward pass with hooks on every attention block.

    Returns logits, CLS rows (B x L x H x N, float64), rollout CLS -> patch maps (B x 14 x 14), and the max
    absolute difference between the explicit attention output and timm's output (parity check, T1)."""
    set_fused_attention(model, False)
    mods = attention_modules(model)
    n_prefix = model.backbone.num_prefix_tokens
    dev = model_device(model)
    state = {"R": None, "parity": 0.0, "rows": [], "full": []}

    def hook(module, inputs, output):
        out, w = manual_attention(module, inputs[0])
        state["parity"] = max(state["parity"], float((out - output).abs().max()))
        state["rows"].append(w[:, :, 0, :].double())
        if keep_full:
            state["full"].append(w.double().clone())
        a = w.double().mean(1)
        a = ROLLOUT_ALPHA * a + (1 - ROLLOUT_ALPHA) * torch.eye(a.shape[-1], dtype=torch.float64, device=a.device)
        a = a / a.sum(-1, keepdim=True)
        state["R"] = a if state["R"] is None else a @ state["R"]

    handles = [m.register_forward_hook(hook) for m in mods]
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            logits = model(x.float().to(dev))
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)
    grid = model.backbone.patch_embed.grid_size
    roll = state["R"][:, 0, n_prefix:].cpu().numpy().reshape(len(x), *grid)
    out = {"logits": logits.cpu(), "cls_rows": torch.stack(state["rows"], 1).cpu().numpy(), "rollout": roll,
           "parity_max_abs": state["parity"], "n_prefix": n_prefix}
    if keep_full:
        out["full"] = [f.cpu().numpy() for f in state["full"]]
    return out


def _entropy(p: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(p > 0, p * np.log(p), 0.0).sum(-1)


def attention_entropy(cls_rows: np.ndarray, n_prefix: int = 1) -> dict:
    """Pre-registered entropy of the CLS row restricted to patches and renormalised (nats), its normalised
    version (divided by log of the number of patches), the full-row entropy and the CLS -> CLS mass."""
    patches = cls_rows[..., n_prefix:]
    p = patches / patches.sum(-1, keepdims=True)
    h = _entropy(p)
    return {"entropy": h, "entropy_norm": h / np.log(patches.shape[-1]),
            "entropy_full_row": _entropy(cls_rows), "cls_self_mass": cls_rows[..., 0]}


# --------------------------------------------------------------------------- #
# Deletion (faithfulness)
# --------------------------------------------------------------------------- #

def tiebreak_rank(image_id: int) -> np.ndarray:
    """Rank of each pixel in a fixed random permutation of the image (used only to break ties)."""
    perm = np.random.default_rng([BASE_SEED, STREAM_TIEBREAK, int(image_id)]).permutation(N_PIX)
    rank = np.empty(N_PIX, dtype=np.int64)
    rank[perm] = np.arange(N_PIX)
    return rank


def guided_order(map64: np.ndarray, image_id: int) -> np.ndarray:
    """Pixel positions by descending relevance; ties by the image's fixed random permutation."""
    return np.lexsort((tiebreak_rank(image_id), -map64.reshape(-1)))


def random_orders(image_id: int, n: int = N_RANDOM) -> list:
    """n random orders of the 4096 positions, identical for every model (masks nested across fractions)."""
    return [np.random.default_rng([BASE_SEED, STREAM_RANDOM, int(image_id), d]).permutation(N_PIX) for d in range(n)]


def tie_straddles_cut(map64: np.ndarray, order: np.ndarray, k: int) -> bool:
    """True if pixels with the same relevance as the k-th selected one remain unselected."""
    flat = map64.reshape(-1)
    v = flat[order[k - 1]]
    return bool((flat[order[k:]] == v).any())


def delete_pixels(x: torch.Tensor, positions: np.ndarray) -> torch.Tensor:
    """Copy of x (3 x 64 x 64) with the given positions replaced by the image mean colour (all channels)."""
    out = x.reshape(3, -1).clone()
    fill = x.reshape(3, -1).mean(1, keepdim=True)
    idx = torch.as_tensor(positions, dtype=torch.long)
    out[:, idx] = fill.expand(-1, len(idx))
    return out.reshape(3, IMG, IMG)


def _forward_logits(model, x: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Logits on CPU; the (CPU-built) batch is moved to the model device."""
    dev = model_device(model)
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            outs.append(model(x[i:i + batch_size].float().to(dev)).cpu())
    return torch.cat(outs)


def deletion_scores(model, x: torch.Tensor, maps64: np.ndarray, targets: np.ndarray, labels: np.ndarray,
                    image_ids: np.ndarray, T: float, batch_size: int = 32) -> dict:
    """Calibrated probability of the fixed target class and correctness after guided and random deletion."""
    n, nf = len(x), len(FRACTIONS)
    ks = [k_pixels(f) for f in FRACTIONS]
    g_p, g_c = np.zeros((nf, n)), np.zeros((nf, n), bool)
    r_p, r_c = np.zeros((nf, N_RANDOM, n)), np.zeros((nf, N_RANDOM, n), bool)
    ties = np.zeros((nf, n), bool)
    model.eval()
    for i in range(n):
        g_order = guided_order(maps64[i], image_ids[i])
        orders = [g_order] + random_orders(image_ids[i])
        batch = torch.stack([delete_pixels(x[i], o[:k]) for o in orders for k in ks])  # (1 + R) * F images
        probs = calibrated_probs(_forward_logits(model, batch, batch_size), T)
        pt = probs[:, targets[i]].reshape(1 + N_RANDOM, nf)
        correct = (probs.argmax(1) == labels[i]).reshape(1 + N_RANDOM, nf)
        g_p[:, i], g_c[:, i] = pt[0], correct[0]
        r_p[:, :, i], r_c[:, :, i] = pt[1:].T, correct[1:].T
        ties[:, i] = [tie_straddles_cut(maps64[i], g_order, k) for k in ks]
    return {"guided_p": g_p, "guided_correct": g_c, "random_p": r_p, "random_correct": r_c, "tie_at_cut": ties}


# --------------------------------------------------------------------------- #
# Sanity check, correlations, statistics
# --------------------------------------------------------------------------- #

def randomized_copy(name: str, seed: int = RANDOMIZATION_TORCH_SEED, device="cpu"):
    """Fully randomised model: the same architecture rebuilt with timm's default initialisation (new object), always
    built on CPU (same weights on every device), then moved to `device`."""
    with torch.random.fork_rng(devices=[]):  # the global RNG state of the session is left unchanged
        torch.manual_seed(seed)
        return build_model(name, pretrained=False).eval().to(device)


def state_sha256(model) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation (average ranks for ties); NaN if either map is constant (undefined)."""
    from scipy.stats import rankdata
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if np.ptp(a) == 0 or np.ptp(b) == 0 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("nan")
    return float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])


def bootstrap_mean(values, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> dict:
    """Mean and 95 % percentile CI over images (finite values only), image-level resampling."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {"mean": None, "ci95": [None, None], "n": 0}
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), (n_boot, len(v)))].mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(v.mean()), "ci95": [float(lo), float(hi)], "n": int(len(v))}


# --------------------------------------------------------------------------- #
# Pre-registered selection rules (applied to test labels only during E6_TEST)
# --------------------------------------------------------------------------- #

def e6_sample(labels: np.ndarray, per_class: int = SAMPLE_PER_CLASS, seed: int = SAMPLE_SEED) -> np.ndarray:
    """per_class indices per class without replacement, rng(seed) drawn class by class (0..8); sorted within
    class; order = class, then index."""
    rng = np.random.default_rng(seed)
    out = []
    for c in range(N_CLASSES):
        idx = np.flatnonzero(np.asarray(labels) == c)
        if len(idx) < per_class:
            raise ValueError(f"class {c} has {len(idx)} images < {per_class}")
        out.append(np.sort(rng.choice(idx, per_class, replace=False)))
    return np.concatenate(out).astype(np.int64)


def sanity_positions(n_sample: int, n: int = SANITY_N) -> np.ndarray:
    """Positions (in the sample) of the sanity-check images: first n of a fixed permutation, sorted."""
    return np.sort(np.random.default_rng([BASE_SEED, STREAM_SANITY]).permutation(n_sample)[:n])


def plate_selection(sample: np.ndarray, labels: np.ndarray, mstar_logits: np.ndarray, T: float, tau: dict) -> list:
    """18 images, 2 per class, common to all variants, from M*'s archived test logits and frozen T, tau.

    In sample order within each class: image 1 = first M* error; if none, first flagged correct image
    (calibrated confidence below tau); if none, first image. Image 2 = first correct and accepted image not
    already chosen; if none, next unchosen image. tau is M*'s threshold only."""
    from src.calibration import accepted, calibrated_confidence
    out = []
    for c in range(N_CLASSES):
        idx = sample[np.asarray(labels)[sample] == c]
        z = mstar_logits[idx]
        ok = z.argmax(1) == c
        acc = accepted(calibrated_confidence(z, T), tau)
        cat = np.where(~ok, "error_Mstar", np.where(~acc, "flagged_Mstar", "correct_accepted_Mstar"))
        first = next((j for j in range(len(idx)) if not ok[j]), None)
        if first is None:
            first = next((j for j in range(len(idx)) if not acc[j]), 0)
        second = next((j for j in range(len(idx)) if ok[j] and acc[j] and j != first), None)
        if second is None:
            second = next(j for j in range(len(idx)) if j != first)
        out += [{"index": int(idx[j]), "class": c, "category": str(cat[j])} for j in (first, second)]
    return out


# --------------------------------------------------------------------------- #
# Resumable, locked run of one variant (atomic stage files + manifest)
# --------------------------------------------------------------------------- #

def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_npz(path: Path, **arrays) -> str:
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)
    return file_sha256(path)


def _atomic_json(path: Path, obj) -> str:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)
    return file_sha256(path)


def _maps_stage(method, model, x, plate_pos, batch_size):
    if method == "gradcam":
        parts = [gradcam(model, x[i:i + batch_size]) for i in range(0, len(x), batch_size)]
        logits = torch.cat([p["logits"] for p in parts])
        return {"maps_native": np.concatenate([p["maps"] for p in parts]), "logits_target_only": None,
                "target": np.concatenate([p["target"] for p in parts]),
                "n_nonfinite": np.concatenate([p["n_nonfinite"] for p in parts]),
                "constant": np.concatenate([p["constant"] for p in parts]), "_logits": logits}
    parts = [attention_analysis(model, x[i:i + batch_size]) for i in range(0, len(x), batch_size)]
    logits = torch.cat([p["logits"] for p in parts])
    rows = np.concatenate([p["cls_rows"] for p in parts])
    ent = attention_entropy(rows, parts[0]["n_prefix"])
    maps = np.concatenate([p["rollout"] for p in parts])
    return {"maps_native": maps, "target": logits.argmax(1).numpy(),
            "n_nonfinite": (~np.isfinite(maps)).reshape(len(maps), -1).sum(1),
            "constant": np.ptp(maps.reshape(len(maps), -1), axis=1) == 0,
            "entropy": ent["entropy"], "entropy_norm": ent["entropy_norm"],
            "entropy_full_row": ent["entropy_full_row"], "cls_self_mass": ent["cls_self_mass"],
            "cls_rows_plate": rows[plate_pos], "parity_max_abs": np.array(max(p["parity_max_abs"] for p in parts)),
            "_logits": logits}


def run_variant(run_id: str, spec: dict, model, T: float, images_u8: np.ndarray, labels: np.ndarray,
                sample: np.ndarray, sanity_pos: np.ndarray, plate_pos: np.ndarray, out_dir, commit: str,
                config_sha256: str, checkpoint_sha256: str, freeze_path=None, log_path=None, checkpoint_path=None,
                batch_size: int = 32, locked: bool = True, stage_hook=None) -> dict:
    """Run (or resume) E6 for one variant. Stages: maps -> deletion -> sanity, each saved atomically and recorded
    with its SHA-256 in `manifest.json`; a saved stage is reloaded, never recomputed. With `locked`, the test
    lock is applied before any computation (frozen run, frozen checkpoint hash, not yet logged) and one log
    line is appended after the final result is saved. A logged run with a saved result is returned as is; a
    logged run without a saved result is refused. Metrics are not printed here.
    `stage_hook(name)` is called before each computed stage (used by tests to simulate interruptions)."""
    from src.evaluate import append_test_log, check_test_access, logged_runs

    d = Path(out_dir) / run_id
    d.mkdir(parents=True, exist_ok=True)
    man_path, res_path = d / "manifest.json", d / "result.json"
    sample = np.asarray(sample, dtype=np.int64)
    sample_sha = hashlib.sha256(sample.tobytes()).hexdigest()
    device = model_device(model)
    check_fp32(device)
    ident = {"run_id": run_id, "config_sha256": config_sha256, "checkpoint_sha256": checkpoint_sha256, "T": T,
             "sample_sha256": sample_sha, "sanity_positions": [int(p) for p in sanity_pos],
             "plate_positions": [int(p) for p in plate_pos], "method": spec["method"], "device": device_label(device)}
    man = json.load(open(man_path, encoding="utf-8")) if man_path.exists() else None
    if man is not None:
        bad = {k: (man["ident"].get(k), v) for k, v in ident.items() if man["ident"].get(k) != v}
        if bad:
            raise PermissionError(f"{run_id}: manifest differs from the current configuration: {list(bad)}")
        for name, st in man["stages"].items():
            if file_sha256(d / f"{name}.npz") != st["sha256"]:
                raise PermissionError(f"{run_id}: stage file {name}.npz differs from its manifest hash")

    if locked:
        if run_id in logged_runs(log_path):
            if man is not None and res_path.exists() and file_sha256(res_path) == man.get("result_sha256"):
                return json.load(open(res_path, encoding="utf-8"))
            raise PermissionError(f"{run_id} is logged but has no saved result: a repeat needs explicit approval")
        if man is not None and res_path.exists() and file_sha256(res_path) == man.get("result_sha256"):
            sha = check_test_access(run_id, freeze_path, log_path, checkpoint_path)  # saved but not yet logged
            append_test_log(log_path, run_id, commit, None, None, None, sha)
            return json.load(open(res_path, encoding="utf-8"))
        sha = check_test_access(run_id, freeze_path, log_path, checkpoint_path)
        if sha is not None and sha != checkpoint_sha256:
            raise PermissionError(f"{run_id}: checkpoint hash differs from the declared checkpoint_sha256")

    if man is None:
        man = {"ident": ident, "commit": commit, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "stages": {}}
        _atomic_json(man_path, man)
    x = to_float(images_u8[sample])
    y = np.asarray(labels)[sample]
    model.eval()

    def stage(name, fn):
        if name in man["stages"]:
            with np.load(d / f"{name}.npz") as z:
                return {k: z[k] for k in z.files}
        if stage_hook is not None:
            stage_hook(name)
        t0 = time.perf_counter()
        arrays = fn()
        sha = _atomic_npz(d / f"{name}.npz", **{k: v for k, v in arrays.items() if not k.startswith("_") and v is not None})
        man["stages"][name] = {"sha256": sha, "seconds": time.perf_counter() - t0, "date": time.strftime("%Y-%m-%d %H:%M:%S")}
        _atomic_json(man_path, man)
        with np.load(d / f"{name}.npz") as z:
            return {k: z[k] for k in z.files}

    def maps_fn():
        m = _maps_stage(spec["method"], model, x, plate_pos, batch_size)
        p0 = calibrated_probs(m["_logits"], T)
        m["p0_target"] = p0[np.arange(len(y)), m["target"]]
        m["correct0"] = m["target"] == y
        return m

    maps = stage("maps", maps_fn)
    maps64 = upsample(maps["maps_native"])
    dele = stage("deletion", lambda: deletion_scores(model, x, maps64, maps["target"], y, sample, T, batch_size))

    def sanity_fn():
        rnd = randomized_copy(spec["model"], device=device)
        xs = x[sanity_pos]
        if spec["method"] == "gradcam":
            g = gradcam(rnd, xs, target=maps["target"][sanity_pos])   # same images, same target class
            rmaps, r_nonfinite = g["maps"], g["n_nonfinite"]
        else:
            rmaps = attention_analysis(rnd, xs)["rollout"]
            r_nonfinite = (~np.isfinite(rmaps)).reshape(len(rmaps), -1).sum(1)
        tm = maps["maps_native"][sanity_pos]
        rho = np.array([spearman(a, b) for a, b in zip(tm, rmaps)])
        rho64 = np.array([spearman(a, b) for a, b in zip(upsample(tm), upsample(rmaps))])
        return {"random_maps_native": rmaps, "spearman_native": rho, "spearman_64": rho64,
                "random_n_nonfinite": r_nonfinite,
                "random_constant": np.ptp(rmaps.reshape(len(rmaps), -1), axis=1) == 0}

    sanity = stage("sanity", sanity_fn)
    result = summarize(run_id, spec, T, maps, dele, sanity, man)
    result["sample_sha256"] = sample_sha
    man["result_sha256"] = _atomic_json(res_path, result)
    man["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _atomic_json(man_path, man)
    if locked:
        append_test_log(log_path, run_id, commit, None, None, None, checkpoint_sha256)
    return result


def h6b_status(abs_ci_high, n_used: int) -> str:
    """H6b reading rule (fixed a priori): 'insufficient_pairs' if fewer than H6B_MIN_PAIRS usable correlations;
    otherwise 'supported' iff the 95 % CI upper bound of the mean |Spearman| is strictly below H6B_MAX_ABS_RHO."""
    if n_used < H6B_MIN_PAIRS or abs_ci_high is None:
        return "insufficient_pairs"
    return "supported" if abs_ci_high < H6B_MAX_ABS_RHO else "not_supported"


def _signed_and_abs(rho: np.ndarray) -> dict:
    finite = rho[np.isfinite(rho)]
    signed = bootstrap_mean(rho)
    signed["median"] = float(np.median(finite)) if len(finite) else None
    absolute = bootstrap_mean(np.abs(rho))       # same finite pairs, same bootstrap draws (same seed and size)
    absolute["median"] = float(np.median(np.abs(finite))) if len(finite) else None
    return {"signed": signed, "abs": absolute}


def sanity_summary(sanity: dict, trained_constant: np.ndarray) -> dict:
    """Sanity check over the sanity images: signed Spearman (mean, median, 95 % CI), mean |Spearman| (95 % CI),
    counts of constant maps, undefined correlations and usable pairs, and the H6b status (native grid = primary)."""
    rho = np.asarray(sanity["spearman_native"], float)
    n_used = int(np.isfinite(rho).sum())
    nat, s64 = _signed_and_abs(rho), _signed_and_abs(np.asarray(sanity["spearman_64"], float))
    out = {"n": int(len(rho)), "n_used": n_used, "n_undefined": int(len(rho) - n_used),
           "n_constant_trained": int(np.asarray(trained_constant).sum()),
           "n_constant_random": int(np.asarray(sanity["random_constant"]).sum()),
           "n_nonfinite_random": int((np.asarray(sanity["random_n_nonfinite"]) > 0).sum()),
           "spearman_native": nat["signed"], "abs_spearman_native": nat["abs"],
           "spearman_64": s64["signed"], "abs_spearman_64": s64["abs"],
           "H6b_threshold_abs": H6B_MAX_ABS_RHO, "H6b_min_pairs": H6B_MIN_PAIRS}
    out["H6b_status"] = h6b_status(nat["abs"]["ci95"][1], n_used)
    return out


def summarize(run_id, spec, T, maps, dele, sanity, man) -> dict:
    """Pre-registered aggregation (image level; images are not independent: 50 patients, ids unavailable)."""
    p0 = maps["p0_target"]
    deletion = {}
    for j, f in enumerate(FRACTIONS):
        g_drop = p0 - dele["guided_p"][j]
        r_drop = (p0[None] - dele["random_p"][j]).mean(0)      # mean over the 5 draws, per image
        deletion[f"{int(f * 100)}"] = {
            "k_pixels": k_pixels(f),
            "guided_drop": bootstrap_mean(g_drop), "random_drop": bootstrap_mean(r_drop),
            "paired_guided_minus_random": bootstrap_mean(g_drop - r_drop),
            "accuracy_guided": float(dele["guided_correct"][j].mean()),
            "accuracy_random": float(dele["random_correct"][j].mean()),
            "n_tie_at_cut": int(dele["tie_at_cut"][j].sum())}
    d25 = deletion["25"]["paired_guided_minus_random"]
    out = {"run_id": run_id, "source_run": spec["source_run"], "method": spec["method"], "T": T,
           "n_images": int(len(p0)), "n_constant_maps": int(maps["constant"].sum()),
           "n_nonfinite_maps": int((maps["n_nonfinite"] > 0).sum()),
           "accuracy_intact_sample": float(maps["correct0"].mean()), "deletion": deletion,
           "H6a_supported": bool(d25["ci95"][0] is not None and d25["ci95"][0] > 0),
           "sanity": sanity_summary(sanity, maps["constant"][np.asarray(man["ident"]["sanity_positions"], dtype=np.int64)]),
           "stage_seconds": {k: v["seconds"] for k, v in man["stages"].items()}}
    out["H6b_status"] = out["sanity"]["H6b_status"]
    out["H6b_supported"] = out["H6b_status"] == "supported"
    if "entropy" in maps:
        ent = maps["entropy"]                                     # images x layers x heads
        layer_mean = ent.mean(2)                                  # mean over heads
        rho_img = np.array([spearman(np.arange(ent.shape[1]), layer_mean[i]) for i in range(len(ent))])
        out["attention"] = {
            "parity_max_abs": float(maps["parity_max_abs"]),
            "entropy_layer_head_mean": ent.mean(0).tolist(),
            "entropy_norm_layer_head_mean": maps["entropy_norm"].mean(0).tolist(),
            "entropy_full_row_layer_head_mean": maps["entropy_full_row"].mean(0).tolist(),
            "cls_self_mass_layer_head_mean": maps["cls_self_mass"].mean(0).tolist(),
            "entropy_layer_ci": [bootstrap_mean(layer_mean[:, l]) for l in range(ent.shape[1])],
            "per_image_spearman_layer_entropy": bootstrap_mean(rho_img)}
        hi = out["attention"]["per_image_spearman_layer_entropy"]["ci95"][1]
        out["H6c_supported"] = bool(hi is not None and hi < 0)
    return out


def paired_variant_comparison(maps_a: dict, dele_a: dict, maps_b: dict, dele_b: dict, fraction_index: int = 1) -> dict:
    """Exploratory, pre-registered: difference (a - b) of the per-image guided-minus-random drop at 25 %, and
    per-image Spearman between the two variants' native maps (same images, same order)."""
    def effect(m, d):
        p0 = m["p0_target"]
        return (p0 - d["guided_p"][fraction_index]) - (p0[None] - d["random_p"][fraction_index]).mean(0)
    rho = [spearman(a, b) for a, b in zip(maps_a["maps_native"], maps_b["maps_native"])]
    return {"effect_difference": bootstrap_mean(effect(maps_a, dele_a) - effect(maps_b, dele_b)),
            "map_spearman": bootstrap_mean(rho)}


E6_CONFIG = {
    "precision": "fp32", "environment": "cpu (Colab CPU runtime); any GPU use needs separate approval",
    "gradcam": {"layer": "backbone.layer4", "grid": [7, 7], "class": "initially predicted (argmax of logits)",
                "score": "logit of the target class", "weights": "spatial mean of gradients", "relu": True},
    "attention": {"method": "explicit softmax(QK^T/sqrt(d_h)) from qkv (src.models.manual_attention)",
                  "fused_attention": "disabled", "parity_tolerance": 1e-5, "layers": 12, "heads": 3,
                  "rows": "CLS query -> 196 patches"},
    "rollout": {"head_fusion": "mean", "alpha": ROLLOUT_ALPHA, "identity": True, "row_renormalisation": True,
                "order": "R = A_12 ... A_1 (float64)", "readout": "CLS row without the CLS column", "grid": [14, 14]},
    "entropy": {"distribution": "CLS row restricted to the 196 patches, renormalised", "unit": "nats",
                "normalised": "divided by log(196)", "also_reported": ["full 197-token row entropy", "CLS->CLS mass"]},
    "upsampling": "bilinear, align_corners=False, to 64x64 (7x7 Grad-CAM, 14x14 rollout)",
    "deletion": {"fractions": list(FRACTIONS), "k_pixels": [k_pixels(f) for f in FRACTIONS],
                 "unit": "pixel position (3 channels together) on the 64x64 input", "fill": "mean colour of the intact image",
                 "guided_order": "descending upsampled relevance; ties by a fixed random permutation per image (stream 2)",
                 "random_draws": N_RANDOM, "random_orders": "permutation per (image, draw), stream 3, shared by all models, nested",
                 "score": "drop of softmax(z/T)[target], target fixed = prediction on the intact image",
                 "also": "accuracy after deletion (argmax vs true label)",
                 "methods": {"R18": "Grad-CAM", "DeiT": "rollout (raw attention is analysed, not used for deletion)"}},
    "sample": {"size": 900, "per_class": SAMPLE_PER_CLASS, "rule": "rng(0).choice without replacement, class by class 0..8, sorted within class",
               "same_images_for_all_variants": True},
    "sanity": {"n": SANITY_N, "subset": "first 100 positions of default_rng([0, 1]).permutation(900), sorted",
               "randomisation": "same architecture rebuilt with timm default initialisation (pretrained=False: no pretrained weights), torch.manual_seed(0), new object; all parameters re-initialised; BatchNorm statistics reset",
               "target": "same image and same target class as the trained model (Grad-CAM); rollout is class-agnostic",
               "metric": "Spearman (average ranks) on the native grid (primary) and on 64x64; NaN if a map is constant or non-finite, excluded and counted",
               "reported": "signed Spearman: mean, median, 95 % CI; mean |Spearman| (per-image absolute values) with 95 % CI and median; "
                           "counts of constant trained maps, constant randomised maps, non-finite randomised maps, undefined correlations and usable pairs"},
    "plate": {"n": 18, "rule": "per class, in sample order: (1) first M* error, else first flagged correct (tau of M*), else first image; "
                               "(2) first correct and accepted image, else next unchosen image; same 18 images for all variants",
              "source": "archived E2 test logits of M* and frozen T, tau of M* (E3)",
              "selection_basis": "M* correctness and acceptance only; the maps are never used to choose images"},
    "aggregation": {"unit": "image (50 patients, ids unavailable: not independent)", "bootstrap": {"n": N_BOOT, "seed": BOOT_SEED, "ci": "95 % percentile"},
                    "random_control": "mean over the 5 draws per image, then paired with the guided value of the same image",
                    "H6c_resampling": "images are resampled with their whole 12-layer entropy profile (one per-image Spearman per image)",
                    "interpretation": "CIs describe patch-level sampling variability only; they do not measure patient-level uncertainty"},
    "reading_rules": {
        "H6a": "per variant (4 variants): supported if the 95 % CI lower bound of the paired (guided - random) drop at 25 % is > 0",
        "H6b": f"per variant (4 variants): supported if at least {H6B_MIN_PAIRS} of the {SANITY_N} correlations are usable and the 95 % CI "
               f"upper bound of the mean |Spearman| (native grid, trained vs randomised) is strictly < {H6B_MAX_ABS_RHO}; "
               "'insufficient_pairs' (not demonstrated) if fewer usable correlations; the signed Spearman is reported as well",
        "H6b_threshold_note": f"{H6B_MAX_ABS_RHO} is an operational threshold fixed a priori for this project, not a universal norm",
        "H6c": "per DeiT variant (DEIT, M_FL, M_FL-AT; not R18): supported if the 95 % CI upper bound of the mean per-image Spearman(layer index, head-mean entropy) is < 0",
        "exploratory": "M_FL vs M_FL-AT and DEIT vs M_FL: paired difference of the 25 % effect and per-image map Spearman; CIs only, no verdict"},
    "reporting_rules": {"M_FL-AT": "no calibration metric (ECE, NLL, Brier, AURC, coverage) is computed from E6 outputs; its intact-sample accuracy is an E6 reference on a balanced 900-image sample, not an E3/E4 metric"},
}


def config_sha256(config: dict = None) -> str:
    return hashlib.sha256(json.dumps(config or E6_CONFIG, sort_keys=True).encode()).hexdigest()


# --------------------------------------------------------------------------- #
# GPU benchmark (validation only): tolerances fixed before the benchmark, CPU vs GPU comparison of saved stages.
# Not part of E6_CONFIG (the scientific configuration and its frozen hash are unchanged).
# --------------------------------------------------------------------------- #

E6_GPU_TOLERANCES = {
    "targets_identical": True,                 # predicted class of every image (maps stage)
    "p0_target_max_abs": 1e-4,                 # calibrated probability of the target on the intact image
    "correct0_identical": True,
    "maps_rel_max_abs": {"gradcam": 1e-3, "rollout": 1e-4},   # max |GPU - CPU| / max |CPU map|, per image
    "maps_spearman_min": 0.999,                # per image, non-constant maps
    "constant_flags_identical": True,
    "entropy_max_abs": 1e-4,                   # nats, every image x layer x head (and normalised, full-row entropy)
    "cls_self_mass_max_abs": 1e-5,
    "cls_rows_plate_max_abs": 1e-5,
    "parity_max_abs": 1e-5,                    # frozen T1 criterion, on the GPU itself
    "random_p_max_abs": 1e-3,                  # same masked images on both devices
    "random_correct_identical": True,
    "guided_mask_jaccard_min": 0.98,           # deleted set from the GPU map vs the CPU map, every image and fraction
    "guided_p_max_abs": 1e-2,
    "guided_correct_max_mismatch": 1,          # images, per fraction
    "mean_drop_max_abs": 1e-3,                 # guided, random and paired mean drops, every fraction
    "sanity_random_weights_identical": True,   # state hash of the randomised copy on both devices
    "sanity_spearman_max_abs": 1e-2,           # per image, defined correlations, native grid and 64x64
    "sanity_undefined_identical": True,
    "gpu_repeat_bitwise_identical": True,      # two GPU runs: every saved stage array identical
}


def _rel(a, b):
    scale = np.abs(a).reshape(len(a), -1).max(1)
    diff = np.abs(a - b).reshape(len(a), -1).max(1)
    return np.where(scale > 0, diff / np.where(scale > 0, scale, 1), diff)


def compare_runs(ref: dict, other: dict, method: str, tol: dict = None) -> dict:
    """Compare two runs of one variant (dicts with the loaded 'maps', 'deletion', 'sanity' stage arrays, the reference
    on CPU). Returns every measured quantity, its tolerance and a pass flag; `passed` is True only if all checks pass."""
    tol = tol or E6_GPU_TOLERANCES
    m0, m1, d0, d1, s0, s1 = ref["maps"], other["maps"], ref["deletion"], other["deletion"], ref["sanity"], other["sanity"]
    checks = {}

    def add(name, value, ok, limit):
        checks[name] = {"value": value, "tolerance": limit, "pass": bool(ok)}

    add("targets_identical", int((m0["target"] != m1["target"]).sum()), np.array_equal(m0["target"], m1["target"]), 0)
    v = float(np.abs(m0["p0_target"] - m1["p0_target"]).max()); add("p0_target_max_abs", v, v <= tol["p0_target_max_abs"], tol["p0_target_max_abs"])
    add("correct0_identical", int((m0["correct0"] != m1["correct0"]).sum()), np.array_equal(m0["correct0"], m1["correct0"]), 0)
    v = float(_rel(m0["maps_native"], m1["maps_native"]).max()); lim = tol["maps_rel_max_abs"][method]
    add("maps_rel_max_abs", v, v <= lim, lim)
    ok_maps = ~(m0["constant"] | m1["constant"])
    rho = [spearman(a, b) for a, b, k in zip(m0["maps_native"], m1["maps_native"], ok_maps) if k]
    v = float(np.nanmin(rho)) if len(rho) else None
    add("maps_spearman_min", v, v is None or v >= tol["maps_spearman_min"], tol["maps_spearman_min"])
    add("constant_flags_identical", int((m0["constant"] != m1["constant"]).sum()), np.array_equal(m0["constant"], m1["constant"]), 0)
    if "entropy" in m0:
        v = float(max(np.abs(m0[k] - m1[k]).max() for k in ("entropy", "entropy_norm", "entropy_full_row")))
        add("entropy_max_abs", v, v <= tol["entropy_max_abs"], tol["entropy_max_abs"])
        v = float(np.abs(m0["cls_self_mass"] - m1["cls_self_mass"]).max()); add("cls_self_mass_max_abs", v, v <= tol["cls_self_mass_max_abs"], tol["cls_self_mass_max_abs"])
        v = float(np.abs(m0["cls_rows_plate"] - m1["cls_rows_plate"]).max()); add("cls_rows_plate_max_abs", v, v <= tol["cls_rows_plate_max_abs"], tol["cls_rows_plate_max_abs"])
        v = float(m1["parity_max_abs"]); add("parity_max_abs", v, v < tol["parity_max_abs"], tol["parity_max_abs"])
    v = float(np.abs(d0["random_p"] - d1["random_p"]).max()); add("random_p_max_abs", v, v <= tol["random_p_max_abs"], tol["random_p_max_abs"])
    add("random_correct_identical", int((d0["random_correct"] != d1["random_correct"]).sum()), np.array_equal(d0["random_correct"], d1["random_correct"]), 0)
    g0, g1 = upsample(m0["maps_native"]), upsample(m1["maps_native"])
    ids = other.get("image_ids", np.arange(len(g0)))
    jac = []
    for i in range(len(g0)):
        o0, o1 = guided_order(g0[i], ids[i]), guided_order(g1[i], ids[i])
        for f in FRACTIONS:
            k = k_pixels(f)
            a, b = set(o0[:k].tolist()), set(o1[:k].tolist())
            jac.append(len(a & b) / len(a | b))
    v = float(min(jac)); add("guided_mask_jaccard_min", v, v >= tol["guided_mask_jaccard_min"], tol["guided_mask_jaccard_min"])
    v = float(np.abs(d0["guided_p"] - d1["guided_p"]).max()); add("guided_p_max_abs", v, v <= tol["guided_p_max_abs"], tol["guided_p_max_abs"])
    v = int((d0["guided_correct"] != d1["guided_correct"]).sum(1).max()); add("guided_correct_max_mismatch", v, v <= tol["guided_correct_max_mismatch"], tol["guided_correct_max_mismatch"])
    drops = []
    for j in range(len(FRACTIONS)):
        g_a, g_b = m0["p0_target"] - d0["guided_p"][j], m1["p0_target"] - d1["guided_p"][j]
        r_a, r_b = (m0["p0_target"][None] - d0["random_p"][j]).mean(0), (m1["p0_target"][None] - d1["random_p"][j]).mean(0)
        drops += [abs(g_a.mean() - g_b.mean()), abs(r_a.mean() - r_b.mean()), abs((g_a - r_a).mean() - (g_b - r_b).mean())]
    v = float(max(drops)); add("mean_drop_max_abs", v, v <= tol["mean_drop_max_abs"], tol["mean_drop_max_abs"])
    if "random_weights_sha256" in ref and "random_weights_sha256" in other:
        same = ref["random_weights_sha256"] == other["random_weights_sha256"]
        add("sanity_random_weights_identical", int(not same), same, 0)
    v = 0.0
    for key in ("spearman_native", "spearman_64"):
        a, b = s0[key], s1[key]
        both = np.isfinite(a) & np.isfinite(b)
        if both.any():
            v = max(v, float(np.abs(a[both] - b[both]).max()))
    add("sanity_spearman_max_abs", v, v <= tol["sanity_spearman_max_abs"], tol["sanity_spearman_max_abs"])
    same = np.array_equal(np.isnan(s0["spearman_native"]), np.isnan(s1["spearman_native"]))
    add("sanity_undefined_identical", int((np.isnan(s0["spearman_native"]) != np.isnan(s1["spearman_native"])).sum()), same, 0)
    return {"checks": checks, "passed": all(c["pass"] for c in checks.values())}


def stages_bitwise_identical(a: dict, b: dict) -> dict:
    """Run-to-run identity of two runs on the same device: every array of every stage, bit for bit."""
    diff = [f"{st}.{k}" for st in ("maps", "deletion", "sanity") for k in sorted(set(a[st]) | set(b[st]))
            if k not in a[st] or k not in b[st] or a[st][k].shape != b[st][k].shape
            or a[st][k].tobytes() != b[st][k].tobytes()]
    return {"identical": not diff, "differing_arrays": diff}
