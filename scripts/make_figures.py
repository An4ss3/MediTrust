"""Scientific figures of the final review, drawn from the archived public JSON files of results/ only.

The values are read through the same functions as the application (app/research_spaces.py, app/edge_space.py), so the
figures and the interface show the same numbers. Nothing is trained, evaluated or recomputed from test data.

    python scripts/make_figures.py                       # writes docs/figures/*.png
    python scripts/make_figures.py --private-curves DIR  # also writes the E1/E2 validation curves to DIR (outside Git)

The validation learning curves need the verified run summaries kept outside the public repository (runs/histories/E1E2,
decision D7-10); they are only written with --private-curves, to a directory given explicitly.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from app.config import AppConfig  # noqa: E402
from app.edge_space import edge_payload  # noqa: E402
from app.qr0 import QR0Store  # noqa: E402
from app.research_spaces import federated_payload, trust_payload  # noqa: E402
from app.results_store import ResultsStore  # noqa: E402

VIOLET, LILAC, TEAL, MINT, PINK, INK, GREY = "#6a45c9", "#b9a8e6", "#087358", "#7fc8b2", "#b84680", "#201d36", "#8a86a0"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 10, "axes.edgecolor": "#c9c5d8", "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.grid": True, "grid.color": "#ece9f4", "grid.linewidth": 0.8, "legend.frameon": False})
PCT = matplotlib.ticker.PercentFormatter(1.0, decimals=0)


def save(fig, path: Path, source: str):
    fig.tight_layout()
    fig.text(0.01, -0.01, "Source: " + source, fontsize=6.5, color=GREY, ha="left", va="top")
    fig.savefig(path, dpi=160, bbox_inches="tight", metadata={"Software": None})
    plt.close(fig)
    print("wrote", path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)


def fig_e3(t, out):
    c = t["calibration"]
    s, rc, tau = c["selective"], c["risk_coverage"], c["tau"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
    a.plot(rc["coverage"], rc["risk"], color=VIOLET, lw=1.8)
    a.fill_between(rc["coverage"], rc["risk"], color=VIOLET, alpha=0.08)
    a.axvline(s["coverage"], color=INK, ls=":", lw=1)
    a.axvline(tau["target_coverage"], color=PINK, ls="--", lw=1)
    a.scatter([s["coverage"]], [s["error_accepted"]], color=TEAL, zorder=3)
    a.annotate(f"τ = {tau['tau']}: coverage {100 * s['coverage']:.2f}%, error {100 * s['error_accepted']:.2f}%\n"
               f"{s['n_accepted']:,} accepted ({s['errors_accepted']} errors), {s['n_flagged']:,} flagged ({s['errors_flagged']} errors)",
               (s["coverage"], s["error_accepted"]), xytext=(0.03, 0.025), fontsize=7.5)
    a.text(tau["target_coverage"] + 0.005, 0.034, f"validation target {100 * tau['target_coverage']:.0f}%", color=PINK, fontsize=7)
    a.set(xlim=(0, 1), ylim=(0, 0.045), xlabel="Coverage", ylabel="Error among accepted",
          title=f"E3 · risk–coverage of M*\ntest, n = {c['n']:,}, AURC {c['aurc']:.5f}")
    a.xaxis.set_major_formatter(PCT); a.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=1))
    bins = [x for x in c["reliability"] if x["count"] >= 20]
    b.plot([0, 1], [0, 1], color=LILAC, ls="--", lw=1)
    b.plot([x["conf"] for x in bins], [x["acc"] for x in bins], color=PINK, marker="o", ms=4)
    b.set(xlim=(0.3, 1.0), ylim=(0, 1.02), xlabel="Mean confidence per bin (15 bins, bins with ≥ 20 images)", ylabel="Accuracy",
          title=f"E3 · reliability after temperature scaling\nT = {c['T']:.4f} · ECE {c['ece_T']:.4f} (T = 1: {c['ece_T1']:.4f})")
    b.xaxis.set_major_formatter(PCT); b.yaxis.set_major_formatter(PCT)
    save(fig, out / "E3_test_risk_coverage_reliability.png", "results/E3_test_summary.json (per_variant.E3-E2-DIR05-s0), results/freeze.json (E3-E2-DIR05-s0)")


def fig_e4(t, out):
    cv = t["robustness"]["curves"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for k, col, col2, lbl in (("m_fl", VIOLET, LILAC, "M_FL = M*"), ("m_fl_at", TEAL, MINT, "M_FL-AT (FGSM-RS 4/255)")):
        x, y = zip(*cv[k]["pgd10x1"]); ax.plot(x, y, color=col, marker="o", ms=4, label=lbl + " · PGD-10")
        x, y = zip(*cv[k]["fgsm"]); ax.plot(x, y, color=col2, ls="--", marker=".", label=lbl + " · FGSM")
    ax.set(xscale="symlog", xlim=(0, 17), ylim=(0, 1), xlabel="ε (× 1/255), L∞, white-box", ylabel="Accuracy",
           title=f"E4 · accuracy under attack (test, n = {cv['m_fl']['n']:,}, PyTorch models)")
    ax.set_xticks([0, 1, 2, 4, 8, 16]); ax.set_xticklabels(["0", "1", "2", "4", "8", "16"])
    ax.yaxis.set_major_formatter(PCT); ax.legend(fontsize=7.5)
    save(fig, out / "E4_test_attack_curves.png", "results/E4_test_summary.json (attacks, clean_reference, m_fl_at_clean)")


def fig_e6(t, out):
    rows = t["explanations"]["rows"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.25, 1]})
    for i, r in enumerate(rows):
        p = r["deletion"]["25"]["paired_guided_minus_random"]
        col = TEAL if p["ci95"][0] > 0 else PINK
        a.errorbar(p["mean"], i, xerr=[[p["mean"] - p["ci95"][0]], [p["ci95"][1] - p["mean"]]], fmt="o", color=col, capsize=3)
        a.text(p["ci95"][1] + 0.006, i, f"{p['mean']:+.4f}", va="center", fontsize=7.5)
    a.axvline(0, color=INK, lw=1)
    a.set_yticks(range(len(rows))); a.set_yticklabels([r["label"] for r in rows]); a.invert_yaxis()
    a.set(xlabel="Δ calibrated probability, guided − random (95% CI)",
          title=f"E6 · deletion test at 25%\ntest, n = {rows[0]['n_images']} images per model")
    a.set_xlim(-0.22, 0.17)
    a.grid(axis="y", visible=False)
    for i, r in enumerate(rows):
        s = r["sanity"]
        col = TEAL if s["status"] == "supported" else PINK
        b.errorbar(s["abs"]["mean"], i, xerr=[[s["abs"]["mean"] - s["abs"]["ci95"][0]], [s["abs"]["ci95"][1] - s["abs"]["mean"]]], fmt="s", color=col, capsize=3)
        b.text(s["abs"]["ci95"][1] + 0.015, i, f"{s['n_used']}/{s['n']} usable pairs" + ("" if s["status"] == "supported" else "\nnot conclusive (< 80)"), va="center", fontsize=7)
    b.axvline(0.5, color=PINK, ls="--", lw=1)
    b.set_yticks(range(len(rows))); b.set_yticklabels([]); b.invert_yaxis(); b.set_xlim(0, 0.6)
    b.set(xlabel="Mean |Spearman ρ|, trained vs randomised (95% CI)", title="E6 · weight-randomisation sanity check\nH6b threshold 0.5 (dashed), ≥ 80 usable pairs")
    b.grid(axis="y", visible=False)
    save(fig, out / "E6_test_deletion_sanity_summary.png", "results/E6/<run>/result.json (deletion.25, sanity), results/E6_config.json (reading rules)")


def fig_e2(f, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.5, 4.0), gridspec_kw={"width_ratios": [1, 1.45]})
    regs = f["regimes"]
    loc, iid = f["bootstrap"]["DIR05 - LOCAL"]["macro_f1"], f["bootstrap"]["IID - DIR05"]["macro_f1"]
    cols = [VIOLET, LILAC, TEAL, PINK]
    for i, r in enumerate(regs):
        m = r["macro_f1"]
        a.barh(i, m["mean"], color=cols[i], height=0.6)
        a.scatter(m["values"], [i] * len(m["values"]), color=INK, s=9, zorder=3)
        a.text(1.047, i, f"{100 * m['mean']:.2f}% ± {100 * m['std']:.2f}", va="center", ha="right", fontsize=7.5, color=INK, fontweight="bold")
    a.set_yticks(range(len(regs))); a.set_yticklabels([r["label"] for r in regs]); a.invert_yaxis()
    a.set(xlim=(0.80, 1.05), xlabel=f"Test macro F1 (n = {f['n_test']:,}) · dots: seeds or local client models",
          title=f"E2 · test macro F1 by training regime\nnon-IID − local {100 * loc['diff']:+.2f} pp [{100 * loc['ci95'][0]:.2f}, {100 * loc['ci95'][1]:.2f}] · "
                f"IID − non-IID CI [{100 * iid['ci95'][0]:.2f}, {100 * iid['ci95'][1]:+.2f}] pp")
    a.set_xticks([0.80, 0.85, 0.90, 0.95, 1.0]); a.xaxis.set_major_formatter(PCT); a.grid(axis="y", visible=False)
    cl, cls = f["clients"], f["classes"]
    M = np.array([c["class_counts"] for c in cl], dtype=float)
    b.imshow(np.sqrt(M / M.max()), cmap="Purples", vmin=0, vmax=1.1, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            b.text(j, i, f"{int(M[i, j]):,}\n{100 * cl[i]['local_test']['recall_per_class'][j]:.0f}%", ha="center", va="center", fontsize=6.3,
                   color="white" if M[i, j] / M.max() > 0.35 else INK)
    b.set_xticks(range(len(cls))); b.set_xticklabels([c[:5] for c in cls], fontsize=7)
    b.set_yticks(range(len(cl))); b.set_yticklabels([f"Client {c['client']} · F1 {100 * c['local_test']['macro_f1']:.1f}%" for c in cl], fontsize=7.5)
    b.grid(False)
    b.set_title(f"E2 · non-IID partition (Dirichlet α = {f['setup']['alpha']})\ncell: train images / local-only test recall")
    save(fig, out / "E2_test_regimes_partition.png", "results/E2_test_summary.json (aggregates, per_run, bootstrap), results/phase1_data_summary.json (partitions.DIR05)")


def fig_e5(e, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), gridspec_kw={"width_ratios": [0.6, 1.4]})
    sz = e["size"]
    a.bar(["FP32", "INT8 dynamic"], [sz["fp32"]["value"], sz["int8"]["value"]], color=[LILAC, VIOLET], width=0.6)
    for i, v in enumerate((sz["fp32"]["value"], sz["int8"]["value"])):
        a.text(i, v + 0.4, f"{v:.2f} MB", ha="center", fontsize=8)
    a.set(ylabel="ONNX file size (MB, 10^6 bytes)", ylim=(0, 26), title=f"E5 · size of M* (÷ {sz['ratio']['value']:.2f})")
    a.grid(axis="x", visible=False)
    ses = e["sessions"]
    x = np.arange(len(ses))
    for k, (m, th, col, lbl) in enumerate((("fp32", "t0", LILAC, "FP32 · auto threads"), ("int8", "t0", VIOLET, "INT8 · auto threads"),
                                            ("fp32", "t1", MINT, "FP32 · 1 thread"), ("int8", "t1", TEAL, "INT8 · 1 thread"))):
        p50 = [s["latency"][m][th]["p50_ms"] for s in ses]
        p95 = [s["latency"][m][th]["p95_ms"] for s in ses]
        pos = x + (k - 1.5) * 0.2
        b.bar(pos, p50, width=0.19, color=col, label=lbl)
        b.scatter(pos, p95, marker="_", color=INK, s=40, zorder=3)
    b.set_xticks(x); b.set_xticklabels([f"{s['label']}\n{s['hardware']['cpu_short']}" for s in ses], fontsize=7.5)
    b.set(ylabel="ONNX inference latency (ms), bar p50, tick p95", title=f"E5 · latency, batch 1, {e['bench']['n_images']} validation images (benchmark, not end-to-end)")
    b.legend(fontsize=7, ncol=2); b.grid(axis="x", visible=False)
    save(fig, out / "E5_size_latency.png", "results/QR0/QR0_table.json (efficiency), results/E5_benchmark/<session>/E5_latency_*.json, results/freeze.json")


def fig_curves(f, out):
    c = f["curves"]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for rid, col, ls, lbl in (("E2-DIR05", VIOLET, "-", "FedAvg non-IID"), ("E2-IID", TEAL, "-", "FedAvg IID"), ("E1-DEIT", PINK, "--", "Centralised DeiT")):
        for s in range(3):
            h = c[f"{rid}-s{s}"]
            ax.plot([x["step"] for x in h], [x["macro_f1"] for x in h], color=col, ls=ls, alpha=1 - 0.28 * s, marker="o", ms=2.5,
                    label=f"{lbl} (seeds 0–2)" if s == 0 else None)
    ax.set(xlabel="Round (FedAvg) or epoch (centralised)", ylabel="Validation macro F1", title="E1/E2 · validation macro F1 during training (validation, not test)")
    ax.yaxis.set_major_formatter(PCT); ax.legend(fontsize=7.5)
    save(fig, out / "E1E2_validation_learning_curves_PRIVATE.png", "runs/histories/E1E2 (verified run summaries, outside the public repository, D7-10)")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "figures")
    ap.add_argument("--private-curves", type=Path, default=None, help="directory outside Git for the E1/E2 learning curves")
    a = ap.parse_args()
    cfg = AppConfig()
    q, r = QR0Store(cfg), ResultsStore(cfg)
    a.out.mkdir(parents=True, exist_ok=True)
    t = trust_payload(q, r)
    fig_e3(t, a.out); fig_e4(t, a.out); fig_e6(t, a.out)
    f = federated_payload(q, r, cfg.artifacts_root / "histories" / "E1E2")
    fig_e2(f, a.out)
    fig_e5(edge_payload(q, r), a.out)
    if a.private_curves:
        if (a.private_curves.resolve()).is_relative_to(ROOT.resolve()) and not str(a.private_curves.resolve()).startswith(str((ROOT / "runs").resolve())):
            raise SystemExit("--private-curves must point outside the tracked tree (for example runs/ or a directory outside the repository)")
        if not f["curves"]:
            raise SystemExit("verified run summaries not found: " + f["curves_note"])
        a.private_curves.mkdir(parents=True, exist_ok=True)
        fig_curves(f, a.private_curves)


if __name__ == "__main__":
    main()
