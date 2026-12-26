"""High-density (10x = 8,000 samples) Phase vs. Magnitude Decision Analysis for Fig. 7a (IMDb) & Fig. 7b (sMNIST).

Fixes the unsigned |z| symmetry trap by:
  1. Using 10x test samples (8,000 each for IMDb and sMNIST).
  2. Showing both signed r(|z|, margin) and confidence r(|z|, |margin|) on Panel (0,0) so the +/- branches are unmistakable.
  3. Replacing scale-invariant Cohen's |d| bars with:
       - Panel (1,1): Per-node relative amplitude variation (CV = std(|z|) / mean(|z|)), directly measuring amplitude freedom vs. clamping.
       - Panel (1,2): 5-fold CV linear probe accuracy from Amplitude-only |z|, Phase-only [cos theta, sin theta], and Full [Re z, Im z].
"""
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import PALETTE, paper_rc, save_prx_figure
from analysis.readout_state_analysis import load_imdb_examples, load_smnist_examples
from training.train_imdb import DATA_DIR as IMDB_DATA_DIR, SLONWithEmbedding, load_imdb_data
from utils.device import resolve_device, seed_all
from utils.model_factory import build_oscillator
from utils.plotting_utils.readout_state import (
    _finite_corr,
    _leave_one_out_class_alignment,
    _logit_margin,
    class_colors,
    class_names,
    trace_readout_states,
)

P4_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase4_paper_figures")


def cv_linear_acc(X, y):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, C=1.0))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    return float(100.0 * scores.mean()), float(100.0 * scores.std())


def plot_10x_panel(task_name, z_re, z_im, z_mag, logits, labels, out_png):
    labels = np.asarray(labels, dtype=int)
    z_re = np.asarray(z_re, dtype=np.float64)
    z_im = np.asarray(z_im, dtype=np.float64)
    z_mag = np.asarray(z_mag, dtype=np.float64)
    margin = _logit_margin(logits, labels)

    mean_mag = np.nanmean(z_mag, axis=1)
    mean_re = np.nanmean(z_re, axis=1)
    mean_im = np.nanmean(z_im, axis=1)
    vectors = np.concatenate([z_re, z_im], axis=1)
    align = _leave_one_out_class_alignment(vectors, labels)

    safe_mag = np.maximum(z_mag, 1e-12)
    cos_th = z_re / safe_mag
    sin_th = z_im / safe_mag
    feat_amp = z_mag
    feat_phase = np.concatenate([cos_th, sin_th], axis=1)
    feat_full = vectors

    acc_amp, sd_amp = cv_linear_acc(feat_amp, labels)
    acc_phase, sd_phase = cv_linear_acc(feat_phase, labels)
    acc_full, sd_full = cv_linear_acc(feat_full, labels)

    r_mag = _finite_corr(mean_mag, margin)
    r_mag_abs = _finite_corr(mean_mag, np.abs(margin))
    r_re = _finite_corr(mean_re, margin)
    r_im = _finite_corr(mean_im, margin)
    r_align = _finite_corr(align, margin)

    # Per-node relative amplitude spread (CV = std / mean)
    node_cv = np.nanstd(z_mag, axis=0) / np.maximum(np.nanmean(z_mag, axis=0), 1e-12)
    mean_cv = float(np.nanmean(node_cv))

    classes = sorted(np.unique(labels).tolist())
    names = class_names(task_name, labels)
    colors = class_colors(task_name, labels)
    num_nodes = z_mag.shape[1]

    rc = paper_rc(**{
        "font.size": 19,
        "axes.titlesize": 20,
        "axes.labelsize": 20,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "legend.fontsize": 14,
    })
    leg_kw = dict(
        frameon=True, facecolor="white", framealpha=1.0, edgecolor="#cccccc",
        borderpad=0.35, labelspacing=0.22, handletextpad=0.35, markerscale=2.2,
    )

    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 3, figsize=(19.5, 11.8), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.14, h_pad=0.18, wspace=0.08, hspace=0.14)

        scatter_specs = [
            (
                axes[0, 0], mean_mag, r"Mean final $|z|$",
                rf"Logit vs $|z|$ ($r={r_mag:.2f}$, $r_{{|\mathrm{{m}}|}}={r_mag_abs:.2f}$)",
            ),
            (axes[0, 1], mean_re, r"Mean final $\mathrm{Re}\,z$", rf"Logit vs $\mathrm{{Re}}\,z$ ($r={r_re:.2f}$)"),
            (axes[0, 2], mean_im, r"Mean final $\mathrm{Im}\,z$", rf"Logit vs $\mathrm{{Im}}\,z$ ($r={r_im:.2f}$)"),
            (axes[1, 0], align, r"$\cos\angle(z(T), \mu_{\mathrm{class}})$", rf"Logit vs phase alignment ($r={r_align:.2f}$)"),
        ]

        for ax, xs, xlabel, title in scatter_specs:
            for c in classes:
                mask = labels == c
                ax.scatter(
                    xs[mask], margin[mask], s=5, alpha=0.22, color=colors[c],
                    edgecolors="none", rasterized=True, label=names[c],
                )
            for c in classes:
                mask = labels == c
                ax.scatter(
                    [np.nanmean(xs[mask])], [np.nanmean(margin[mask])],
                    s=85, color=colors[c], edgecolors="black", linewidths=1.3, zorder=6,
                )
            ax.axhline(0.0, color="0.45", ls="--", lw=1.0)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Logit margin")
            ax.set_title(title, pad=10)
            ax.grid(alpha=0.25)
            ax.legend(loc="best", ncol=2 if len(classes) > 4 else 1, **leg_kw)

        # Panel (1,1): Per-node relative amplitude variation CV = std(|z|) / mean(|z|)
        ax = axes[1, 1]
        x = np.arange(num_nodes)
        ax.bar(x, node_cv, width=0.68, color=PALETTE["blue"], edgecolor="black", linewidth=0.8)
        ax.axhline(mean_cv, color=PALETTE["red"], ls="--", lw=1.8, label=rf"Mean CV = {mean_cv:.2f}")
        ax.set_xlabel("Node")
        ax.set_ylabel(r"Amplitude CV ($\sigma_{|z|} / \mu_{|z|}$)")
        ax.set_title(r"Per-node amplitude spread (CV)", pad=10)
        ax.set_xticks(x if num_nodes <= 16 else np.linspace(0, num_nodes - 1, 8, dtype=int))
        ax.set_ylim(0.0, max(0.70, float(np.nanmax(node_cv)) * 1.18))
        ax.grid(axis="y", alpha=0.28)
        ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=1.0, edgecolor="#cccccc")

        # Panel (1,2): Linear readout accuracy (Amplitude-only vs Phase-only vs Full)
        ax = axes[1, 2]
        bars = [acc_amp, acc_phase, acc_full]
        errs = [sd_amp, sd_phase, sd_full]
        bcols = ["#333333", PALETTE["red"], PALETTE["blue"]]
        ax.bar([0, 1, 2], bars, yerr=errs, width=0.56, color=bcols, edgecolor="black",
               linewidth=0.9, capsize=5)
        for i, v in enumerate(bars):
            ax.text(i, min(v + errs[i] + 2.0, 102.0), f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=15.5, fontweight="bold")
        chance = 50.0 if len(classes) == 2 else 10.0
        ax.axhline(chance, color="0.45", ls=":", lw=1.3, label=f"Chance ({chance:.0f}%)")
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels([r"Amplitude $|z|$", r"Phase $[\cos\theta,\sin\theta]$", r"Full $[\mathrm{Re}\,z,\mathrm{Im}\,z]$"],
                           fontsize=15)
        ax.set_ylabel("5-fold linear readout acc. (%)")
        ax.set_title(f"Readout decoding ({len(labels):,} samples)", pad=10)
        ax.set_ylim(0, 108)
        ax.grid(axis="y", alpha=0.28)
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=1.0, edgecolor="#cccccc")

        save_prx_figure(fig, out_png)

    return {
        "n_samples": int(len(labels)),
        "r_mag_signed": r_mag,
        "r_mag_abs_margin": r_mag_abs,
        "r_re": r_re,
        "r_im": r_im,
        "r_align": r_align,
        "mean_amp_cv": mean_cv,
        "acc_amp_only": acc_amp,
        "acc_phase_only": acc_phase,
        "acc_full": acc_full,
    }


def main():
    device = resolve_device("cpu")
    summary_all = {}

    # 1. IMDb (10x = 4000 per class = 8000 samples)
    imdb_ckpt = os.path.join(P4_ROOT, "fig4a_imdb_n9_map", "imdb_n9_lamneg0p10_grneg0p10_s0", "checkpoint_best.pt")
    if os.path.isfile(imdb_ckpt):
        seed_all(1, device)
        cache_dir = os.path.join(IMDB_DATA_DIR, "imdb_cache")
        vocab, _, _ = load_imdb_data(cache_dir, 2, 175, force_reprocess=False)
        pad_idx = vocab.word2idx["<pad>"]
        model = SLONWithEmbedding(
            len(vocab), 100, 9, 2, 1.0, 0.04, 2.0 * math.pi / 175.0, 0.01, pad_idx,
            dropout=0.3, lambda_param=-0.10, gamma_real=-0.10, gamma_imag=0.0,
            dynamics="sl", use_tanh=True, integrator="rk4", substeps=1,
        ).to(device)
        model.load_state_dict(torch.load(imdb_ckpt, map_location=device, weights_only=True))
        inputs, labels, _, _ = load_imdb_examples(
            model, {"max_len": 175, "min_freq": 2}, n_per_class=4000, seed=1, device=device, cache_dir=cache_dir,
        )
        traced = trace_readout_states(model.slon, inputs, batch_size=256)
        out_png = os.path.join(P4_ROOT, "fig7a_imdb_readout", "imdb_phase_vs_magnitude_decision_10x.png")
        summary_all["imdb"] = plot_10x_panel(
            "imdb", traced["z_real"][-1], traced["z_imag"][-1], traced["z_magnitude"][-1],
            traced["logits"], labels, out_png,
        )
        print("[10x] IMDb:", json.dumps(summary_all["imdb"], indent=2), flush=True)

    # 2. sMNIST (10x = 800 per class = 8000 samples)
    smnist_ckpt = os.path.join(P4_ROOT, "fig7b_smnist_n16_ckpt", "smnist_N016_lampos0p00_rk4_h1_s0", "checkpoint_best.pt")
    if os.path.isfile(smnist_ckpt):
        seed_all(1, device)
        model = build_oscillator(
            "sl", 1, 16, 10, 1.0, 0.04, 2.0 * math.pi / 28.0, 0.01,
            lambda_param=0.0, gamma_real=-0.10, gamma_imag=0.0, use_tanh=True, integrator="rk4", substeps=1,
        ).to(device)
        model.load_state_dict(torch.load(smnist_ckpt, map_location=device, weights_only=True))
        inputs, labels, _ = load_smnist_examples(n_per_class=800, seed=1, shuffle=False, device=device)
        traced = trace_readout_states(model, inputs, batch_size=256)
        out_png = os.path.join(P4_ROOT, "fig7b_smnist_readout", "smnist_phase_vs_magnitude_decision_10x.png")
        summary_all["smnist"] = plot_10x_panel(
            "smnist", traced["z_real"][-1], traced["z_imag"][-1], traced["z_magnitude"][-1],
            traced["logits"], labels, out_png,
        )
        print("[10x] sMNIST:", json.dumps(summary_all["smnist"], indent=2), flush=True)


if __name__ == "__main__":
    main()
