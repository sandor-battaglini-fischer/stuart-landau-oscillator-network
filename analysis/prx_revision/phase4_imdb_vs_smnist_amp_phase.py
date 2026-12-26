"""Unified 2x3 Comparative Figure: IMDb (damped, N=50, lam=-0.10) vs. sMNIST (supercritical, N=50, lam=+0.10).

Combines the per-class scatter clarity of old Figs. 9 & 10 (8,000 test samples each, matched x-axes)
with direct quantitative comparison in Column 3:
  Row 0 (IMDb, lam=-0.10):  (a) Logit margin vs. normalized |z(T)| (Pos/Neg branches) | (b) Logit margin vs. phase alignment | (e) Overlaid amplitude distributions
  Row 1 (sMNIST, lam=+0.10): (c) Logit margin vs. normalized |z(T)| (10 digits, clamped!) | (d) Logit margin vs. phase alignment | (f) Quantitative 3-bar summary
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

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
P4_ROOT = os.path.join(REV_ROOT, "phase4_paper_figures")
OUT_PNG = os.path.join(REV_ROOT, "figures_png", "16_imdb_vs_smnist_amp_phase.png")
CACHE_NPZ = os.path.join(P4_ROOT, "plots", "imdb_vs_smnist_amp_phase_full_cache.npz")
OUT_JSON = os.path.join(P4_ROOT, "plots", "imdb_vs_smnist_amp_phase_summary.json")


def extract_stats(traced, labels):
    z_re = np.asarray(traced["z_real"][-1], dtype=np.float64)
    z_im = np.asarray(traced["z_imag"][-1], dtype=np.float64)
    z_mag = np.asarray(traced["z_magnitude"][-1], dtype=np.float64)
    logits = np.asarray(traced["logits"], dtype=np.float64)
    labels = np.asarray(labels, dtype=int)

    margin = _logit_margin(logits, labels)
    mean_mag = np.nanmean(z_mag, axis=1)
    rel_mag = mean_mag / max(float(np.nanmean(mean_mag)), 1e-12)
    node_cv = np.nanstd(z_mag, axis=0) / np.maximum(np.nanmean(z_mag, axis=0), 1e-12)
    mean_cv = float(np.nanmean(node_cv))

    vectors = np.concatenate([z_re, z_im], axis=1)
    align = _leave_one_out_class_alignment(vectors, labels)

    return {
        "rel_mag": rel_mag,
        "margin": margin,
        "align": align,
        "labels": labels,
        "mean_cv": mean_cv,
        "r_mag_signed": float(_finite_corr(mean_mag, margin)),
        "r_mag_abs": abs(float(_finite_corr(mean_mag, np.abs(margin)))),
        "r_align": float(_finite_corr(align, np.where(labels == 1, margin, -margin) if len(np.unique(labels)) == 2 else margin)),
    }


def plot_vertical_smart(st_imdb, st_sm):
    """3-block vertical single-column figure with aligned marginal distributions + per-class scatters + summary."""
    from matplotlib.gridspec import GridSpec

    rc = paper_rc(**{
        "font.size": 16,
        "axes.titlesize": 18,
        "axes.labelsize": 17,
        "xtick.labelsize": 14.5,
        "ytick.labelsize": 14.5,
        "legend.fontsize": 12.5,
    })
    leg_kw = dict(frameon=True, facecolor="white", framealpha=1.0, edgecolor="#cccccc")

    def plot_peak_norm_hist(ax, vals, bins, color, alpha, lw, label):
        counts, edges = np.histogram(vals, bins=bins)
        heights = counts / max(float(counts.max()), 1.0)
        ax.bar(
            edges[:-1], heights, width=np.diff(edges), align="edge",
            color=color, alpha=alpha, edgecolor=color, linewidth=lw, label=label,
        )

    def plot_class_scatter(ax, xs, ys, labels, task_key, xlim, vline_x, tag_text, leg_loc="best"):
        classes = sorted(np.unique(labels).tolist())
        names = class_names(task_key, labels)
        colors = class_colors(task_key, labels)
        for c in classes:
            m = labels == c
            ax.scatter(
                xs[m], ys[m], s=4.5, alpha=0.20, color=colors[c],
                edgecolors="none", rasterized=True, label=names[c],
            )
        for c in classes:
            m = labels == c
            ax.scatter(
                [np.nanmean(xs[m])], [np.nanmean(ys[m])],
                s=65, color=colors[c], edgecolors="black", linewidths=1.1, zorder=6,
            )
        ax.axhline(0.0, color="0.45", ls="--", lw=0.9)
        ax.axvline(vline_x, color="#444444", ls=":", lw=1.0)
        ax.set_xlim(*xlim)
        ax.set_ylabel("Logit margin")
        ax.grid(alpha=0.24)
        ax.text(
            0.02, 0.94, tag_text, transform=ax.transAxes,
            ha="left", va="top", fontsize=13.5, fontweight="bold", color="#1a1a1a",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#cccccc", alpha=1.0),
        )
        ax.legend(
            loc=leg_loc, ncol=2 if len(classes) > 4 else 1,
            borderpad=0.28, labelspacing=0.18, handletextpad=0.3, markerscale=2.2, **leg_kw,
        )

    with plt.rc_context(rc):
        fig = plt.figure(figsize=(8.0, 19.2))
        # Outer 2 blocks: (a) Amplitude, (b) Phase alignment
        outer = GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.0], hspace=0.26)

        # ---- Block (a): Amplitude (marginal dist + IMDb + sMNIST) ----
        gs_a = outer[0].subgridspec(3, 1, height_ratios=[0.78, 1.0, 1.0], hspace=0.10)
        ax_ah = fig.add_subplot(gs_a[0])
        ax_ai = fig.add_subplot(gs_a[1], sharex=ax_ah)
        ax_as = fig.add_subplot(gs_a[2], sharex=ax_ah)

        plot_peak_norm_hist(
            ax_ah, st_imdb["rel_mag"], np.linspace(0.0, 2.25, 52),
            PALETTE["blue"], 0.45, 1.1, r"IMDb ($\lambda=-0.10$)",
        )
        plot_peak_norm_hist(
            ax_ah, st_sm["rel_mag"], np.linspace(0.0, 2.25, 130),
            PALETTE["red"], 0.60, 1.0, r"sMNIST ($\lambda=+0.10$)",
        )
        ax_ah.axvline(1.0, color="#444444", ls=":", lw=1.0)
        ax_ah.set_xlim(0.0, 2.25)
        ax_ah.set_ylim(0.0, 1.38)
        ax_ah.set_yticks([0.0, 0.5, 1.0])
        ax_ah.set_ylabel("Rel. freq.", fontsize=15)
        ax_ah.set_title("(a) Final amplitude: distribution and decision margin", loc="left", pad=10)
        ax_ah.grid(alpha=0.22)
        ax_ah.legend(loc="upper right", ncol=2, fontsize=12.5, **leg_kw)
        plt.setp(ax_ah.get_xticklabels(), visible=False)

        plot_class_scatter(
            ax_ai, st_imdb["rel_mag"], st_imdb["margin"], st_imdb["labels"], "imdb",
            xlim=(0.0, 2.25), vline_x=1.0,
            tag_text=rf"IMDb ($\sigma/\mu={st_imdb['mean_cv']:.2f}$, $r_{{|\mathrm{{m}}|}}={st_imdb['r_mag_abs']:.2f}$)",
            leg_loc="lower right",
        )
        plt.setp(ax_ai.get_xticklabels(), visible=False)

        plot_class_scatter(
            ax_as, st_sm["rel_mag"], st_sm["margin"], st_sm["labels"], "smnist",
            xlim=(0.0, 2.25), vline_x=1.0,
            tag_text=rf"sMNIST ($\sigma/\mu={st_sm['mean_cv']:.2f}$, $r_{{|\mathrm{{m}}|}}={st_sm['r_mag_abs']:.2f}$)",
            leg_loc="lower right",
        )
        ax_as.set_xlabel(r"Final amplitude relative to mean ($|z(T)| / \overline{|z|}$)", labelpad=6)

        # ---- Block (b): Phase alignment (marginal dist + IMDb + sMNIST) ----
        gs_b = outer[1].subgridspec(3, 1, height_ratios=[0.78, 1.0, 1.0], hspace=0.10)
        ax_ph = fig.add_subplot(gs_b[0])
        ax_pi = fig.add_subplot(gs_b[1], sharex=ax_ph)
        ax_ps = fig.add_subplot(gs_b[2], sharex=ax_ph)

        bins_p = np.linspace(-1.0, 1.0, 52)
        plot_peak_norm_hist(ax_ph, st_imdb["align"], bins_p, PALETTE["blue"], 0.45, 1.1, r"IMDb ($\lambda=-0.10$)")
        plot_peak_norm_hist(ax_ph, st_sm["align"], bins_p, PALETTE["red"], 0.55, 1.1, r"sMNIST ($\lambda=+0.10$)")
        ax_ph.axvline(0.0, color="#444444", ls=":", lw=1.0)
        ax_ph.set_xlim(-1.02, 1.04)
        ax_ph.set_ylim(0.0, 1.38)
        ax_ph.set_yticks([0.0, 0.5, 1.0])
        ax_ph.set_ylabel("Rel. freq.", fontsize=15)
        ax_ph.set_title("(b) Phase alignment: distribution and decision margin", loc="left", pad=10)
        ax_ph.grid(alpha=0.22)
        ax_ph.legend(loc="upper left", ncol=2, fontsize=12.5, **leg_kw)
        plt.setp(ax_ph.get_xticklabels(), visible=False)

        plot_class_scatter(
            ax_pi, st_imdb["align"], st_imdb["margin"], st_imdb["labels"], "imdb",
            xlim=(-1.02, 1.04), vline_x=0.0,
            tag_text=rf"IMDb ($r_{{\mathrm{{true}}}}={st_imdb['r_align']:.2f}$)",
            leg_loc="lower left",
        )
        plt.setp(ax_pi.get_xticklabels(), visible=False)

        plot_class_scatter(
            ax_ps, st_sm["align"], st_sm["margin"], st_sm["labels"], "smnist",
            xlim=(-1.02, 1.04), vline_x=0.0,
            tag_text=rf"sMNIST ($r_{{\mathrm{{true}}}}={st_sm['r_align']:.2f}$)",
            leg_loc="lower left",
        )
        ax_ps.set_xlabel(r"Direction alignment with class mean ($\cos\angle(\mathbf{z}(T), \boldsymbol{\mu}_{\mathrm{class}})$)", labelpad=6)

        fig.align_ylabels([ax_ah, ax_ai, ax_as, ax_ph, ax_pi, ax_ps])
        save_prx_figure(fig, os.path.join(P4_ROOT, "plots", "imdb_vs_smnist_amp_phase.png"), OUT_PNG)
    print(f"Saved vertical smart {OUT_PNG}", flush=True)


def plot_2x3(st_imdb, st_sm):
    rc = paper_rc(**{
        "font.size": 18,
        "axes.titlesize": 19.5,
        "axes.labelsize": 19,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "legend.fontsize": 13.5,
    })
    leg_kw = dict(frameon=True, facecolor="white", framealpha=1.0, edgecolor="#cccccc")

    def plot_scatter(ax, xs, ys, labels, task_key, xlabel, title, xlim, leg_loc="best"):
        classes = sorted(np.unique(labels).tolist())
        names = class_names(task_key, labels)
        colors = class_colors(task_key, labels)
        for c in classes:
            m = labels == c
            ax.scatter(
                xs[m], ys[m], s=5, alpha=0.22, color=colors[c],
                edgecolors="none", rasterized=True, label=names[c],
            )
        for c in classes:
            m = labels == c
            ax.scatter(
                [np.nanmean(xs[m])], [np.nanmean(ys[m])],
                s=75, color=colors[c], edgecolors="black", linewidths=1.2, zorder=6,
            )
        ax.axhline(0.0, color="0.45", ls="--", lw=1.0)
        ax.set_xlim(*xlim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Logit margin")
        ax.set_title(title, loc="left", pad=8)
        ax.grid(alpha=0.25)
        ax.legend(
            loc=leg_loc, ncol=2 if len(classes) > 4 else 1,
            borderpad=0.32, labelspacing=0.2, handletextpad=0.35, markerscale=2.2, **leg_kw,
        )

    def plot_peak_norm_hist(ax, vals, bins, color, alpha, lw, label):
        counts, edges = np.histogram(vals, bins=bins)
        heights = counts / max(float(counts.max()), 1.0)
        ax.bar(
            edges[:-1], heights, width=np.diff(edges), align="edge",
            color=color, alpha=alpha, edgecolor=color, linewidth=lw, label=label,
        )

    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 3, figsize=(20.5, 11.4), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.14, h_pad=0.18, wspace=0.07, hspace=0.14)

        # Row 0: IMDb (damped, lam=-0.10)
        plot_scatter(
            axes[0, 0], st_imdb["rel_mag"], st_imdb["margin"], st_imdb["labels"], "imdb",
            r"Final amplitude relative to mean ($|z(T)| / \overline{|z|}$)",
            rf"(a) IMDb ($\lambda=-0.10$): Amplitude ($r_{{|\mathrm{{m}}|}}={st_imdb['r_mag_abs']:.2f}$)",
            xlim=(0.0, 2.25), leg_loc="upper right",
        )
        axes[0, 0].axvline(1.0, color="#444444", ls=":", lw=1.1)

        plot_scatter(
            axes[0, 1], st_imdb["align"], st_imdb["margin"], st_imdb["labels"], "imdb",
            r"Direction alignment $\cos\angle(\mathbf{z}(T), \boldsymbol{\mu}_{\mathrm{class}})$",
            rf"(b) IMDb ($\lambda=-0.10$): Alignment ($r_{{\mathrm{{true}}}}={st_imdb['r_align']:.2f}$)",
            xlim=(-1.02, 1.05), leg_loc="lower left",
        )
        axes[0, 1].axvline(0.0, color="#444444", ls=":", lw=1.1)

        # Row 1: sMNIST (supercritical, lam=+0.10)
        plot_scatter(
            axes[1, 0], st_sm["rel_mag"], st_sm["margin"], st_sm["labels"], "smnist",
            r"Final amplitude relative to mean ($|z(T)| / \overline{|z|}$)",
            rf"(d) sMNIST ($\lambda=+0.10$): Amplitude ($r_{{|\mathrm{{m}}|}}={st_sm['r_mag_abs']:.2f}$)",
            xlim=(0.0, 2.25), leg_loc="lower right",
        )
        axes[1, 0].axvline(1.0, color="#444444", ls=":", lw=1.1)

        plot_scatter(
            axes[1, 1], st_sm["align"], st_sm["margin"], st_sm["labels"], "smnist",
            r"Direction alignment $\cos\angle(\mathbf{z}(T), \boldsymbol{\mu}_{\mathrm{class}})$",
            rf"(e) sMNIST ($\lambda=+0.10$): Alignment ($r_{{\mathrm{{true}}}}={st_sm['r_align']:.2f}$)",
            xlim=(-1.02, 1.05), leg_loc="upper left",
        )
        axes[1, 1].axvline(0.0, color="#444444", ls=":", lw=1.1)

        # Col 2, Row 0: Overlaid Final Amplitude Distributions
        ax = axes[0, 2]
        plot_peak_norm_hist(
            ax, st_imdb["rel_mag"], np.linspace(0.0, 2.25, 52),
            PALETTE["blue"], 0.45, 1.2, rf"IMDb ($\sigma/\mu={st_imdb['mean_cv']:.2f}$)",
        )
        plot_peak_norm_hist(
            ax, st_sm["rel_mag"], np.linspace(0.0, 2.25, 130),
            PALETTE["red"], 0.60, 1.0, rf"sMNIST ($\sigma/\mu={st_sm['mean_cv']:.2f}$)",
        )
        ax.axvline(1.0, color="#333333", ls=":", lw=1.2)
        ax.set_xlim(0.0, 2.25)
        ax.set_ylim(0.0, 1.28)
        ax.set_yticks([0.0, 0.5, 1.0])
        ax.set_xlabel(r"Final amplitude relative to mean ($|z(T)| / \overline{|z|}$)")
        ax.set_ylabel("Relative frequency")
        ax.set_title("(c) Final amplitude spread", loc="left", pad=8)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", **leg_kw)

        # Col 2, Row 1: Quantitative Summary Bars
        ax = axes[1, 2]
        metrics = [
            "Amplitude\nspread\n" + r"($\sigma_{|z|} / \mu_{|z|}$)",
            "Amplitude vs.\n|logit margin|\n" + r"(Pearson $r$)",
            "Phase alignment\nvs. true margin\n" + r"(Pearson $r$)",
        ]
        vals_im = [st_imdb["mean_cv"], st_imdb["r_mag_abs"], max(0.0, st_imdb["r_align"])]
        vals_sm = [st_sm["mean_cv"], st_sm["r_mag_abs"], max(0.0, st_sm["r_align"])]
        x = np.arange(len(metrics))
        w = 0.34
        b1 = ax.bar(x - w / 2, vals_im, w, color=PALETTE["blue"], edgecolor="black", lw=1.0, label=r"IMDb ($\lambda=-0.10$)")
        b2 = ax.bar(x + w / 2, vals_sm, w, color=PALETTE["red"], edgecolor="black", lw=1.0, label=r"sMNIST ($\lambda=+0.10$)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, h + 0.025, f"{h:.2f}",
                        ha="center", va="bottom", fontsize=14.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=14)
        ax.set_ylim(0.0, 1.24)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.set_ylabel("Spread / correlation")
        ax.set_title("(f) Amplitude vs. phase summary", loc="left", pad=8)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(loc="upper right", **leg_kw)

        save_prx_figure(fig, os.path.join(P4_ROOT, "plots", "imdb_vs_smnist_amp_phase.png"), OUT_PNG)
    print(f"Saved {OUT_PNG}", flush=True)


def main():
    if os.path.isfile(CACHE_NPZ) and "--recompute" not in sys.argv:
        raw = np.load(CACHE_NPZ)
        summary = json.load(open(OUT_JSON))
        st_imdb = {
            "rel_mag": raw["imdb_rel_mag"], "margin": raw["imdb_margin"],
            "align": raw["imdb_align"], "labels": raw["imdb_labels"],
            **summary["imdb_N50_lam-0.10"],
        }
        m_true_im = np.where(st_imdb["labels"] == 1, st_imdb["margin"], -st_imdb["margin"])
        st_imdb["r_align"] = float(_finite_corr(st_imdb["align"], m_true_im))
        st_sm = {
            "rel_mag": raw["sm_rel_mag"], "margin": raw["sm_margin"],
            "align": raw["sm_align"], "labels": raw["sm_labels"],
            **summary["smnist_N50_lam+0.10"],
        }
        plot_vertical_smart(st_imdb, st_sm)
        return

    device = resolve_device("cpu")

    # 1. IMDb N=50 (lam=-0.10, gr=-0.10) from Fig. 4a
    imdb_ckpt = os.path.join(P4_ROOT, "fig4a_imdb_map", "imdb_lamneg0p10_grneg0p10_s0", "checkpoint_best.pt")
    seed_all(1, device)
    cache_dir = os.path.join(IMDB_DATA_DIR, "imdb_cache")
    vocab, _, _ = load_imdb_data(cache_dir, 2, 175, force_reprocess=False)
    pad_idx = vocab.word2idx["<pad>"]
    imdb_model = SLONWithEmbedding(
        len(vocab), 100, 50, 2, 1.0, 0.04, 2.0 * math.pi / 175.0, 0.01, pad_idx,
        dropout=0.3, lambda_param=-0.10, gamma_real=-0.10, gamma_imag=0.0,
        dynamics="sl", use_tanh=True, integrator="rk4", substeps=1,
    ).to(device)
    imdb_model.load_state_dict(torch.load(imdb_ckpt, map_location=device, weights_only=True))
    imdb_in, imdb_lbl, _, _ = load_imdb_examples(
        imdb_model, {"max_len": 175, "min_freq": 2}, n_per_class=4000, seed=1, device=device, cache_dir=cache_dir,
    )
    imdb_traced = trace_readout_states(imdb_model.slon, imdb_in, batch_size=256)
    st_imdb = extract_stats(imdb_traced, imdb_lbl)

    # 2. sMNIST N=50 (lam=+0.10, gr=-0.10) from Fig. 4b
    sm_ckpt = os.path.join(P4_ROOT, "fig4b_smnist_map", "smnist_lampos0p10_grneg0p10_s0", "checkpoint_best.pt")
    seed_all(1, device)
    sm_model = build_oscillator(
        "sl", 1, 50, 10, 1.0, 0.04, 2.0 * math.pi / 28.0, 0.01,
        lambda_param=0.10, gamma_real=-0.10, gamma_imag=0.0,
        use_tanh=True, integrator="rk4", substeps=1,
    ).to(device)
    sm_model.load_state_dict(torch.load(sm_ckpt, map_location=device, weights_only=True))
    sm_in, sm_lbl, _ = load_smnist_examples(n_per_class=800, seed=1, shuffle=False, device=device)
    sm_traced = trace_readout_states(sm_model, sm_in, batch_size=256)
    st_sm = extract_stats(sm_traced, sm_lbl)

    os.makedirs(os.path.dirname(CACHE_NPZ), exist_ok=True)
    np.savez_compressed(
        CACHE_NPZ,
        imdb_rel_mag=st_imdb["rel_mag"], imdb_margin=st_imdb["margin"],
        imdb_align=st_imdb["align"], imdb_labels=st_imdb["labels"],
        sm_rel_mag=st_sm["rel_mag"], sm_margin=st_sm["margin"],
        sm_align=st_sm["align"], sm_labels=st_sm["labels"],
    )
    summary = {
        "imdb_N50_lam-0.10": {k: v for k, v in st_imdb.items() if not isinstance(v, np.ndarray)},
        "smnist_N50_lam+0.10": {k: v for k, v in st_sm.items() if not isinstance(v, np.ndarray)},
    }
    with open(OUT_JSON, "w") as f:
        json.dump(summary, f, indent=2)
    plot_2x3(st_imdb, st_sm)


if __name__ == "__main__":
    main()
