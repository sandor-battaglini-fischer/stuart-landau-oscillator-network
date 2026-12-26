"""Generate a compact 2-panel vertical histogram figure comparing trained
final-state amplitude and phase-alignment distributions for IMDb (lambda=-0.10)
and sMNIST (lambda=+0.10), using cached data from
results/prx_revision/phase4_paper_figures/plots/imdb_vs_smnist_amp_phase_full_cache.npz.

Uses the unified main-text palette and typography from
analysis/prx_revision2/_style.py. Saves PNG (300 dpi) and PDF (vector) to
results/prx_revision2/.
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision2._style import (
    GRAY,
    LEGEND_KW,
    SINGLE_COL_WIDTH,
    revision2_rc,
    thesis_blue,
    thesis_red,
)

P4_PLOTS = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase4_paper_figures", "plots")
CACHE_NPZ = os.path.join(P4_PLOTS, "imdb_vs_smnist_amp_phase_full_cache.npz")
SUMMARY_JSON = os.path.join(P4_PLOTS, "imdb_vs_smnist_amp_phase_summary.json")
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision2")


def plot_peak_norm_hist(ax, vals, bins, color, alpha, lw, label):
    counts, edges = np.histogram(vals, bins=bins)
    heights = counts / max(float(counts.max()), 1.0)
    ax.bar(
        edges[:-1],
        heights,
        width=np.diff(edges),
        align="edge",
        color=color,
        alpha=alpha,
        edgecolor=color,
        linewidth=lw,
        label=label,
    )


def plot_compact():
    raw = np.load(CACHE_NPZ)
    with open(SUMMARY_JSON) as f:
        summary = json.load(f)

    cv_imdb = summary["imdb_N50_lam-0.10"]["mean_cv"]
    cv_sm = summary["smnist_N50_lam+0.10"]["mean_cv"]

    os.makedirs(OUT_DIR, exist_ok=True)
    rc = revision2_rc(**{
        "axes.titlesize": 18.5,
        "axes.labelsize": 17.0,
        "xtick.labelsize": 15.0,
        "ytick.labelsize": 15.0,
    })

    with plt.rc_context(rc):
        fig, (ax_a, ax_b) = plt.subplots(
            2, 1, figsize=(SINGLE_COL_WIDTH, 5.6), constrained_layout=True
        )
        fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.12, hspace=0.14)

        # Panel (a): Final amplitude distribution
        plot_peak_norm_hist(
            ax_a,
            raw["imdb_rel_mag"],
            np.linspace(0.0, 2.25, 52),
            thesis_blue,
            0.42,
            1.0,
            rf"IMDb ($\lambda=-0.10$, $\sigma/\mu={cv_imdb:.2f}$)",
        )
        plot_peak_norm_hist(
            ax_a,
            raw["sm_rel_mag"],
            np.linspace(0.0, 2.25, 130),
            thesis_red,
            0.65,
            0.9,
            rf"sMNIST ($\lambda=+0.10$, $\sigma/\mu={cv_sm:.2f}$)",
        )
        ax_a.axvline(1.0, color=GRAY, ls=":", lw=1.2)
        ax_a.set_xlim(0.0, 2.25)
        ax_a.set_ylim(0.0, 1.52)
        ax_a.set_yticks([0.0, 0.5, 1.0])
        ax_a.set_ylabel("Rel. freq.")
        ax_a.set_xlabel(r"Final amplitude relative to mean ($|z(T)| / \overline{|z|}$)")
        ax_a.set_title("(a) Final Amplitude Distribution", loc="left", pad=6)
        ax_a.grid(True, alpha=0.22, lw=0.6)
        ax_a.legend(
            loc="upper right",
            fontsize=11.0,
            handlelength=1.4,
            **LEGEND_KW,
        )

        # Panel (b): Phase / direction alignment distribution
        bins_p = np.linspace(-1.0, 1.0, 52)
        plot_peak_norm_hist(
            ax_b,
            raw["imdb_align"],
            bins_p,
            thesis_blue,
            0.42,
            1.0,
            r"IMDb ($\lambda=-0.10$)",
        )
        plot_peak_norm_hist(
            ax_b,
            raw["sm_align"],
            bins_p,
            thesis_red,
            0.55,
            1.0,
            r"sMNIST ($\lambda=+0.10$)",
        )
        ax_b.axvline(0.0, color=GRAY, ls=":", lw=1.2)
        ax_b.set_xlim(-1.02, 1.04)
        ax_b.set_ylim(0.0, 1.20)
        ax_b.set_yticks([0.0, 0.5, 1.0])
        ax_b.set_ylabel("Rel. freq.")
        ax_b.set_xlabel(r"Direction alignment with class mean ($\cos\angle(\mathbf{z}(T), \boldsymbol{\mu}_{\mathrm{class}})$)")
        ax_b.set_title("(b) Phase Alignment Distribution", loc="left", pad=6)
        ax_b.grid(True, alpha=0.22, lw=0.6)

        png_path = os.path.join(OUT_DIR, "fig_amp_phase_dist_compact.png")
        pdf_path = os.path.join(OUT_DIR, "fig_amp_phase_dist_compact.pdf")
        fig.savefig(png_path, dpi=300, bbox_inches="tight", transparent=True)
        fig.savefig(pdf_path, bbox_inches="tight", transparent=True)
        plt.close(fig)

    print(f"[prx_revision2] Saved -> {png_path} and {pdf_path}")


if __name__ == "__main__":
    plot_compact()
