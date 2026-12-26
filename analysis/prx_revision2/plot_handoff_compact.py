"""Generate a compact single-panel version of the untrained regime-handoff
figure (Fig. S8 / 14_slon_regime_handoff_untrained.png), combining:
  - Left axis: Linear capacity (Full, Phase-only, Amplitude-only) [dims]
  - Right axis: Mean retained lag tau_bar [steps]

Uses the unified main-text palette and typography from
analysis/prx_revision2/_style.py and shaded +/- 1 SD bands across seeds.
Saves PNG (300 dpi) and PDF (vector) to results/prx_revision2/.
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
    CHARCOAL,
    GRAY,
    IFISC_GREEN_DARK,
    LEGEND_KW,
    SINGLE_COL_WIDTH,
    revision2_rc,
    thesis_blue,
    thesis_red,
)

DATA_PATH = os.path.join(
    PROJECT_ROOT, "results", "prx_revision", "task6_ipc", "handoff_results.json"
)
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision2")

LAMBDAS_13 = [
    -0.50, -0.40, -0.30, -0.20, -0.10, -0.05,
    0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50,
]


def load_stats():
    with open(DATA_PATH) as f:
        results = json.load(f)

    def stats(lam, key):
        vals = [
            r[key]
            for r in results
            if r["group"] == "untrained" and abs(r["lam"] - lam) < 1e-9
        ]
        if not vals:
            return np.nan, np.nan
        return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

    out = {}
    for key in ("c_full", "c_phase", "c_amp", "mean_lag"):
        means = np.array([stats(l, key)[0] for l in LAMBDAS_13])
        sds = np.array([stats(l, key)[1] for l in LAMBDAS_13])
        out[key] = (means, sds)
    return out


def plot_compact():
    data = load_stats()
    os.makedirs(OUT_DIR, exist_ok=True)
    lams = np.asarray(LAMBDAS_13)

    rc = revision2_rc()
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, 4.7), constrained_layout=True)

        # Hopf boundary and subtle regime cue
        ax.axvline(0.0, color=GRAY, ls=":", lw=1.4, zorder=1)
        ax.text(
            0.25, 0.96, "Damped", transform=ax.transAxes,
            ha="center", va="top", fontsize=12.5, style="italic", color=GRAY,
        )
        ax.text(
            0.75, 0.96, "Limit cycle", transform=ax.transAxes,
            ha="center", va="top", fontsize=12.5, style="italic", color=GRAY,
        )

        # Left axis: Linear capacity (Full, Phase-only, Amplitude-only)
        cap_series = [
            ("c_full", r"Full $[z_r, z_i]$", CHARCOAL, "D", "-", 2.3),
            ("c_phase", r"Phase-only $[\cos\theta, \sin\theta]$", thesis_red, "o", "-", 2.3),
            ("c_amp", r"Amplitude-only $|z|$", IFISC_GREEN_DARK, "^", "--", 2.1),
        ]
        cap_handles = []
        for key, lbl, col, mk, ls, lw in cap_series:
            m, s = data[key]
            ax.fill_between(
                lams, np.maximum(m - s, 0.0), m + s,
                color=col, alpha=0.14, linewidth=0, zorder=2,
            )
            (ln,) = ax.plot(
                lams, m, marker=mk, markersize=6.4, lw=lw, ls=ls,
                color=col, label=lbl, zorder=3,
            )
            cap_handles.append(ln)

        ax.set_xlabel(r"Bifurcation parameter $\lambda$")
        ax.set_ylabel("Linear capacity (dims)", color=CHARCOAL)
        ax.tick_params(axis="y", labelcolor=CHARCOAL)
        ax.set_xlim(-0.55, 0.55)
        ax.set_ylim(0, 30)
        ax.set_yticks([0, 5, 10, 15, 20, 25, 30])
        ax.grid(True, alpha=0.28, zorder=0)

        # Right axis: Mean retained lag
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(thesis_blue)
        ax2.grid(False)

        ml_m, ml_s = data["mean_lag"]
        ax2.fill_between(
            lams, np.maximum(ml_m - ml_s, 0.0), ml_m + ml_s,
            color=thesis_blue, alpha=0.14, linewidth=0, zorder=2,
        )
        (lag_ln,) = ax2.plot(
            lams, ml_m, marker="s", markersize=6.2, lw=2.3, ls="-.",
            color=thesis_blue, label=r"Mean lag $\bar{\tau}$ (right axis)", zorder=4,
        )
        ax2.set_ylabel(r"Mean retained lag $\bar{\tau}$ (steps)", color=thesis_blue)
        ax2.tick_params(axis="y", colors=thesis_blue, labelcolor=thesis_blue)
        ax2.set_ylim(0, 130)
        ax2.set_yticks([0, 20, 40, 60, 80, 100, 120])

        # Single combined legend in the open upper-left region
        all_handles = cap_handles + [lag_ln]
        leg = ax.legend(
            all_handles,
            [h.get_label() for h in all_handles],
            loc="upper left",
            bbox_to_anchor=(0.015, 0.90),
            fontsize=11.2,
            handlelength=1.8,
            **LEGEND_KW,
        )
        leg.set_zorder(10)
        # Tint the right-axis legend label to match the right axis
        leg.get_texts()[-1].set_color(thesis_blue)

        png_path = os.path.join(OUT_DIR, "fig_handoff_compact.png")
        pdf_path = os.path.join(OUT_DIR, "fig_handoff_compact.pdf")
        fig.savefig(png_path, dpi=300, bbox_inches="tight", transparent=True)
        fig.savefig(pdf_path, bbox_inches="tight", transparent=True)
        plt.close(fig)

    print(f"[prx_revision2] Saved -> {png_path} and {pdf_path}")


if __name__ == "__main__":
    plot_compact()
