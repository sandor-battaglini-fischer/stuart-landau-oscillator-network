"""Plot the single-experiment (reset-to-zero, z(0)=0, T=200, M=4000, 3 seeds)
capacity and memory-lag handoff figure from
results/prx_revision2/reset_capacity_results.json.

Clean minimalist PRX styling:
  - Uniform solid lines and crisp circle markers (no mixed marker shapes or
    dash-dot patterns).
  - Consistent +/- 1 SD shaded bands across all curves, plus a very light
    area tint under Full capacity to frame the total envelope.
  - Three color families anchored on utils/plotting_utils/style.py:
      * Red family (left axis): Full, Nonlinear (deg. 2-3), Linear (deg. 1)
      * IFISC-green family (left axis): Phase only, Amplitude only
      * Blue (right axis): Mean memory lag tau_bar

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
    GRAY,
    LEGEND_KW,
    SINGLE_COL_WIDTH,
    revision2_rc,
    thesis_blue,
    thesis_red,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision2")
DATA_JSON = os.path.join(OUT_DIR, "reset_capacity_results.json")

LAMBDAS_13 = [
    -0.50, -0.40, -0.30, -0.20, -0.10, -0.05,
    0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50,
]

# Color hierarchy: Full = black, Nonlinear = dark red, Linear = lighter reds
FULL_BLACK = (0.12, 0.12, 0.12)
NL_DARK_RED = (0.58, 0.08, 0.15)
LIN_RED = (0.86, 0.34, 0.38)
LIN_SUB_RED = (0.93, 0.58, 0.62)


def load_stats():
    with open(DATA_JSON) as f:
        rows = json.load(f)

    keys = ("c_tot", "c_nl", "c1", "c_phase", "c_amp", "mean_lag")
    out = {}
    for k in keys:
        means, sds = [], []
        for lam in LAMBDAS_13:
            vals = [r[k] for r in rows if abs(r["lam"] - lam) < 1e-9]
            arr = np.asarray(vals, dtype=float)
            means.append(float(np.mean(arr)))
            sds.append(float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0))
        out[k] = (np.asarray(means), np.asarray(sds))
    return out


def plot_single():
    data = load_stats()
    os.makedirs(OUT_DIR, exist_ok=True)
    lams = np.asarray(LAMBDAS_13)

    rc = revision2_rc()
    dot_kw = dict(marker="o", markersize=4.6, markeredgewidth=0.0)

    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(SINGLE_COL_WIDTH, 5.3), constrained_layout=True)

        # Hopf boundary and regime labels
        ax.axvline(0.0, color=GRAY, ls=":", lw=1.2, alpha=0.8, zorder=1)
        ax.text(
            0.25, 0.965, "Damped", transform=ax.transAxes,
            ha="center", va="top", fontsize=12.5, style="italic", color=GRAY,
        )
        ax.text(
            0.75, 0.965, "Limit cycle", transform=ax.transAxes,
            ha="center", va="top", fontsize=12.5, style="italic", color=GRAY,
        )

        # Very light area fill under Full capacity to frame the total envelope
        full_m, _ = data["c_tot"]
        ax.fill_between(lams, 0.0, full_m, color=FULL_BLACK, alpha=0.04, linewidth=0, zorder=1)

        # Full (black), Nonlinear (dark red), Linear (lighter red)
        handles = []
        full_series = [
            ("c_tot", "Full (deg. 1–3)", FULL_BLACK, 2.2),
            ("c_nl", "Nonlinear (deg. 2–3)", NL_DARK_RED, 2.1),
            ("c1", "Linear (deg. 1)", LIN_RED, 2.0),
        ]
        for key, lbl, col, lw in full_series:
            m, s = data[key]
            ax.fill_between(
                lams, np.maximum(m - s, 0.0), m + s,
                color=col, alpha=0.14, linewidth=0, zorder=2,
            )
            (ln,) = ax.plot(
                lams, m, ls="-", lw=lw, color=col, label=lbl, zorder=3, **dot_kw,
            )
            handles.append(ln)

        # Linear decomposition (lighter rose, clearly distinct dash vs dot)
        pa_series = [
            ("c_phase", "Linear: phase only", LIN_SUB_RED, (0, (6.0, 2.5)), 2.0),
            ("c_amp", "Linear: amplitude only", LIN_SUB_RED, (0, (1.2, 2.4)), 2.0),
        ]
        for key, lbl, col, ls, lw in pa_series:
            m, s = data[key]
            ax.fill_between(
                lams, np.maximum(m - s, 0.0), m + s,
                color=col, alpha=0.10, linewidth=0, zorder=2,
            )
            (ln,) = ax.plot(
                lams, m, ls=ls, lw=lw, color=col, label=lbl, zorder=4, **dot_kw,
            )
            handles.append(ln)

        ax.set_xlabel(r"Bifurcation parameter $\lambda$")
        ax.set_ylabel("Capacity (dims)", color=thesis_red)
        ax.spines["left"].set_color(thesis_red)
        ax.tick_params(axis="y", colors=thesis_red, labelcolor=thesis_red)
        ax.set_xlim(-0.55, 0.55)
        ax.set_ylim(0, 66)
        ax.set_yticks([0, 10, 20, 30, 40, 50, 60])
        ax.grid(True, alpha=0.22, lw=0.6, zorder=0)

        # Family 3 (Blue, dashed, right axis): Mean memory lag
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["left"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(thesis_blue)
        ax2.grid(False)

        ml_m, ml_s = data["mean_lag"]
        ax2.fill_between(
            lams, np.maximum(ml_m - ml_s, 0.0), ml_m + ml_s,
            color=thesis_blue, alpha=0.14, linewidth=0, zorder=2,
        )
        (lag_ln,) = ax2.plot(
            lams, ml_m, ls="--", lw=2.2, color=thesis_blue,
            label=r"Mean lag $\bar{\tau}$ (right axis)", zorder=5, **dot_kw,
        )
        ax2.set_ylabel(r"Mean memory lag $\bar{\tau}$ (steps)", color=thesis_blue)
        ax2.tick_params(axis="y", colors=thesis_blue, labelcolor=thesis_blue)
        ax2.set_ylim(0, 130)
        ax2.set_yticks([0, 20, 40, 60, 80, 100, 120])

        handles.append(lag_ln)
        leg_kw = dict(LEGEND_KW)
        leg_kw["edgecolor"] = "#dcdcdc"
        leg = ax.legend(
            handles,
            [h.get_label() for h in handles],
            loc="center right",
            bbox_to_anchor=(0.985, 0.55),
            fontsize=10.8,
            handlelength=2.5,
            handletextpad=0.6,
            **leg_kw,
        )
        leg.set_zorder(10)
        leg.get_texts()[-1].set_color(thesis_blue)

        png_path = os.path.join(OUT_DIR, "fig_capacity_handoff_single.png")
        pdf_path = os.path.join(OUT_DIR, "fig_capacity_handoff_single.pdf")
        fig.savefig(png_path, dpi=300, bbox_inches="tight", transparent=True)
        fig.savefig(pdf_path, bbox_inches="tight", transparent=True)
        plt.close(fig)

    print(f"[prx_revision2] Saved -> {png_path} and {pdf_path}")


if __name__ == "__main__":
    plot_single()
