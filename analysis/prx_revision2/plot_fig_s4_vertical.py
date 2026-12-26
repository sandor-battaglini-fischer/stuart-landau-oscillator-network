"""Generate vertical (3x1) layout of Supplementary Figure S4 (Mackey-Glass
forecast horizon dependence) for single-column placement in the main text.

Reads existing results from results/prx_revision/task5_mg_horizon/ and saves
both PNG (300 dpi) and PDF (vector) outputs to results/prx_revision2/.
"""
import glob
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision2._style import (
    ABLATION_COLORS,
    CHARCOAL,
    GRAY,
    LEGEND_KW,
    SINGLE_COL_WIDTH,
    mycmap,
    pct_str,
    revision2_rc,
    thesis_blue,
    thesis_red,
)

DATA_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision", "task5_mg_horizon")
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision2")

HORIZONS = [1, 5, 10, 15, 25, 35, 50]
LAMS_SL = [-0.20, -0.10, -0.05, 0.0, 0.10]
LAMS_LO = [-0.20, -0.10, -0.05, 0.0]


def ms(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return np.nan, np.nan, 0
    return float(np.mean(v)), float(np.std(v, ddof=1) if len(v) > 1 else 0.0), len(v)


def load_data():
    bpath = os.path.join(DATA_DIR, "baselines.json")
    with open(bpath) as f:
        baselines = {int(k): v for k, v in json.load(f).items()}

    rows = [
        json.load(open(p))
        for p in sorted(glob.glob(os.path.join(DATA_DIR, "*", "run_summary.json")))
    ]
    by_key = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            by_key[
                (
                    r["dynamics"],
                    r["use_tanh"],
                    int(r["num_hidden"]),
                    int(r["horizon"]),
                    float(r["lam"]),
                )
            ].append(r)

    def pick_best(dyn, ut, N, lams):
        best_lam, test_m, test_s = {}, {}, {}
        for H in HORIZONS:
            best_l, best_vm = None, -float("inf")
            for l in lams:
                rs = by_key.get((dyn, ut, N, H, l), [])
                if not rs:
                    continue
                vm, _, _ = ms([r["best_val_r2_pct"] for r in rs])
                if np.isfinite(vm) and vm > best_vm:
                    best_vm, best_l = vm, l
            if best_l is not None:
                best_lam[H] = best_l
                tm, ts, _ = ms(
                    [r["test_at_best_val_pct"] for r in by_key[(dyn, ut, N, H, best_l)]]
                )
                test_m[H], test_s[H] = tm, ts
        return best_lam, test_m, test_s

    series = {
        "sl1": pick_best("sl", True, 1, LAMS_SL),
        "sl4": pick_best("sl", True, 4, LAMS_SL),
        "sl10": pick_best("sl", True, 10, LAMS_SL),
        "sl50": pick_best("sl", True, 50, LAMS_SL),
        "lo50": pick_best("lo", False, 50, LAMS_LO),
    }
    return baselines, by_key, series, len(rows)


def plot_vertical():
    baselines, by_key, series, n_rows = load_data()
    os.makedirs(OUT_DIR, exist_ok=True)

    _, tm_sl1, ts_sl1 = series["sl1"]
    _, tm_sl4, ts_sl4 = series["sl4"]
    _, tm_sl10, ts_sl10 = series["sl10"]
    _, tm_sl50, ts_sl50 = series["sl50"]
    _, tm_lo50, ts_lo50 = series["lo50"]

    pct = pct_str()
    rc = revision2_rc()

    with plt.rc_context(rc):
        fig, axes = plt.subplots(
            3, 1, figsize=(SINGLE_COL_WIDTH, 10.6), sharex=True, constrained_layout=True
        )
        fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.10, hspace=0.06)

        # Panel (a): Bifurcation regime dependence (SL N=50 across lambda)
        # Uses mycmap from damped (thesis_blue) to critical (thesis_red),
        # plus charcoal dashed for the supercritical regime (lambda > 0).
        ax = axes[0]
        lam_styles = [
            (0.00, r"$\lambda = 0.00$", thesis_red, "s", "-", 2.5),
            (-0.05, r"$\lambda = -0.05$", mycmap(0.62), "o", "-", 2.2),
            (-0.10, r"$\lambda = -0.10$", mycmap(0.32), "^", "-", 2.2),
            (-0.20, r"$\lambda = -0.20$", thesis_blue, "v", "-", 2.2),
            (0.10, r"$\lambda = +0.10$", CHARCOAL, "D", "--", 2.2),
        ]
        for lam, lbl, col, mk, ls, lw in lam_styles:
            hs, means, stds = [], [], []
            for H in HORIZONS:
                rs = by_key.get(("sl", True, 50, H, lam), [])
                if rs:
                    m, s, _ = ms([r["test_at_best_val_pct"] for r in rs])
                    if np.isfinite(m):
                        hs.append(H)
                        means.append(m)
                        stds.append(s)
            if hs:
                m_arr = np.array(means)
                s_arr = np.array(stds)
                ax.fill_between(
                    hs,
                    m_arr - s_arr,
                    np.minimum(m_arr + s_arr, 100.0),
                    color=col,
                    alpha=0.14,
                    linewidth=0,
                )
                ax.plot(
                    hs,
                    m_arr,
                    marker=mk,
                    markersize=6.8,
                    lw=lw,
                    ls=ls,
                    color=col,
                    label=lbl,
                )
        ax.set_title(r"(a) Bifurcation Regime ($N=50$)", loc="left", pad=8)
        ax.legend(loc="lower left", ncol=2, columnspacing=1.0, handlelength=2.0, **LEGEND_KW)

        # Panel (b): Network size scaling (val-best lambda per N, H)
        # Uses mycmap from small N (thesis_blue) to large N (thesis_red), matching Fig. 5.
        ax = axes[1]
        size_series = [
            (r"SL ($N=50$)", tm_sl50, ts_sl50, thesis_red, "s", "-", 2.5),
            (r"SL ($N=10$)", tm_sl10, ts_sl10, mycmap(0.68), "o", "-", 2.2),
            (r"SL ($N=4$)", tm_sl4, ts_sl4, mycmap(0.35), "^", "-", 2.2),
            (r"SL ($N=1$)", tm_sl1, ts_sl1, thesis_blue, "v", "-", 2.2),
        ]
        for lbl, tm, ts, col, mk, ls, lw in size_series:
            hs = sorted(tm.keys())
            if hs:
                m_arr = np.array([tm[h] for h in hs])
                s_arr = np.array([ts[h] for h in hs])
                ax.fill_between(
                    hs,
                    m_arr - s_arr,
                    np.minimum(m_arr + s_arr, 100.0),
                    color=col,
                    alpha=0.14,
                    linewidth=0,
                )
                ax.plot(
                    hs,
                    m_arr,
                    marker=mk,
                    markersize=6.8,
                    lw=lw,
                    ls=ls,
                    color=col,
                    label=lbl,
                )
        ax.set_title(r"(b) Network Size Scaling", loc="left", pad=8)
        ax.legend(loc="lower left", handlelength=2.0, **LEGEND_KW)

        # Panel (c): Nonlinear SL vs linear & persistence baselines
        # Matches Fig. 6 ABLATION_COLORS for SL and LO w/o tanh.
        ax = axes[2]
        hs_sl = sorted(tm_sl50.keys())
        if hs_sl:
            m_arr = np.array([tm_sl50[h] for h in hs_sl])
            s_arr = np.array([ts_sl50[h] for h in hs_sl])
            ax.fill_between(
                hs_sl,
                m_arr - s_arr,
                np.minimum(m_arr + s_arr, 100.0),
                color=thesis_red,
                alpha=0.14,
                linewidth=0,
            )
            ax.plot(
                hs_sl,
                m_arr,
                marker="s",
                markersize=6.6,
                lw=2.5,
                color=thesis_red,
                label=r"SL ($N=50$)",
            )
        ax.plot(
            HORIZONS,
            [baselines[h]["ridge_test_r2"] for h in HORIZONS],
            marker="d",
            markersize=6.4,
            lw=2.2,
            ls="--",
            color=thesis_blue,
            label=r"Linear ridge ($L=50$)",
        )
        hs_lo = sorted(tm_lo50.keys())
        if hs_lo:
            m_arr = np.array([tm_lo50[h] for h in hs_lo])
            s_arr = np.array([ts_lo50[h] for h in hs_lo])
            lo_col = ABLATION_COLORS[3]
            ax.fill_between(
                hs_lo,
                m_arr - s_arr,
                np.minimum(m_arr + s_arr, 100.0),
                color=lo_col,
                alpha=0.18,
                linewidth=0,
            )
            ax.plot(
                hs_lo,
                m_arr,
                marker="^",
                markersize=6.6,
                lw=2.2,
                color=lo_col,
                label=r"LO w/o tanh ($N=50$)",
            )
        ax.plot(
            HORIZONS,
            [baselines[h]["persistence_test_r2"] for h in HORIZONS],
            marker="x",
            markersize=6.8,
            markeredgewidth=2.0,
            lw=2.1,
            ls=":",
            color=GRAY,
            label=r"Persistence ($\hat{y}=u(T)$)",
        )
        ax.set_title("(c) Nonlinear vs. Linear Baselines", loc="left", pad=8)
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.55, 0.02),
            ncol=2,
            columnspacing=0.8,
            fontsize=12.2,
            handlelength=1.6,
            **LEGEND_KW,
        )

        for ax in axes:
            ax.axhline(0.0, color=GRAY, ls="-", lw=0.9, alpha=0.45, zorder=0)
            ax.set_xticks(HORIZONS)
            ax.set_xlim(-1.5, 52.5)
            ax.set_ylim(-5, 105)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.set_ylabel(rf"Test $R^2$ ({pct})")
            ax.grid(alpha=0.28)

        axes[-1].set_xlabel(r"Forecast horizon $H$")

        png_path = os.path.join(OUT_DIR, "fig_s4_mg_horizon_vertical.png")
        pdf_path = os.path.join(OUT_DIR, "fig_s4_mg_horizon_vertical.pdf")
        fig.savefig(png_path, dpi=300, bbox_inches="tight", transparent=True)
        fig.savefig(pdf_path, bbox_inches="tight", transparent=True)
        plt.close(fig)

    print(f"[prx_revision2] Plotted {n_rows} runs + baselines -> {png_path} and {pdf_path}")


if __name__ == "__main__":
    plot_vertical()
