"""Generate a compact 2-panel vertical summary combining Fig. 5 (network-size
scaling) and Fig. 6 (nonlinearity ablation) using only final-epoch values.

Reads existing results from results/prx_revision/phase5_full_fig5_fig6/:
  - Panel (a): Final-epoch (epoch 40) test performance vs. network size N
    (mean +/- 95% CI across 10 seeds) for IMDb, sMNIST, MG H=1, and MG H=25.
  - Panel (b): Final-epoch (epoch 200) test performance across the 6 Table II
    model variants at N=50 (mean +/- 95% CI across 10 seeds), grouped by task.

Saves PNG (300 dpi) and PDF (vector) to results/prx_revision2/.
"""
import csv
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
    GRAY,
    IFISC_GREEN_DARK,
    IFISC_GREEN_LINE,
    LEGEND_KW,
    SINGLE_COL_WIDTH,
    pct_str,
    revision2_rc,
    thesis_blue,
    thesis_red,
)

P5_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase5_full_fig5_fig6")
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision2")

VARIANT_ORDER = [
    "SL",
    "SL w/o tanh",
    "LO",
    "LO w/o tanh",
    "DHO",
    "DHO w/o tanh",
]


def load_final_stats(task_dir, group_fn, max_ep):
    """Return {group: (mean, ci95, n)} of the final ok epoch (up to max_ep)."""
    by_g = defaultdict(list)
    for mpath in sorted(glob.glob(os.path.join(task_dir, "*", "metrics.csv"))):
        cpath = os.path.join(os.path.dirname(mpath), "config.json")
        if not os.path.isfile(cpath):
            continue
        with open(cpath) as f:
            cfg = json.load(f)
        vals = []
        with open(mpath) as f:
            for row in csv.DictReader(f):
                if row.get("status") != "ok":
                    break
                v = row.get("test_metric_pct")
                if v not in (None, "", "nan"):
                    vals.append(float(v))
        if vals:
            by_g[group_fn(cfg)].append(vals[:max_ep][-1])

    out = {}
    for g, vs in by_g.items():
        arr = np.asarray(vs, dtype=float)
        n = len(arr)
        mean = float(np.mean(arr))
        sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
        ci95 = 1.96 * sd / np.sqrt(n) if n > 1 else 0.0
        out[g] = (mean, ci95, n)
    return out


def plot_summary():
    os.makedirs(OUT_DIR, exist_ok=True)
    pct = pct_str()

    rc = revision2_rc()

    with plt.rc_context(rc):
        fig, (ax_a, ax_b) = plt.subplots(
            2, 1, figsize=(SINGLE_COL_WIDTH, 8.6), constrained_layout=True
        )
        fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.14, hspace=0.10)

        # ------------------------------------------------------------------
        # Panel (a): Network-size scaling (final epoch = 40, 10 seeds)
        # Uses main-text palette: thesis_blue (IMDb, cf. Fig. 9),
        # thesis_red (sMNIST, cf. Fig. 9), and two IFISC-green shades for MG
        # (brighter for H=1, darker for H=25).
        # ------------------------------------------------------------------
        scaling_tasks = [
            ("imdb", "IMDb (acc.)", thesis_blue, "o", "-", 2.3),
            ("smnist", "sMNIST (acc.)", thesis_red, "s", "-", 2.4),
            ("mg_h1", r"MG $H=1$ ($R^2$)", IFISC_GREEN_LINE, "^", "--", 2.2),
            ("mg_h25", r"MG $H=25$ ($R^2$)", IFISC_GREEN_DARK, "D", "--", 2.3),
        ]
        for sub, label, col, mk, ls, lw in scaling_tasks:
            st = load_final_stats(
                os.path.join(P5_ROOT, "fig5_scaling", sub),
                lambda c: int(c["num_hidden"]),
                max_ep=40,
            )
            ns = sorted(st.keys())
            means = np.array([st[n][0] for n in ns])
            cis = np.array([st[n][1] for n in ns])
            ax_a.fill_between(
                ns,
                means - cis,
                np.minimum(means + cis, 100.0),
                color=col,
                alpha=0.14,
                linewidth=0,
            )
            ax_a.plot(
                ns,
                means,
                color=col,
                marker=mk,
                markersize=6.6,
                lw=lw,
                ls=ls,
                label=label,
            )

        ax_a.set_xscale("log", base=2)
        tick_ns = [1, 2, 4, 8, 16, 32, 64, 128]
        ax_a.set_xticks(tick_ns)
        ax_a.set_xticklabels([str(n) for n in tick_ns])
        ax_a.minorticks_off()
        ax_a.set_xlim(0.82, 155)
        ax_a.set_ylim(0, 106)
        ax_a.set_yticks([0, 20, 40, 60, 80, 100])
        ax_a.set_xlabel(r"Network size $N$")
        ax_a.set_ylabel(rf"Test acc. / $R^2$ ({pct})")
        ax_a.set_title("(a) Network Size Scaling", loc="left", pad=8)
        ax_a.grid(True, alpha=0.28)
        ax_a.legend(loc="lower right", handlelength=2.1, **LEGEND_KW)

        # ------------------------------------------------------------------
        # Panel (b): Nonlinearity ablation (final epoch = 200, N=50, 10 seeds)
        # ------------------------------------------------------------------
        ablation_tasks = [
            ("imdb", "IMDb\n(acc.)"),
            ("smnist", "sMNIST\n(acc.)"),
            ("mg_h1", "MG $H=1$\n($R^2$)"),
            ("mg_h25", "MG $H=25$\n($R^2$)"),
        ]
        n_tasks = len(ablation_tasks)
        n_vars = len(VARIANT_ORDER)
        group_width = 0.78
        bar_w = group_width / n_vars
        x_centers = np.arange(n_tasks, dtype=float)

        task_stats = []
        for sub, _ in ablation_tasks:
            st = load_final_stats(
                os.path.join(P5_ROOT, "fig6_ablation", sub),
                lambda c: c["variant"],
                max_ep=200,
            )
            task_stats.append(st)

        for vi, (vname, col) in enumerate(zip(VARIANT_ORDER, ABLATION_COLORS)):
            offsets = x_centers - group_width / 2.0 + (vi + 0.5) * bar_w
            means = np.array([task_stats[ti][vname][0] for ti in range(n_tasks)])
            cis = np.array([task_stats[ti][vname][1] for ti in range(n_tasks)])
            yerr_hi = np.minimum(cis, 100.0 - means)
            is_notanh = "w/o tanh" in vname
            ax_b.bar(
                offsets,
                means,
                width=bar_w * 0.92,
                color=col,
                edgecolor="#333333",
                linewidth=0.55,
                hatch="///" if is_notanh else None,
                yerr=[cis, yerr_hi],
                error_kw=dict(ecolor="#222222", elinewidth=1.0, capsize=2.0, capthick=0.9),
                label=vname,
                zorder=3,
            )

        ax_b.axvline(1.5, color=GRAY, ls=":", lw=1.1, alpha=0.55, zorder=1)
        ax_b.set_xticks(x_centers)
        ax_b.set_xticklabels([lbl for _, lbl in ablation_tasks])
        ax_b.set_xlim(-0.55, n_tasks - 0.45)
        ax_b.set_ylim(40, 106)
        ax_b.set_yticks([40, 50, 60, 70, 80, 90, 100])
        ax_b.set_ylabel(rf"Test acc. / $R^2$ ({pct})")
        ax_b.set_title("(b) Nonlinearity Ablation", loc="left", pad=8)
        ax_b.grid(True, axis="y", alpha=0.28, zorder=0)
        ax_b.grid(False, axis="x")
        ax_b.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.24),
            ncol=3,
            columnspacing=1.1,
            handlelength=1.6,
            **LEGEND_KW,
        )

        png_path = os.path.join(OUT_DIR, "fig5_fig6_summary_vertical.png")
        pdf_path = os.path.join(OUT_DIR, "fig5_fig6_summary_vertical.pdf")
        fig.savefig(png_path, dpi=300, bbox_inches="tight", transparent=True)
        fig.savefig(pdf_path, bbox_inches="tight", transparent=True)
        plt.close(fig)

    print(f"[prx_revision2] Saved -> {png_path} and {pdf_path}")


if __name__ == "__main__":
    plot_summary()
