"""Task-to-Regime Phase Diagram for Stuart-Landau Oscillator Networks.

Maps benchmark tasks onto the (effective memory horizon tau_task, nonlinear gain Delta_NL)
plane, showing how the three dynamical regimes of the SLON align with task structure:
  1. Damped fixed point (lambda < 0): short/moderate horizon, low nonlinearity
  2. Near-critical edge of Hopf (lambda <=~ 0): moderate horizon, high nonlinear mixing (C2, C3)
  3. Supercritical phase clock (lambda > 0, gamma_real < 0): long episodic horizon (tau >> tau_fade)

All benchmark coordinates use measured RK4 (h=1, N=50) results from Phases 3 & 4.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import PALETTE, paper_rc, save_prx_figure

OUT_PNG = os.path.join(
    PROJECT_ROOT, "results", "prx_revision", "figures_png", "15_task_regime_phase_diagram.png"
)


def make_diagram():
    rc = paper_rc(**{
        "font.size": 18,
        "axes.titlesize": 21,
        "axes.labelsize": 20,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "legend.fontsize": 14.5,
        "axes.grid": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
    })

    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(11.8, 6.8), constrained_layout=True)

        # Axis bounds
        x_min, x_max = 1.5, 1100.0
        y_min, y_max = -4.0, 76.0
        tau_fade = 75.0       # Transition from fading-memory window to long-range phase clock
        nl_thresh = 16.0      # Separation between linear-dominated and nonlinear-dominated tasks

        # 1. Softly shaded regime regions
        # Region I: Damped Fixed Point (lambda < 0)
        ax.add_patch(mpatches.Rectangle(
            (x_min, y_min), tau_fade - x_min, nl_thresh - y_min,
            facecolor=PALETTE["blue"], alpha=0.11, edgecolor="none", zorder=0,
        ))
        # Region II: Near-Critical Edge of Hopf (lambda ~ 0-)
        ax.add_patch(mpatches.Rectangle(
            (x_min, nl_thresh), tau_fade - x_min, y_max - nl_thresh,
            facecolor=PALETTE["amber"], alpha=0.13, edgecolor="none", zorder=0,
        ))
        # Region III: Supercritical Phase Clock (lambda > 0, gamma_real < 0)
        ax.add_patch(mpatches.Rectangle(
            (tau_fade, y_min), x_max - tau_fade, y_max - y_min,
            facecolor=PALETTE["red"], alpha=0.11, edgecolor="none", zorder=0,
        ))

        # Regime boundary lines
        ax.axvline(tau_fade, color="#444444", ls="--", lw=1.6, zorder=1)
        ax.plot([x_min, tau_fade], [nl_thresh, nl_thresh], color="#666666", ls=":", lw=1.4, zorder=1)

        # Subtle regime labels
        ax.text(
            68.0, 14.5,
            "Damped fixed point ($\\lambda < 0$)\n"
            r"Fading integration (low $N$)",
            fontsize=13.0, color=PALETTE["blue"], fontweight="bold",
            va="top", ha="right", zorder=2,
        )
        ax.text(
            2.1, 73.2,
            "Near-critical edge of Hopf ($\\lambda \\lesssim 0$)\n"
            r"Peak nonlinear mixing ($C_2, C_3$)",
            fontsize=13.5, color="#8c4e00", fontweight="bold",
            va="top", ha="left", zorder=2,
        )
        ax.text(
            tau_fade * 1.16, 73.2,
            "Supercritical phase clock\n"
            r"($\lambda > 0,\ \gamma_{\mathrm{real}} < 0$)" "\n"
            "Non-decaying phase memory\n"
            r"(episodic reset $z(0)=0$, fixed $T$)",
            fontsize=13.5, color=PALETTE["red"], fontweight="bold",
            va="top", ha="left", zorder=2,
        )
        ax.text(
            tau_fade * 1.16, 2.2,
            "Note: Under continuous streaming\n"
            r"(no reset), $\lambda > 0$ breaks ESP;" "\n"
            r"long memory requires $\lambda \to 0^-$",
            fontsize=11.8, color="#444444", style="italic",
            va="bottom", ha="left",
            bbox=dict(boxstyle="round,pad=0.38", facecolor="white", edgecolor="#cccccc", alpha=1.0),
            zorder=2,
        )

        # Vertical boundary annotation
        ax.text(
            tau_fade * 0.90, 56.0,
            r"Fading-memory limit $\tau_{\mathrm{fade}}$",
            rotation=90, va="center", ha="right",
            fontsize=13.5, color="#333333", zorder=2,
        )

        # 2. Measured Mackey-Glass horizon trajectory (H = 1 -> 5 -> 10 -> 25 -> 35)
        # Delta_NL = Test R^2(SL N=50) - Test R^2(LO w/o tanh N=50) from Phase 3 Task 5
        mg_pts = [
            (3.0, 0.0, r"MG $H=1$", (10, -4)),
            (11.0, 11.6, r"$H=5$", (-46, 4)),
            (21.0, 38.7, r"$H=10$", (-68, 2)),
            (36.0, 42.5, r"MG $H=25$", (-42, -26)),
            (46.0, 65.3, r"MG $H=35$", (-88, -2)),
        ]
        mg_x = [p[0] for p in mg_pts]
        mg_y = [p[1] for p in mg_pts]
        ax.plot(
            mg_x, mg_y, color="#8c4e00", lw=2.2, ls="-", alpha=0.75, zorder=3,
        )
        # Direction arrow along MG horizon sweep
        ax.annotate(
            "", xy=(mg_x[2], mg_y[2]), xytext=(mg_x[1], mg_y[1]),
            arrowprops=dict(arrowstyle="-|>", color="#8c4e00", lw=2.0, mutation_scale=16),
            zorder=3,
        )
        ax.annotate(
            "", xy=(mg_x[4], mg_y[4]), xytext=(mg_x[3], mg_y[3]),
            arrowprops=dict(arrowstyle="-|>", color="#8c4e00", lw=2.0, mutation_scale=16),
            zorder=3,
        )
        for idx, (x, y, lbl, (dx, dy)) in enumerate(mg_pts):
            col = PALETTE["blue"] if idx == 0 else PALETTE["amber"]
            sz = 135 if idx in (0, 3, 4) else 85
            ax.scatter(
                [x], [y], s=sz, marker="o", facecolor=col, edgecolor="black",
                linewidth=1.3, zorder=5,
            )
            ax.annotate(
                lbl, xy=(x, y), xytext=(dx, dy), textcoords="offset points",
                fontsize=14 if idx in (0, 3, 4) else 12.5,
                color="#1a1a1a", zorder=6,
            )

        # 3. IMDb (joint & frozen both have Delta_NL ~ 0 pp)
        imdb_x, imdb_y = 18.0, 0.0
        ax.scatter(
            [imdb_x], [imdb_y], s=155, marker="s", facecolor=PALETTE["blue"],
            edgecolor="black", linewidth=1.3, zorder=5,
        )
        ax.annotate(
            "IMDb (joint & frozen)", xy=(imdb_x, imdb_y), xytext=(11, -5),
            textcoords="offset points", fontsize=14,
            color="#1a1a1a", zorder=6,
        )

        # 4. sMNIST (T=784, effective stroke horizon ~ 450-600 steps, Delta_NL = 96.9 - 78.4 = 18.5 pp)
        smnist_x, smnist_y = 500.0, 18.5
        ax.scatter(
            [smnist_x], [smnist_y], s=180, marker="^", facecolor=PALETTE["red"],
            edgecolor="black", linewidth=1.3, zorder=5,
        )
        ax.annotate(
            "sMNIST\n($T=784$)", xy=(smnist_x, smnist_y), xytext=(-26, 14),
            textcoords="offset points", fontsize=14.5,
            color="#1a1a1a", zorder=6,
        )

        # 5. Hypothetical synthetic task markers (open circles) illustrating testable predictions
        ax.scatter(
            [350.0], [50.0], s=110, marker="o", facecolor="white",
            edgecolor="#555555", linewidth=1.6, linestyle="--", zorder=4,
        )
        ax.annotate(
            "Long-delay nonlinear\n(e.g., MG $\\tau \\gg 50$)",
            xy=(350.0, 50.0), xytext=(0, -34), textcoords="offset points",
            fontsize=12, color="#444444", ha="center", zorder=5,
        )

        # Axes formatting
        ax.set_xscale("log")
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xticks([2, 5, 10, 20, 50, 100, 200, 500, 1000])
        ax.set_xticklabels(["2", "5", "10", "20", "50", "100", "200", "500", "1000"])
        ax.set_yticks([0, 20, 40, 60])
        ax.set_xlabel(r"Effective task memory horizon $\tau_{\mathrm{task}}$ (steps)")
        ax.set_ylabel(r"Nonlinear gain $\Delta_{\mathrm{NL}} = S_{\mathrm{SL}} - S_{\mathrm{LO\,w/o\,tanh}}$ (pp)")
        ax.set_title("Task-to-Regime Phase Diagram for Stuart–Landau Oscillator Networks", pad=12)

        # Legend for marker colors (optimal SLON regime)
        legend_handles = [
            plt.Line2D([0], [0], marker="s", color="none", markerfacecolor=PALETTE["blue"],
                       markeredgecolor="black", markersize=9, label=r"Optimal: damped ($\lambda < 0$)"),
            plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PALETTE["amber"],
                       markeredgecolor="black", markersize=9, label=r"Optimal: near-critical ($\lambda \lesssim 0$)"),
            plt.Line2D([0], [0], marker="^", color="none", markerfacecolor=PALETTE["red"],
                       markeredgecolor="black", markersize=9.5, label=r"Optimal: supercritical ($\lambda > 0$)"),
        ]
        ax.legend(
            handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, -0.22),
            ncol=3, frameon=True, facecolor="white", framealpha=1.0,
            edgecolor="#cccccc", fontsize=14, columnspacing=1.4,
        )

        save_prx_figure(fig, OUT_PNG)
    print(f"Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    make_diagram()
