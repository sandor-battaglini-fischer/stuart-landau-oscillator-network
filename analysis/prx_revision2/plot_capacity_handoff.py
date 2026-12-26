"""Generate a compact 2-panel vertical figure illustrating the capacity shift
across the Hopf bifurcation (lambda = 0) for an untrained N=50 SL network:

  (a) Continuous input (no reset): standard IPC (total, nonlinear deg. 2-3,
      and linear deg. 1) from results/prx_revision/task6_ipc/ipc_results.json
      (mean +/- 1 SD over 5 seeds).
  (b) Fixed-length input (reset to zero): linear recall capacity (full,
      phase only, amplitude only; left axis) and mean memory lag tau_bar
      (right axis) at t=T=200 from handoff_results.json (mean +/- 1 SD over
      3 seeds).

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
    CHARCOAL,
    GRAY,
    IFISC_GREEN_DARK,
    LEGEND_KW,
    SINGLE_COL_WIDTH,
    revision2_rc,
    thesis_blue,
    thesis_red,
)

TASK6_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision", "task6_ipc")
IPC_PATH = os.path.join(TASK6_DIR, "ipc_results.json")
HANDOFF_PATH = os.path.join(TASK6_DIR, "handoff_results.json")
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision2")

LAMBDAS_13 = [
    -0.50, -0.40, -0.30, -0.20, -0.10, -0.05,
    0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50,
]


def _mean_sd(vals):
    if not vals:
        return np.nan, np.nan
    arr = np.asarray(vals, dtype=float)
    return float(np.mean(arr)), float(np.std(arr, ddof=1) if len(arr) > 1 else 0.0)


def load_ipc():
    with open(IPC_PATH) as f:
        rows = json.load(f)
    sl_rows = [r for r in rows if r["variant"] == "SL" and r.get("status", "ok") == "ok"]
    out = {k: ([], []) for k in ("c_tot", "c_nl", "c1")}
    for lam in LAMBDAS_13:
        rs = [r for r in sl_rows if abs(r["lam"] - lam) < 1e-9]
        for key, fn in (
            ("c_tot", lambda r: r["c_tot"]),
            ("c_nl", lambda r: r["c2"] + r["c3"]),
            ("c1", lambda r: r["c1"]),
        ):
            m, s = _mean_sd([fn(r) for r in rs])
            out[key][0].append(m)
            out[key][1].append(s)
    return {k: (np.asarray(v[0]), np.asarray(v[1])) for k, v in out.items()}


def load_handoff():
    with open(HANDOFF_PATH) as f:
        rows = json.load(f)
    out = {}
    for key in ("c_full", "c_phase", "c_amp", "mean_lag"):
        means, sds = [], []
        for lam in LAMBDAS_13:
            vals = [
                r[key]
                for r in rows
                if r["group"] == "untrained" and abs(r["lam"] - lam) < 1e-9
            ]
            m, s = _mean_sd(vals)
            means.append(m)
            sds.append(s)
        out[key] = (np.asarray(means), np.asarray(sds))
    return out


def plot_figure():
    ipc = load_ipc()
    ho = load_handoff()
    os.makedirs(OUT_DIR, exist_ok=True)
    lams = np.asarray(LAMBDAS_13)

    rc = revision2_rc()
    with plt.rc_context(rc):
        fig, (ax_a, ax_b) = plt.subplots(
            2, 1, figsize=(SINGLE_COL_WIDTH, 8.5), sharex=True, constrained_layout=True
        )
        fig.set_constrained_layout_pads(w_pad=0.08, h_pad=0.12, hspace=0.08)

        # ------------------------------------------------------------------
        # Panel (a): Continuous input (no reset) — standard IPC
        # ------------------------------------------------------------------
        ax_a.axvline(0.0, color=GRAY, ls=":", lw=1.4, zorder=1)
        ax_a.axvspan(0.0, 0.55, color=GRAY, alpha=0.07, zorder=0)
        ax_a.text(
            0.25, 0.96, "Damped", transform=ax_a.transAxes,
            ha="center", va="top", fontsize=12.5, style="italic", color=GRAY,
        )
        ax_a.text(
            0.75, 0.96, "Limit cycle", transform=ax_a.transAxes,
            ha="center", va="top", fontsize=12.5, style="italic", color=GRAY,
        )
        ax_a.text(
            0.75, 0.24, "Fading memory lost", transform=ax_a.transAxes,
            ha="center", va="center", fontsize=11.5, style="italic", color=GRAY,
        )

        ipc_series = [
            ("c_tot", "Total (deg. 1–3)", CHARCOAL, "D", "-", 2.3),
            ("c_nl", "Nonlinear (deg. 2–3)", thesis_red, "o", "-", 2.3),
            ("c1", "Linear (deg. 1)", thesis_blue, "s", "--", 2.1),
        ]
        for key, lbl, col, mk, ls, lw in ipc_series:
            m, s = ipc[key]
            ax_a.fill_between(
                lams, np.maximum(m - s, 0.0), m + s,
                color=col, alpha=0.14, linewidth=0, zorder=2,
            )
            ax_a.plot(
                lams, m, marker=mk, markersize=6.3, lw=lw, ls=ls,
                color=col, label=lbl, zorder=3,
            )

        ax_a.set_title("(a) Continuous input (no reset)", loc="left", pad=8)
        ax_a.set_ylabel("Capacity (dims)")
        ax_a.set_ylim(0, 49)
        ax_a.set_yticks([0, 10, 20, 30, 40])
        ax_a.grid(True, alpha=0.28, zorder=0)
        ax_a.legend(
            loc="upper right",
            bbox_to_anchor=(0.985, 0.88),
            fontsize=11.8,
            handlelength=2.0,
            **LEGEND_KW,
        )

        # ------------------------------------------------------------------
        # Panel (b): Fixed-length input (reset to zero) — recall & mean lag
        # ------------------------------------------------------------------
        ax_b.axvline(0.0, color=GRAY, ls=":", lw=1.4, zorder=1)

        cap_series = [
            ("c_full", r"Full $[z_r, z_i]$", CHARCOAL, "D", "-", 2.3),
            ("c_phase", r"Phase only $[\cos\theta, \sin\theta]$", thesis_red, "o", "-", 2.3),
            ("c_amp", r"Amplitude only $|z|$", IFISC_GREEN_DARK, "^", "--", 2.1),
        ]
        cap_handles = []
        for key, lbl, col, mk, ls, lw in cap_series:
            m, s = ho[key]
            ax_b.fill_between(
                lams, np.maximum(m - s, 0.0), m + s,
                color=col, alpha=0.14, linewidth=0, zorder=2,
            )
            (ln,) = ax_b.plot(
                lams, m, marker=mk, markersize=6.3, lw=lw, ls=ls,
                color=col, label=lbl, zorder=3,
            )
            cap_handles.append(ln)

        ax_b.set_title("(b) Fixed-length input (reset to zero)", loc="left", pad=8)
        ax_b.set_xlabel(r"Bifurcation parameter $\lambda$")
        ax_b.set_ylabel("Linear capacity (dims)", color=CHARCOAL)
        ax_b.tick_params(axis="y", labelcolor=CHARCOAL)
        ax_b.set_xlim(-0.55, 0.55)
        ax_b.set_ylim(0, 30)
        ax_b.set_yticks([0, 5, 10, 15, 20, 25, 30])
        ax_b.grid(True, alpha=0.28, zorder=0)

        ax2 = ax_b.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(True)
        ax2.spines["right"].set_color(thesis_blue)
        ax2.grid(False)

        ml_m, ml_s = ho["mean_lag"]
        ax2.fill_between(
            lams, np.maximum(ml_m - ml_s, 0.0), ml_m + ml_s,
            color=thesis_blue, alpha=0.14, linewidth=0, zorder=2,
        )
        (lag_ln,) = ax2.plot(
            lams, ml_m, marker="s", markersize=6.1, lw=2.3, ls="-.",
            color=thesis_blue, label=r"Mean lag $\bar{\tau}$ (right axis)", zorder=4,
        )
        ax2.set_ylabel(r"Mean memory lag $\bar{\tau}$ (steps)", color=thesis_blue)
        ax2.tick_params(axis="y", colors=thesis_blue, labelcolor=thesis_blue)
        ax2.set_ylim(0, 130)
        ax2.set_yticks([0, 20, 40, 60, 80, 100, 120])

        all_handles = cap_handles + [lag_ln]
        leg = ax_b.legend(
            all_handles,
            [h.get_label() for h in all_handles],
            loc="upper left",
            bbox_to_anchor=(0.015, 0.96),
            fontsize=11.2,
            handlelength=1.8,
            **LEGEND_KW,
        )
        leg.set_zorder(10)
        leg.get_texts()[-1].set_color(thesis_blue)

        png_path = os.path.join(OUT_DIR, "fig_capacity_handoff.png")
        pdf_path = os.path.join(OUT_DIR, "fig_capacity_handoff.pdf")
        fig.savefig(png_path, dpi=300, bbox_inches="tight", transparent=True)
        fig.savefig(pdf_path, bbox_inches="tight", transparent=True)
        plt.close(fig)

    print(f"[prx_revision2] Saved -> {png_path} and {pdf_path}")


if __name__ == "__main__":
    plot_figure()
