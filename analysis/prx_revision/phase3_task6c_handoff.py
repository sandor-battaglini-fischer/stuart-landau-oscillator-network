"""Phase 3 / Task 6c — Fading-Memory to Phase-Clock Handoff Across the Hopf Bifurcation.

Unified Reset-IC (Episodic) Capacity + Phase/Amplitude Decomposition across lambda in [-0.5, +0.5]:
  - M = 2000 independent finite episodes of length T = 200, all initialized at z(0) = 0 (matching sMNIST),
    driven by i.i.d. u^(m)(t) ~ Uniform[-1, 1].
  - Evaluates BOTH:
      (1) Untrained SLON reservoir (N=50, omega=2pi/28, alpha=0.04, gamma_real=-0.10, 13 lambdas, 3 seeds)
      (2) sMNIST-trained SLON checkpoints (fig4b_smnist_map, N=50, gamma_real=-0.10, 11 lambdas, 3 seeds)
  - From the final state z^(m)(T) across all M episodes, computes (with chi^2_r threshold p=1e-4):
      * Short-lag (tau=1..20) vs. Long-lag (tau=51..200) linear episodic memory capacity
      * Full state [Re z, Im z] vs. Phase-only [cos theta, sin theta] vs. Amplitude-only |z| capacity
      * Mean retained lag tau_bar and cross-episode phase-clock coherence R_clock

Outputs:
  - results/prx_revision/task6_ipc/handoff_results.json
  - results/prx_revision/task6_ipc/summary_handoff.md
  - results/prx_revision/task6_ipc/slon_regime_handoff.png
  - results/prx_revision/figures_png/13_slon_regime_handoff.png
"""
import argparse
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import chi2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import PALETTE, paper_rc, save_prx_figure
from utils.model_factory import build_oscillator

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
P4_ROOT = os.path.join(REV_ROOT, "phase4_paper_figures")
OUT_BASE = os.path.join(REV_ROOT, "task6_ipc")
FIG_PNG = os.path.join(REV_ROOT, "figures_png", "13_slon_regime_handoff.png")

LAMBDAS_13 = [-0.50, -0.40, -0.30, -0.20, -0.10, -0.05, 0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
LAMBDAS_11 = [-0.50, -0.40, -0.30, -0.20, -0.10, 0.00, 0.10, 0.20, 0.30, 0.40, 0.50]
SEEDS = [0, 1, 2]

M_EPISODES = 2000
T_LEN = 200
N_NODES = 50
OMEGA = 2.0 * math.pi / 28.0
ALPHA = 0.04
GAMMA_REAL = -0.10
GAMMA_IMAG = 0.0


def _ltag(lam: float) -> str:
    return f"{lam:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")


def linear_lag_capacities(features: np.ndarray, Y_lags: np.ndarray, p_val: float = 1e-4) -> np.ndarray:
    """Compute thresholded R^2 per lag tau=1..T_LEN using thin SVD of centered features (M, D)."""
    m_ep = features.shape[0]
    fc = features - features.mean(axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(fc, full_matrices=False)
    if s.size == 0 or s[0] < 1e-14:
        return np.zeros(Y_lags.shape[1], dtype=np.float64)
    keep = s > (1e-10 * s[0])
    U_eff = U[:, keep]
    rank = int(U_eff.shape[1])
    eps = float(chi2.ppf(1.0 - p_val, df=rank) / m_ep)
    proj = U_eff.T @ Y_lags  # (rank, T_LEN)
    caps = np.sum(proj * proj, axis=0)
    return np.where(caps >= eps, caps, 0.0)


@torch.no_grad()
def evaluate_model_episodic(model, u_tensor: torch.Tensor, Y_lags: np.ndarray):
    """Run M_EPISODES episodes of length T_LEN from z(0)=0 and extract handoff metrics."""
    model.eval()
    # Run in chunks of 500 to keep memory modest
    zr_list, zi_list = [], []
    for start in range(0, M_EPISODES, 500):
        chunk = u_tensor[:, start : start + 500, :]
        ret = model(chunk, random_init=None, record=True)
        zr_list.append(ret["rec_z_real"][:, -1, :].numpy().astype(np.float64))
        zi_list.append(ret["rec_z_imag"][:, -1, :].numpy().astype(np.float64))
    zr = np.concatenate(zr_list, axis=0)  # (M, N)
    zi = np.concatenate(zi_list, axis=0)  # (M, N)
    if not (np.isfinite(zr).all() and np.isfinite(zi).all()):
        return None

    amp = np.sqrt(zr * zr + zi * zi)  # (M, N)
    safe_amp = np.maximum(amp, 1e-12)
    cos_th = zr / safe_amp
    sin_th = zi / safe_amp

    feat_full = np.concatenate([zr, zi], axis=1)           # (M, 2N)
    feat_phase = np.concatenate([cos_th, sin_th], axis=1)  # (M, 2N)
    feat_amp = amp                                         # (M, N)

    caps_full = linear_lag_capacities(feat_full, Y_lags)
    caps_phase = linear_lag_capacities(feat_phase, Y_lags)
    caps_amp = linear_lag_capacities(feat_amp, Y_lags)

    lags = np.arange(1, T_LEN + 1, dtype=np.float64)
    c_full_tot = float(caps_full.sum())
    c_phase_tot = float(caps_phase.sum())
    c_amp_tot = float(caps_amp.sum())
    c_short = float(caps_full[:20].sum())
    c_mid = float(caps_full[20:50].sum())
    c_long = float(caps_full[50:].sum())
    c_long_phase = float(caps_phase[50:].sum())
    c_long_amp = float(caps_amp[50:].sum())
    mean_lag = float(np.sum(lags * caps_full) / (c_full_tot + 1e-12)) if c_full_tot > 0 else 0.0

    # Cross-episode phase-clock coherence at t=T: mean_j |mean_m exp(i theta_{m,j}(T))|
    r_clock = float(np.mean(np.sqrt(cos_th.mean(axis=0) ** 2 + sin_th.mean(axis=0) ** 2)))
    # Amplitude clamping (relative std of |z(T)| across episodes)
    amp_cv = float(np.mean(amp.std(axis=0) / (amp.mean(axis=0) + 1e-12)))

    return dict(
        c_full=c_full_tot,
        c_phase=c_phase_tot,
        c_amp=c_amp_tot,
        c_short=c_short,
        c_mid=c_mid,
        c_long=c_long,
        c_long_phase=c_long_phase,
        c_long_amp=c_long_amp,
        mean_lag=mean_lag,
        r_clock=r_clock,
        amp_cv=amp_cv,
    )


def run_all():
    os.makedirs(OUT_BASE, exist_ok=True)
    t0 = time.perf_counter()
    results = []

    for seed in SEEDS:
        rng = np.random.default_rng(3030 + seed)
        u = rng.uniform(-1.0, 1.0, size=(T_LEN, M_EPISODES))  # (T, M)
        u_tensor = torch.from_numpy(u.astype(np.float32)).unsqueeze(-1)  # (T, M, 1)

        # Normalized lag targets Y_lags[:, tau-1] = normalized u[T - tau, :]
        Y_lags = u[::-1, :].T.copy()  # (M, T): col 0 is tau=1 (u[T-1]), col T-1 is tau=T (u[0])
        Y_lags -= Y_lags.mean(axis=0, keepdims=True)
        Y_lags /= np.maximum(np.linalg.norm(Y_lags, axis=0, keepdims=True), 1e-15)

        # 1. Untrained reservoir across 13 lambdas
        for lam in LAMBDAS_13:
            torch.manual_seed(1000 + seed)
            model = build_oscillator(
                "sl", 1, N_NODES, 10, 1.0, ALPHA, OMEGA, 0.01,
                lambda_param=lam, gamma_real=GAMMA_REAL, gamma_imag=GAMMA_IMAG,
                use_tanh=True, integrator="rk4", substeps=1,
            )
            m = evaluate_model_episodic(model, u_tensor, Y_lags)
            if m is not None:
                results.append({"group": "untrained", "lam": lam, "seed": seed, **m})

        # 2. Task-trained checkpoints across 11 lambdas (IMDb, MG H=25, sMNIST)
        for grp, map_sub, prefix in (
            ("imdb", "fig4a_imdb_map", "imdb"),
            ("mg_h25", "fig4d_mg_h25_map", "mg_h25"),
            ("smnist", "fig4b_smnist_map", "smnist"),
        ):
            map_dir = os.path.join(P4_ROOT, map_sub)
            for lam in LAMBDAS_11:
                rdir = os.path.join(map_dir, f"{prefix}_lam{_ltag(lam)}_grneg0p10_s{seed}")
                ckpt = os.path.join(rdir, "checkpoint_best.pt")
                cfg_p = os.path.join(rdir, "config.json")
                if not (os.path.isfile(ckpt) and os.path.isfile(cfg_p)):
                    continue
                cfg = json.load(open(cfg_p))
                state = torch.load(ckpt, map_location="cpu", weights_only=True)
                if grp == "imdb":
                    num_input = int(cfg.get("embed_dim", 100))
                    num_output = 2
                    slon_state = {k[5:]: v for k, v in state.items() if k.startswith("slon.")}
                    emb_w = state["embedding.weight"].float()
                    emb_rms = float(torch.sqrt((emb_w * emb_w).sum(dim=1).mean()).item())
                    rng_dir = np.random.default_rng(7000 + seed)
                    direction = rng_dir.normal(0.0, 1.0, size=(num_input,))
                    direction /= np.linalg.norm(direction) + 1e-12
                    u_in = torch.from_numpy((u[:, :, None] * (emb_rms * direction[None, None, :])).astype(np.float32))
                else:
                    num_input = 1
                    num_output = 10 if grp == "smnist" else 1
                    slon_state = state
                    u_in = u_tensor
                model = build_oscillator(
                    "sl", num_input, int(cfg["num_hidden"]), num_output, 1.0,
                    float(cfg["alpha"]), float(cfg["omega"]), 0.01,
                    lambda_param=float(cfg["lam"]), gamma_real=float(cfg["gamma_real"]),
                    gamma_imag=float(cfg["gamma_imag"]), use_tanh=True, integrator="rk4", substeps=1,
                )
                model.load_state_dict(slon_state)
                m = evaluate_model_episodic(model, u_in, Y_lags)
                if m is not None:
                    results.append({"group": grp, "lam": float(cfg["lam"]), "seed": seed, **m})

        print(f"[Handoff] Finished seed {seed} ({time.perf_counter() - t0:.1f}s)", flush=True)

    with open(os.path.join(OUT_BASE, "handoff_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Handoff] Saved {len(results)} measurements in {time.perf_counter() - t0:.1f}s", flush=True)
    return results


def summarize_and_plot(results=None):
    if results is None:
        with open(os.path.join(OUT_BASE, "handoff_results.json")) as f:
            results = json.load(f)

    def stats(group, lam, key):
        vals = [r[key] for r in results if r["group"] == group and abs(r["lam"] - lam) < 1e-9]
        if not vals:
            return np.nan, np.nan
        return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

    md = [
        "# Phase 3 / Task 6c — Fading-Memory to Phase-Clock Handoff (`rk4_h1`, $N=50$, $M=2000$ episodes, $T=200$, $z(0)=0$)\n",
    ]
    for grp, title, lams in (
        ("untrained", "Untrained SL Reservoir", LAMBDAS_13),
        ("imdb", "IMDb-Trained SL", LAMBDAS_11),
        ("mg_h25", "MG H=25-Trained SL", LAMBDAS_11),
        ("smnist", "sMNIST-Trained SL", LAMBDAS_11),
    ):
        md.append(f"\n## {title}\n")
        md.append("| $\\lambda$ | $C_{\\text{short}}$ ($\\tau\\le 20$) | $C_{\\text{long}}$ ($\\tau\\in[51,200]$) | $C_{\\text{full}}$ | $C_{\\text{phase}}$ | $C_{\\text{amp}}$ | Mean Lag $\\bar{\\tau}$ | $R_{\\text{clock}}$ | Amp CV |")
        md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for l in lams:
            cs, _ = stats(grp, l, "c_short")
            cl, _ = stats(grp, l, "c_long")
            cf, _ = stats(grp, l, "c_full")
            cp, _ = stats(grp, l, "c_phase")
            ca, _ = stats(grp, l, "c_amp")
            ml, _ = stats(grp, l, "mean_lag")
            rc_v, _ = stats(grp, l, "r_clock")
            cv, _ = stats(grp, l, "amp_cv")
            md.append(
                f"| `{l:+.2f}` | {cs:.2f} | {cl:.2f} | {cf:.2f} | {cp:.2f} | {ca:.2f} | {ml:.1f} | {rc_v:.3f} | {cv:.3f} |"
            )
    with open(os.path.join(OUT_BASE, "summary_handoff.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    rc = paper_rc(**{
        "font.size": 20,
        "axes.titlesize": 21,
        "axes.labelsize": 21,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 14.5,
    })
    with plt.rc_context(rc):
        fig, axes = plt.subplots(4, 3, figsize=(20.5, 20.8), sharex=True, constrained_layout=True)

        row_meta = [
            (0, "untrained", "Untrained", LAMBDAS_13, ("(a)", "(b)", "(c)"), 23.0, "lower right"),
            (1, "imdb", "IMDb-Trained", LAMBDAS_11, ("(d)", "(e)", "(f)"), 23.0, "upper left"),
            (2, "mg_h25", r"MG $H=25$-Trained", LAMBDAS_11, ("(g)", "(h)", "(i)"), 23.0, "lower right"),
            (3, "smnist", "sMNIST-Trained", LAMBDAS_11, ("(j)", "(k)", "(l)"), 19.5, "upper left"),
        ]

        for r_idx, grp, gname, lams, letters, cap_ymax, clock_leg_loc in row_meta:
            # Col 0: Short-lag vs Long-lag episodic capacity
            ax = axes[r_idx, 0]
            ax.axvline(0.0, color=PALETTE["gray"], ls=":", lw=1.3)
            for key, lbl, col, mk, ls in (
                ("c_full", r"Total ($\tau=1\text{–}200$)", "#222222", "D", "-"),
                ("c_short", r"Short-lag ($\tau\leq 20$)", PALETTE["blue"], "s", "-"),
                ("c_long", r"Long-lag ($\tau=51\text{–}200$)", PALETTE["red"], "o", "-"),
            ):
                ms_v = np.array([stats(grp, l, key)[0] for l in lams])
                sd_v = np.array([stats(grp, l, key)[1] for l in lams])
                ax.fill_between(lams, np.maximum(ms_v - sd_v, 0), ms_v + sd_v, color=col, alpha=0.16, lw=0)
                ax.plot(lams, ms_v, marker=mk, markersize=6, lw=2.2, ls=ls, color=col, label=lbl)
            ax.set_title(f"{letters[0]} {gname}: Short vs. Long Lag", loc="left", pad=8)
            ax.set_ylabel("Linear Capacity (dims)")
            ax.set_ylim(0, cap_ymax)
            ax.grid(alpha=0.3)
            if r_idx == 0:
                ax.legend(loc="upper right", frameon=True, framealpha=0.93)

            # Col 1: Full vs Phase-only vs Amplitude-only capacity
            ax = axes[r_idx, 1]
            ax.axvline(0.0, color=PALETTE["gray"], ls=":", lw=1.3)
            for key, lbl, col, mk, ls in (
                ("c_full", r"Full $[z_r, z_i]$", "#222222", "D", "-"),
                ("c_phase", r"Phase-only $[\cos\theta, \sin\theta]$", PALETTE["red"], "o", "-"),
                ("c_amp", r"Amplitude-only $|z|$", PALETTE["green"], "^", "--"),
            ):
                ms_v = np.array([stats(grp, l, key)[0] for l in lams])
                sd_v = np.array([stats(grp, l, key)[1] for l in lams])
                ax.fill_between(lams, np.maximum(ms_v - sd_v, 0), ms_v + sd_v, color=col, alpha=0.16, lw=0)
                ax.plot(lams, ms_v, marker=mk, markersize=6, lw=2.2, ls=ls, color=col, label=lbl)
            ax.set_title(f"{letters[1]} {gname}: Phase vs. Amplitude", loc="left", pad=8)
            ax.set_ylabel("Linear Capacity (dims)")
            ax.set_ylim(0, cap_ymax)
            ax.grid(alpha=0.3)
            if r_idx == 0:
                ax.legend(loc="upper right", frameon=True, framealpha=0.93)

            # Col 2: Mean retained lag (left axis) + Phase-clock coherence R_clock (right axis)
            ax = axes[r_idx, 2]
            ax.axvline(0.0, color=PALETTE["gray"], ls=":", lw=1.3)
            ml_m = np.array([stats(grp, l, "mean_lag")[0] for l in lams])
            ml_s = np.array([stats(grp, l, "mean_lag")[1] for l in lams])
            ax.fill_between(lams, np.maximum(ml_m - ml_s, 0), ml_m + ml_s, color=PALETTE["purple"], alpha=0.16, lw=0)
            l1 = ax.plot(lams, ml_m, marker="s", markersize=6, lw=2.2, color=PALETTE["purple"], label=r"Mean lag $\bar{\tau}$")
            ax.set_ylabel(r"Mean retained lag $\bar{\tau}$ (steps)", color=PALETTE["purple"])
            ax.tick_params(axis="y", labelcolor=PALETTE["purple"])
            ax.set_ylim(0, 185)
            ax.grid(alpha=0.3)

            ax2 = ax.twinx()
            rc_m = np.array([stats(grp, l, "r_clock")[0] for l in lams])
            rc_s = np.array([stats(grp, l, "r_clock")[1] for l in lams])
            ax2.fill_between(lams, np.maximum(rc_m - rc_s, 0), np.minimum(rc_m + rc_s, 1.0), color=PALETTE["amber"], alpha=0.15, lw=0)
            l2 = ax2.plot(lams, rc_m, marker="o", markersize=6, lw=2.2, ls="--", color=PALETTE["amber"], label=r"Clock coherence $R_{\mathrm{clock}}$")
            ax2.set_ylabel(r"Clock coherence $R_{\mathrm{clock}}$", color=PALETTE["amber"])
            ax2.tick_params(axis="y", labelcolor=PALETTE["amber"])
            ax2.set_ylim(0, 1.08)

            lines = l1 + l2
            if r_idx == 0:
                ax.legend(lines, [ln.get_label() for ln in lines], loc=clock_leg_loc, frameon=True, framealpha=0.93)
            ax.set_title(f"{letters[2]} {gname}: Horizon & Clock", loc="left", pad=8)

        for ax in axes[3, :]:
            ax.set_xlabel(r"Bifurcation parameter $\lambda$")
            ax.set_xlim(-0.55, 0.55)

        save_prx_figure(fig, os.path.join(OUT_BASE, "slon_regime_handoff.png"), FIG_PNG)
    print(f"[Handoff] Wrote summary and plot -> {FIG_PNG}", flush=True)

    # Compact 1x3 publication figure (Row 1 only: untrained reservoir)
    fig14_png = os.path.join(REV_ROOT, "figures_png", "14_slon_regime_handoff_untrained.png")
    rc14 = paper_rc(**{
        "font.size": 21,
        "axes.titlesize": 23,
        "axes.labelsize": 23,
        "xtick.labelsize": 19,
        "ytick.labelsize": 19,
        "legend.fontsize": 15.5,
    })
    leg_kw = dict(
        frameon=True, facecolor="white", framealpha=1.0,
        edgecolor="#cccccc", borderpad=0.4, handlelength=1.9, labelspacing=0.32,
    )
    with plt.rc_context(rc14):
        fig, axes = plt.subplots(1, 3, figsize=(20.5, 6.4), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.12, h_pad=0.12, wspace=0.06)
        grp, lams = "untrained", LAMBDAS_13

        # Panel (a): Short-lag vs Long-lag episodic capacity
        ax = axes[0]
        ax.axvline(0.0, color=PALETTE["gray"], ls=":", lw=1.4)
        for key, lbl, col, mk, ls in (
            ("c_full", r"Total ($\tau=1\text{–}200$)", "#222222", "D", "-"),
            ("c_short", r"Short-lag ($\tau\leq 20$)", PALETTE["blue"], "s", "-"),
            ("c_long", r"Long-lag ($\tau=51\text{–}200$)", PALETTE["red"], "o", "-"),
        ):
            ms_v = np.array([stats(grp, l, key)[0] for l in lams])
            sd_v = np.array([stats(grp, l, key)[1] for l in lams])
            ax.fill_between(lams, np.maximum(ms_v - sd_v, 0), ms_v + sd_v, color=col, alpha=0.16, lw=0)
            ax.plot(lams, ms_v, marker=mk, markersize=7, lw=2.4, ls=ls, color=col, label=lbl)
        ax.set_title("(a) Short vs. Long Lag", loc="left", pad=10)
        ax.set_ylabel("Linear Capacity (dims)")
        ax.set_ylim(0, 26.5)
        ax.legend(loc="upper right", **leg_kw)

        # Panel (b): Full vs Phase-only vs Amplitude-only capacity
        ax = axes[1]
        ax.axvline(0.0, color=PALETTE["gray"], ls=":", lw=1.4)
        for key, lbl, col, mk, ls in (
            ("c_full", r"Full $[z_r, z_i]$", "#222222", "D", "-"),
            ("c_phase", r"Phase-only $[\cos\theta, \sin\theta]$", PALETTE["red"], "o", "-"),
            ("c_amp", r"Amplitude-only $|z|$", PALETTE["green"], "^", "--"),
        ):
            ms_v = np.array([stats(grp, l, key)[0] for l in lams])
            sd_v = np.array([stats(grp, l, key)[1] for l in lams])
            ax.fill_between(lams, np.maximum(ms_v - sd_v, 0), ms_v + sd_v, color=col, alpha=0.16, lw=0)
            ax.plot(lams, ms_v, marker=mk, markersize=7, lw=2.4, ls=ls, color=col, label=lbl)
        ax.set_title("(b) Phase vs. Amplitude", loc="left", pad=10)
        ax.set_ylabel("Linear Capacity (dims)")
        ax.set_ylim(0, 26.5)
        ax.legend(loc="upper right", **leg_kw)

        # Panel (c): Mean retained lag + Clock coherence
        ax = axes[2]
        ax.axvline(0.0, color=PALETTE["gray"], ls=":", lw=1.4)
        ml_m = np.array([stats(grp, l, "mean_lag")[0] for l in lams])
        ml_s = np.array([stats(grp, l, "mean_lag")[1] for l in lams])
        ax.fill_between(lams, np.maximum(ml_m - ml_s, 0), ml_m + ml_s, color=PALETTE["purple"], alpha=0.16, lw=0)
        l1 = ax.plot(lams, ml_m, marker="s", markersize=7, lw=2.4, color=PALETTE["purple"], label=r"Mean lag $\bar{\tau}$")
        ax.set_ylabel(r"Mean retained lag $\bar{\tau}$ (steps)", color=PALETTE["purple"])
        ax.tick_params(axis="y", labelcolor=PALETTE["purple"])
        ax.set_ylim(0, 160)

        ax2 = ax.twinx()
        ax2.spines["right"].set_visible(True)
        rc_m = np.array([stats(grp, l, "r_clock")[0] for l in lams])
        rc_s = np.array([stats(grp, l, "r_clock")[1] for l in lams])
        ax2.fill_between(lams, np.maximum(rc_m - rc_s, 0), np.minimum(rc_m + rc_s, 1.0), color=PALETTE["amber"], alpha=0.15, lw=0)
        l2 = ax2.plot(lams, rc_m, marker="o", markersize=7, lw=2.4, ls="--", color=PALETTE["amber"], label=r"Clock coherence $R_{\mathrm{clock}}$")
        ax2.set_ylabel(r"Clock coherence $R_{\mathrm{clock}}$", color=PALETTE["amber"])
        ax2.tick_params(axis="y", labelcolor=PALETTE["amber"])
        ax2.set_ylim(0, 1.08)

        lines = l1 + l2
        ax.legend(lines, [ln.get_label() for ln in lines], loc="lower right", bbox_to_anchor=(0.99, 0.14), **leg_kw)
        ax.set_title("(c) Memory Horizon & Clock", loc="left", pad=10)

        for ax in axes:
            ax.set_xlabel(r"Bifurcation parameter $\lambda$")
            ax.set_xlim(-0.55, 0.55)
            ax.grid(alpha=0.28)

        save_prx_figure(fig, os.path.join(OUT_BASE, "slon_regime_handoff_untrained.png"), fig14_png)
    print(f"[Handoff] Wrote 1x3 untrained plot -> {fig14_png}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    if args.plot_only:
        summarize_and_plot()
    else:
        res = run_all()
        summarize_and_plot(res)


if __name__ == "__main__":
    main()
