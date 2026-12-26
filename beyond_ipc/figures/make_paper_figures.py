"""Assemble publication-grade Figs. 1–5 and Fig. S1 for the Beyond IPC paper.

Outputs (both PNG 300 dpi and PDF vector) to beyond_ipc/figures/:
  - fig1_paradox_and_duality.{png,pdf}
  - fig2_two_sided_atlas.{png,pdf}
  - fig3_task_space_and_universality.{png,pdf}
  - fig4_bifurcation_mixtures.{png,pdf}
  - fig5_isochrony_and_diffusion.{png,pdf}
  - figS1_stiffness_and_Nscaling.{png,pdf}
"""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import (
    BEYOND_IPC_R2_TICK_LABELS,
    BEYOND_IPC_R2_TICK_VALS,
    beyond_ipc_r2_map,
)
from analysis.prx_revision.phase3_task8_highres_gpu import _log_edges
from experiments.grid_search.lga_heatmaps import _param_grid_edges, make_task_cmap

BIPC_RES = os.path.join(PROJECT_ROOT, "beyond_ipc", "results")
PRX_RES = os.path.join(PROJECT_ROOT, "beyond_ipc", "legacy", "results")
FIG_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "figures")


def set_pub_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 10.0,
        "axes.titlesize": 11.0,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.2,
        "axes.linewidth": 0.9,
        "savefig.bbox": "tight",
    })


def save_fig(fig, stem: str):
    os.makedirs(FIG_DIR, exist_ok=True)
    for ext in ("png", "pdf"):
        path = os.path.join(FIG_DIR, f"{stem}.{ext}")
        fig.savefig(path, dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"[Figures] Saved {stem}.{{png,pdf}}", flush=True)


def make_fig1():
    """Fig. 1: The Streaming IPC Paradox, Episodic Hand-off, Polar Lyapunov Split & Gradient Duality."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2), constrained_layout=True)

    # (a) Classical streaming IPC collapse
    ax = axes[0, 0]
    ipc_json = os.path.join(PRX_RES, "task6_ipc", "ipc_results.json")
    with open(ipc_json) as f:
        rows = [r for r in json.load(f) if r.get("variant") == "SL" and r.get("status") == "ok"]
    lams_s = sorted({r["lam"] for r in rows})
    for key, lbl, col, mk in [
        ("c_tot", r"$C_{\mathrm{tot}}$ (streaming)", "#111111", "o"),
        ("c1", r"$C_1$ (linear)", "#1f77b4", "s"),
        ("c2", r"$C_2$ (quadratic)", "#ff7f0e", "^"),
        ("c3", r"$C_3$ (cubic)", "#2ca02c", "v"),
    ]:
        vals = [np.mean([r[key] for r in rows if r["lam"] == lv]) for lv in lams_s]
        ax.plot(lams_s, vals, f"-{mk}", color=col, lw=1.9, ms=4.2, label=lbl)
    ax.axvline(0.0, color="black", lw=1.0, ls=":", alpha=0.7)
    ax.set_xlabel(r"Bifurcation parameter $\lambda$")
    ax.set_ylabel("Streaming IPC")
    ax.set_title(r"(a) Classical Streaming IPC Collapse ($\lambda \geq 0$)")
    ax.legend(loc="upper right", framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # (b) Finite-horizon episodic IPC (C1, C2, C3, C1_long, C1_phase) for heterogeneous omega_i
    ax = axes[0, 1]
    d_ipc = np.load(os.path.join(BIPC_RES, "phase3", "episodic_ipc.npz"))
    lams = d_ipc["lams"]
    ax.plot(lams, d_ipc["het__c1"].mean(axis=1), "-o", color="#1f77b4", lw=2.0, ms=4, label=r"$C_1$ (linear)")
    ax.plot(lams, d_ipc["het__c2"].mean(axis=1), "-s", color="#ff7f0e", lw=2.0, ms=4, label=r"$C_2$ (quadratic)")
    ax.plot(lams, d_ipc["het__c3"].mean(axis=1), "-^", color="#2ca02c", lw=2.0, ms=4, label=r"$C_3$ (cubic)")
    ax.plot(lams, d_ipc["het__c1_long"].mean(axis=1), "--", color="#1f77b4", lw=1.7, label=r"$C_{1,\mathrm{long}}$ ($\tau>50$)")
    ax.plot(lams, d_ipc["het__c1_phase"].mean(axis=1), ":", color="#9467bd", lw=2.0, label=r"$C_1^{(\theta)}$ (phase-only)")
    ax.axvline(0.0, color="black", lw=1.0, ls=":", alpha=0.7)
    ax.set_xlabel(r"Bifurcation parameter $\lambda$")
    ax.set_ylabel("Finite-horizon episodic capacity")
    ax.set_title(r"(b) Finite-Horizon Episodic IPC & Phase Hand-off (Prop. 1)")
    ax.legend(loc="upper right", framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # (c) Post-training BPTT polar Lyapunov spectrum
    ax = axes[1, 0]
    d_ly = np.load(os.path.join(BIPC_RES, "phase1", "lyapunov_D100.npz"))
    ll = d_ly["lams"]
    ls_grid = np.linspace(ll[0], ll[-1], 200)
    ax.plot(ls_grid, np.where(ls_grid < 0, ls_grid, 0.0), "k--", lw=1.3, label=r"Prop. 2: $\Lambda_\theta=0$")
    ax.plot(ls_grid, np.where(ls_grid < 0, ls_grid, -2.0 * ls_grid), "k:", lw=1.3, label=r"Prop. 2: $\Lambda_r=-2\lambda$")
    for cond, col, lbl in [("untrained", "#7f7f7f", "Untrained"), ("d1_lin", "#1f77b4", "BPTT Linear"), ("d2_bilin", "#d62728", "BPTT Nonlinear")]:
        ly = d_ly[f"lyap__{cond}"]
        l_top = np.median(ly[:, :, :50], axis=-1).mean(axis=1)
        l_bot = np.median(ly[:, :, 50:], axis=-1).mean(axis=1)
        ax.plot(ll, l_top, "-o", color=col, lw=1.8, ms=3.8, label=f"{lbl}")
        ax.plot(ll, l_bot, "--s", color=col, lw=1.4, ms=3.0, alpha=0.8)
    ax.axvline(0.0, color="black", lw=0.9, ls=":", alpha=0.6)
    ax.axhline(0.0, color="gray", lw=0.8, ls=":", alpha=0.6)
    ax.set_xlabel(r"Bifurcation parameter $\lambda$")
    ax.set_ylabel(r"Autonomous Lyapunov exponent $\Lambda$")
    ax.set_title(r"(c) Post-Training Autonomous Lyapunov Spectrum ($u_t \equiv 0$)")
    ax.legend(loc="lower left", framealpha=0.92, ncol=2)
    ax.grid(True, alpha=0.25)

    # (d) BPTT Forward-Backward Gradient Norm Duality
    ax = axes[1, 1]
    d_gr = np.load(os.path.join(BIPC_RES, "phase3", "reservoir_and_grads.npz"))
    lams_g = d_gr["lams_grad"]
    g_ang = d_gr["g_ang"]
    g_rad = d_gr["g_rad"]
    T = g_ang.shape[1]
    lags = np.arange(T)[::-1]
    cols = plt.cm.coolwarm(np.linspace(0.05, 0.95, len(lams_g)))
    for i, lv in enumerate(lams_g):
        na = g_ang[i] / max(g_ang[i, -1], 1e-30)
        nr = g_rad[i] / max(g_rad[i, -1], 1e-30)
        ax.semilogy(lags, na, "-", color=cols[i], lw=1.9, label=rf"$\lambda={lv:+.2f}$")
        if lv > 0.04:
            ax.semilogy(lags, nr, "--", color=cols[i], lw=1.2, alpha=0.65)
    ax.set_xlabel(r"Backward lag $\Delta = T - t$")
    ax.set_ylabel(r"Normalized adjoint norm $|g(T-\Delta)| / |g(T)|$")
    ax.set_title(r"(d) Forward–Backward Gradient Duality (solid: $\theta$, dashed: $r$)")
    ax.set_ylim(1e-8, 4.0)
    ax.set_xlim(0, 100)
    ax.legend(loc="lower left", ncol=2, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    save_fig(fig, "fig1_paradox_and_duality")


def make_fig2():
    """Fig. 2: Universal Two-Sided Phase Atlas, 1/d Fading Universality & Fixed-Reservoir vs BPTT."""
    cmap, _ = make_task_cmap("mg")
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)

    d_lin = np.load(os.path.join(PRX_RES, "task10_full_regime", "hires_lin_80x100.npz"))
    d_nl = np.load(os.path.join(PRX_RES, "task10_full_regime", "hires_nl_80x100.npz"))

    # (a) Linear atlas + Prop. 3 lower cliff
    for ax, d, title, d_deg in [
        (axes[0, 0], d_lin, r"(a) Linear ($y = a$): One-Sided Fading Cliff", 1),
        (axes[0, 1], d_nl, r"(b) Nonlinear ($y = \sqrt{3}\,ab$): Two-Sided Corridor", 2),
    ]:
        mask = d["delays"] >= 10
        ds_sub = d["delays"][mask]
        g_sub = d["grid"][:, mask]
        x_e = _log_edges(ds_sub)
        y_e = _param_grid_edges(d["lams"])
        im = ax.pcolormesh(x_e, y_e, beyond_ipc_r2_map(g_sub), cmap=cmap, vmin=0.0, vmax=1.0, shading="flat")
        ax.axhline(0.0, color="white", lw=1.2, zorder=4)
        ds_line = np.geomspace(ds_sub[0], ds_sub[-1], 200)
        c_val = 6.40 / d_deg
        ax.plot(ds_line, -c_val / ds_line, "c--", lw=1.7, zorder=5,
                label=rf"Prop. 3: $\lambda_{{\min}} = -{c_val:.2f}/D$")
        ax.set_xscale("log")
        ax.set_xlim(x_e[0], x_e[-1])
        ax.set_ylim(y_e[0], y_e[-1])
        ax.set_xlabel(r"Task delay $D$ (steps)")
        ax.set_ylabel(r"Bifurcation parameter $\lambda$")
        ax.set_title(title)
        ax.legend(loc="lower right", facecolor="black", framealpha=0.72, labelcolor="white")
    cbar = fig.colorbar(im, ax=[axes[0, 0], axes[0, 1]], pad=0.015, fraction=0.025)
    cbar.set_ticks(beyond_ipc_r2_map(BEYOND_IPC_R2_TICK_VALS))
    cbar.set_ticklabels(BEYOND_IPC_R2_TICK_LABELS)
    cbar.set_label(r"Test $R^2$ (%)")

    # (c) Degree d=1,2,3 Legendre 1/d fading-cliff universality
    ax = axes[1, 0]
    d3 = np.load(os.path.join(BIPC_RES, "phase1", "cubic_d3_slice.npz"))
    ds3 = d3["delays"].astype(np.float64)
    lams3 = d3["lams"]
    ds_line = np.geomspace(ds3[0], ds3[-1], 200)
    for tk, d_deg, col, mk, lbl in [
        ("d1_lin", 1, "#1f77b4", "o", r"$d=1$: $P_1(a)=a$"),
        ("d2_leg", 2, "#ff7f0e", "s", r"$d=2$: $P_2(a)$"),
        ("d3_leg", 3, "#2ca02c", "^", r"$d=3$: $P_3(a)$"),
    ]:
        g = d3[f"grid__{tk}"]
        cliff = np.full(len(ds3), np.nan)
        for j in range(len(ds3)):
            col_g = g[:, j]
            pk = np.nanmax(col_g)
            above = np.where(col_g >= 0.80 * pk)[0]
            if len(above) > 0 and above[0] > 0:
                i = int(above[0])
                t = (0.80 * pk - col_g[i - 1]) / max(col_g[i] - col_g[i - 1], 1e-6)
                cliff[j] = lams3[i - 1] + t * (lams3[i] - lams3[i - 1])
        valid = np.isfinite(cliff) & (cliff < -1e-3)
        c80 = np.median(-cliff[valid & (ds3 >= 25)] * ds3[valid & (ds3 >= 25)])
        ax.loglog(ds3[valid], -cliff[valid], mk, color=col, ms=5.5, label=rf"{lbl} ($c_{{80}}={c80:.2f}$)")
        ax.loglog(ds_line, (5.77 / d_deg) / ds_line, "--", color=col, lw=1.4, alpha=0.8)
    ax.set_xlabel(r"Task delay $D$ (steps)")
    ax.set_ylabel(r"Fading cliff $|\lambda_{\min}(D, d)|$ (80% peak)")
    ax.set_title(r"(c) Universal $1/d$ Fading Law ($d=1, 2, 3$: $5.77, 3.12, 1.93$)")
    ax.legend(loc="lower left", framealpha=0.92)
    ax.grid(True, which="both", alpha=0.25)

    # (d) Fixed Reservoir Ridge vs End-to-End BPTT at D=100
    ax = axes[1, 1]
    d_res = np.load(os.path.join(BIPC_RES, "phase3", "reservoir_and_grads.npz"))
    d_st = np.load(os.path.join(BIPC_RES, "phase1", "stiffness_D100.npz"))
    j_res = int(np.argmin(np.abs(d_res["delays"] - 100)))
    ax.plot(d_res["lams_res"], d_res["res_lin"][:, j_res], "--", color="#1f77b4", lw=1.8, label="Fixed Reservoir Ridge: Linear")
    ax.plot(d_res["lams_res"], d_res["res_nl"][:, j_res], "--", color="#d62728", lw=1.8, label="Fixed Reservoir Ridge: Nonlinear")
    ax.plot(d_st["lams"], d_st["r2__d1_lin__rk4_h1"].mean(axis=1), "-o", color="#1f77b4", ms=3.0, lw=2.0, label="BPTT: Linear")
    ax.plot(d_st["lams"], d_st["r2__d2_bilin__rk4_h1"].mean(axis=1), "-s", color="#d62728", ms=3.0, lw=2.0, label="BPTT: Nonlinear")
    ax.axvline(0.0, color="black", lw=1.0, ls=":", alpha=0.6)
    ax.set_xlabel(r"Bifurcation parameter $\lambda$")
    ax.set_ylabel(r"Test $R^2$ (%)")
    ax.set_title(r"(d) Expressivity vs. Conditioning: Fixed Ridge vs. BPTT ($D=100$)")
    ax.set_xlim(-0.30, 1.00)
    ax.set_ylim(-2, 104)
    ax.legend(loc="center right", framealpha=0.92)
    ax.grid(True, alpha=0.25)

    save_fig(fig, "fig2_two_sided_atlas")


def make_fig3():
    """Fig. 3: Task-Space Geometry, Distractor Crossover & Hopf Universality (Van der Pol)."""
    cmap, _ = make_task_cmap("mg")
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.5), constrained_layout=True)

    # (a) Inubushi (D, log10(nu)) supercritical advantage
    ax = axes[0]
    d_sin = np.load(os.path.join(PRX_RES, "task10_full_regime", "hires_sin_28x28.npz"))
    g, lams, delays, log_nu = d_sin["grid"], d_sin["lams"], d_sin["delays"], d_sin["y_axis"]
    adv = np.nanmax(g[:, :, lams >= 0.05], axis=2) - np.nanmax(g[:, :, lams <= -0.10], axis=2)
    im1 = ax.pcolormesh(_log_edges(delays), _param_grid_edges(log_nu), adv, cmap="RdBu_r", vmin=-20, vmax=100, shading="flat")
    ax.set_xscale("log")
    ax.set_xlabel(r"Task delay $D$ (steps)")
    ax.set_ylabel(r"Nonlinearity $\log_{10}\nu$ in $y=\sin(\nu a)$")
    ax.set_title(r"(a) Inubushi Task Space ($\Delta R^2$: Supercrit $-$ Damped)")
    fig.colorbar(im1, ax=ax, pad=0.02, label=r"$\Delta R^2$ (pp)")

    # (b) Realistic streaming with distractors + Prop. 4 crossover D_c
    ax = axes[1]
    d_rl = np.load(os.path.join(PRX_RES, "task11_realistic_stream", "real_lin_60x80.npz"))
    im2 = ax.pcolormesh(_log_edges(d_rl["delays"]), _param_grid_edges(d_rl["lams"]),
                        beyond_ipc_r2_map(d_rl["grid"]), cmap=cmap, vmin=0.0, vmax=1.0, shading="flat")
    ax.axhline(0.0, color="white", lw=1.2)
    # Optimal ridge lambda*(D)
    ds_r = d_rl["delays"]
    lams_r = d_rl["lams"]
    ridge = np.array([lams_r[int(np.nanargmax(d_rl["grid"][:, j]))] for j in range(len(ds_r))])
    ax.plot(ds_r, ridge, "c-", lw=1.6, alpha=0.85, label=r"Empirical $\lambda^*(D)$")
    ax.axvline(98.0, color="lime", lw=1.4, ls="--", label=r"Prop. 4: $D_c \approx 98$")
    ax.set_xscale("log")
    ax.set_xlabel(r"Task delay $D$ (steps)")
    ax.set_ylabel(r"Bifurcation parameter $\lambda$")
    ax.set_title(r"(b) Streaming Distractors ($L_{\mathrm{pre}}=60, \sigma_{\mathrm{bg}}=0.20$)")
    ax.legend(loc="lower right", facecolor="black", framealpha=0.72, labelcolor="white")
    cb2 = fig.colorbar(im2, ax=ax, pad=0.02)
    cb2.set_ticks(beyond_ipc_r2_map(BEYOND_IPC_R2_TICK_VALS))
    cb2.set_ticklabels(BEYOND_IPC_R2_TICK_LABELS)
    cb2.set_label(r"Test $R^2$ (%)")

    # (c) Hopf Universality: Van der Pol vs Stuart-Landau
    ax = axes[2]
    d_vdp = np.load(os.path.join(BIPC_RES, "phase3", "vdp_clean.npz"))
    lv = d_vdp["lams"]
    ax.plot(lv, d_vdp["sl_lin"].mean(axis=1), "-o", color="#1f77b4", ms=3.2, lw=1.9, label="SL Linear")
    ax.plot(lv, d_vdp["sl_nl"].mean(axis=1), "-s", color="#d62728", ms=3.2, lw=1.9, label="SL Nonlinear")
    ax.plot(lv, d_vdp["vdp_lin"].mean(axis=1), "--o", color="#17becf", ms=3.2, lw=1.9, label="VdP Linear")
    ax.plot(lv, d_vdp["vdp_nl"].mean(axis=1), "--s", color="#ff7f0e", ms=3.2, lw=1.9, label="VdP Nonlinear")
    ax.axvline(0.0, color="black", lw=1.0, ls=":", alpha=0.6)
    ax.set_xlabel(r"Hopf bifurcation parameter $\lambda$")
    ax.set_ylabel(r"Test $R^2$ (%)")
    ax.set_title(r"(c) Hopf Universality: Van der Pol vs. SL ($D=100$)")
    ax.set_ylim(-2, 104)
    ax.legend(loc="lower right", framealpha=0.92)
    ax.grid(True, alpha=0.25)

    save_fig(fig, "fig3_task_space_and_universality")


def make_fig4():
    """Fig. 4: Breaking the Trade-off with Structurally Robust Bifurcation Mixtures."""
    cmap, _ = make_task_cmap("mg")
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), constrained_layout=True)

    # (a) Dual-horizon (D, p) map
    ax = axes[0, 0]
    d_mix = np.load(os.path.join(PRX_RES, "task12_bifurcation_mixture", "bifurcation_mixture_hires_51x40.npz"))
    im = ax.pcolormesh(_log_edges(d_mix["delays"]), _param_grid_edges(d_mix["p_fracs"]),
                       beyond_ipc_r2_map(d_mix["grid_dense"]), cmap=cmap, vmin=0.0, vmax=1.0, shading="flat")
    ax.axhline(0.78, color="cyan", lw=1.4, ls="--", label=r"Optimal band $p^* \approx 0.78$")
    ax.set_xscale("log")
    ax.set_xlabel(r"Long-horizon delay $D$ (steps)")
    ax.set_ylabel(r"Damped fraction $p$")
    ax.set_title(r"(a) Dual-Horizon $(D, p)$ Map (Dense Mixture)")
    ax.legend(loc="lower left", facecolor="black", framealpha=0.72, labelcolor="white")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_ticks(beyond_ipc_r2_map(BEYOND_IPC_R2_TICK_VALS))
    cb.set_ticklabels(BEYOND_IPC_R2_TICK_LABELS)
    cb.set_label(r"Test $R^2$ (%)")

    # (b) Directional coupling ablation
    ax = axes[0, 1]
    d_dir = np.load(os.path.join(BIPC_RES, "phase3", "directional_ablation.npz"))
    r2_d = d_dir["r2"]
    x = np.arange(4)
    w = 0.34
    for di, d_val in enumerate(d_dir["delays"]):
        mu, sd = r2_d[di].mean(axis=1), r2_d[di].std(axis=1)
        bars = ax.bar(x + (di - 0.5) * w, mu, yerr=sd, width=w, capsize=3.5,
                      color="#d62728" if di == 0 else "#1f77b4", alpha=0.88, label=rf"$D={d_val}$")
        for b, m in zip(bars, mu):
            ax.text(b.get_x() + b.get_width() / 2, m + 1.5, f"{m:.1f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels(["Dense\n(all-to-all)", "Modular\n(isolated)", r"Damp$\to$Sup", r"Sup$\to$Damp"])
    ax.set_ylabel(r"Dual-Horizon Test $R^2$ (%)")
    ax.set_title(r"(b) Directional Coupling Mechanism ($p=0.78$)")
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right")
    ax.grid(True, axis="y", alpha=0.25)

    # (c) Structural robustness to global drift: Mixture vs Fine-Tuned Criticality
    ax = axes[1, 0]
    d_dr = np.load(os.path.join(BIPC_RES, "phase3", "global_drift.npz"))
    deltas = d_dr["deltas"]
    r2_dr = d_dr["r2"]
    for ri, (col, fmt, lbl) in enumerate([
        ("#d62728", "-o", "Bifurcation Mixture (78%/22%)"),
        ("#1f77b4", "--s", r"Uniform Criticality ($\lambda=0$)"),
        ("#2ca02c", ":^", r"Uniform Damped ($\lambda=-0.08$)"),
        ("#9467bd", "-.v", r"Uniform Supercrit ($\lambda=+0.20$)"),
    ]):
        mu, sd = r2_dr[:, ri].mean(axis=1), r2_dr[:, ri].std(axis=1)
        ax.plot(deltas, mu, fmt, color=col, lw=2.0, ms=4.8, label=lbl)
        ax.fill_between(deltas, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=col, alpha=0.14)
    ax.axvline(0.0, color="black", lw=0.9, ls=":", alpha=0.6)
    ax.set_xlabel(r"Global parameter drift $\delta\lambda$")
    ax.set_ylabel(r"Dual-Horizon Test $R^2$ (%)")
    ax.set_title(r"(c) Global Drift Robustness: Mixture vs. Criticality ($D=150$)")
    ax.set_ylim(0, 104)
    ax.legend(loc="lower right", framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # (d) Empirical p*(w_NL) & p*(K) overlaid with Proposition 5 capacity-allocation law
    ax = axes[1, 1]
    d_sh = np.load(os.path.join(PRX_RES, "task13_mixture_shift", "mixture_band_shift.npz"))
    p_fracs = d_sh["p_fracs"]
    w_nl = d_sh["w_nl"]
    k_mem = d_sh["k_mem"]
    gw = d_sh["grid_w"]  # (n_p, n_w)
    gk = d_sh["grid_k"]  # (n_p, n_k)
    # Extract smooth ridge (centroid of top 2.5 pp band)
    def ridge_centroid(grid):
        out = []
        for j in range(grid.shape[1]):
            col = grid[:, j]
            pk = np.nanmax(col)
            mask = col >= pk - 2.5
            out.append(float(np.mean(p_fracs[mask])))
        return np.array(out)

    p_w_emp = ridge_centroid(gw)
    p_k_emp = ridge_centroid(gk)
    # Fit single constant kappa from w_NL=0.5 point: p*(0.5, 1) = 1 / (1 + sqrt(kappa))
    i_half = int(np.argmin(np.abs(w_nl - 0.5)))
    p0 = float(p_w_emp[i_half])
    kappa = ((1.0 - p0) / max(p0, 1e-4)) ** 2
    w_fine = np.linspace(0.08, 0.92, 200)
    p_w_th = 1.0 / (1.0 + np.sqrt(kappa * (1.0 - w_fine) / w_fine))

    ax.plot(w_nl, p_w_emp, "o", color="#d62728", ms=5.5, label=r"Empirical $p^*(w_{\mathrm{NL}})$ ($K=1$)")
    ax.plot(w_fine, p_w_th, "-", color="#d62728", lw=2.0, label=rf"Prop. 5 ($\kappa={kappa:.2f}$)")
    # Plot p*(K) as inset or second axis
    ax_in = ax.inset_axes([0.54, 0.12, 0.42, 0.42])
    k_fine = np.linspace(1.0, float(k_mem[-1]), 100)
    p_k_th = 1.0 / (1.0 + np.sqrt(kappa * k_fine))
    ax_in.plot(k_mem, p_k_emp, "s", color="#1f77b4", ms=4.5)
    ax_in.plot(k_fine, p_k_th, "-", color="#1f77b4", lw=1.6)
    ax_in.set_xlabel(r"Cues $K$", fontsize=8.0)
    ax_in.set_ylabel(r"$p^*(K)$", fontsize=8.0)
    ax_in.tick_params(labelsize=7.5)
    ax_in.set_ylim(0.35, 0.90)
    ax_in.grid(True, alpha=0.25)

    ax.set_xlabel(r"Nonlinear objective weight $w_{\mathrm{NL}}$")
    ax.set_ylabel(r"Optimal damped fraction $p^*$")
    ax.set_title(r"(d) Capacity-Allocation Law $p^*(w_{\mathrm{NL}}, K)$ (Prop. 5)")
    ax.set_ylim(0.15, 0.98)
    ax.legend(loc="upper left", framealpha=0.92)
    ax.grid(True, alpha=0.25)

    save_fig(fig, "fig4_bifurcation_mixtures")


def make_fig5():
    """Fig. 5: Isochrony, Shear-Enhanced Phase Diffusion & Diffusive Roll-off."""
    cmap, _ = make_task_cmap("mg")
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.5), constrained_layout=True)

    d_pd = np.load(os.path.join(BIPC_RES, "phase3", "phase_diffusion.npz"))
    emp_3d = d_pd["emp_rate"]
    pred_3d = d_pd["pred_rate"]
    lams = d_pd["lams"]
    g_imags = d_pd["gamma_imags"]
    sigs = d_pd["sigma_bgs"]

    # (a) Zero-parameter collapse across 624 conditions
    ax = axes[0]
    cols = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for i, lv in enumerate(lams):
        ax.loglog(pred_3d[i].ravel(), emp_3d[i].ravel(), "o", ms=3.5, alpha=0.75, color=cols[i], label=rf"$\lambda={lv:.2f}$")
    lo = min(pred_3d.min(), emp_3d.min()) * 0.7
    hi = max(pred_3d.max(), emp_3d.max()) * 1.4
    ax.loglog([lo, hi], [lo, hi], "k--", lw=1.4, label="Prop. 6 (1:1)")
    ax.set_xlabel(r"Analytical $v_\theta = \frac{\alpha^2\sigma_{\mathrm{eff}}^2}{2r^{*2}}[1+(\gamma_i/\gamma_r)^2]$")
    ax.set_ylabel(r"Empirical $\mathrm{Var}(\Delta\theta(D))/D$")
    ax.set_title(r"(a) Zero-Parameter Collapse ($\log_{10} R^2 = 99.95\%$)")
    ax.legend(loc="upper left", framealpha=0.92)
    ax.grid(True, which="both", alpha=0.25)

    # (b) Exact quadratic shear amplification
    ax = axes[1]
    g_ratio = g_imags / 0.10
    g_fine = np.linspace(g_ratio[0], g_ratio[-1], 200)
    ax.plot(g_fine, 1.0 + g_fine ** 2, "k--", lw=1.8, label=r"Prop. 6: $1 + (\gamma_i/\gamma_r)^2$")
    sig_idx = 5
    for i, lv in enumerate(lams):
        iso_val = emp_3d[i, len(g_imags) // 2, sig_idx]
        ax.plot(g_ratio, emp_3d[i, :, sig_idx] / iso_val, "o-", ms=4.2, lw=1.4, color=cols[i], label=rf"$\lambda={lv:.2f}$")
    ax.set_xlabel(r"Normalized shear $\gamma_{\mathrm{imag}} / |\gamma_{\mathrm{real}}|$")
    ax.set_ylabel(r"Diffusion amplification $D_\theta(\gamma_i)/D_\theta(0)$")
    ax.set_title("(b) Quadratic Shear-Enhanced Phase Diffusion")
    ax.legend(loc="upper center", framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # (c) Phase-diffusion roll-off sigma_bg propto D^{-1/2}
    ax = axes[2]
    d_iso = np.load(os.path.join(PRX_RES, "task14_isochrony_diffusion", "isochrony_and_diffusion.npz"))
    im = ax.pcolormesh(_log_edges(d_iso["delays"]), _log_edges(d_iso["sigma_bgs"]),
                       beyond_ipc_r2_map(d_iso["grid_diff"]), cmap=cmap, vmin=0.0, vmax=1.0, shading="flat")
    ds_l = np.geomspace(d_iso["delays"][0], d_iso["delays"][-1], 200)
    ax.plot(ds_l, 5.0 * (ds_l ** -0.5), "c--", lw=1.8, label=r"Prop. 6: $\sigma_{\mathrm{bg}} \propto D^{-1/2}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(d_iso["sigma_bgs"][0], d_iso["sigma_bgs"][-1])
    ax.set_xlabel(r"Task delay $D$ (steps)")
    ax.set_ylabel(r"Background noise $\sigma_{\mathrm{bg}}$")
    ax.set_title(r"(c) Diffusive Roll-Off Contour ($\lambda=+0.20, \gamma_i=0$)")
    ax.legend(loc="lower left", facecolor="black", framealpha=0.72, labelcolor="white")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_ticks(beyond_ipc_r2_map(BEYOND_IPC_R2_TICK_VALS))
    cb.set_ticklabels(BEYOND_IPC_R2_TICK_LABELS)
    cb.set_label(r"Test $R^2$ (%)")

    save_fig(fig, "fig5_isochrony_and_diffusion")


def make_figS1():
    """Fig. S1: Supplementary Stiffness Verification (4 Integrators) & Network Size Scaling (N=10, 50, 200)."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5), sharey=True, constrained_layout=True)

    # (a) Stiffness verification
    ax = axes[0]
    d_st = np.load(os.path.join(BIPC_RES, "phase1", "stiffness_D100.npz"))
    ls = d_st["lams"]
    for name, col, lsty, lbl in [
        ("rk4_h1", "#1f77b4", "-", r"RK4 ($h=1.0$)"),
        ("rk4_h01", "#d62728", "--", r"RK4 ($h=0.1$)"),
        ("lie_trotter_h1", "#2ca02c", "-.", r"Lie–Trotter exact ($h=1.0$)"),
        ("strang_h025", "#9467bd", ":", r"Strang exact ($h=0.25$)"),
    ]:
        ax.plot(ls, d_st[f"r2__d2_bilin__{name}"].mean(axis=1), ls=lsty, color=col, lw=2.0, label=lbl)
    ax.axvline(0.0, color="black", lw=0.9, ls=":", alpha=0.6)
    ax.set_xlabel(r"Bifurcation parameter $\lambda$")
    ax.set_ylabel(r"Test $R^2$ (%)")
    ax.set_title(r"(a) Integrator Convergence Check (Nonlinear, $D=100$)")
    ax.set_ylim(-2, 104)
    ax.legend(loc="upper right", framealpha=0.92)
    ax.grid(True, alpha=0.25)

    # (b) N-scaling
    ax = axes[1]
    d_un = np.load(os.path.join(BIPC_RES, "phase3", "universality_and_N.npz"))
    ln = d_un["lams"]
    for N_val, col in [(10, "#2ca02c"), (50, "#1f77b4"), (200, "#9467bd")]:
        ax.plot(ln, d_un[f"slon_N{N_val}_lin"].mean(axis=1), "-", color=col, lw=1.9, label=rf"Linear ($N={N_val}$)")
        ax.plot(ln, d_un[f"slon_N{N_val}_nl"].mean(axis=1), "--", color=col, lw=1.9, label=rf"Nonlinear ($N={N_val}$)")
    ax.axvline(0.0, color="black", lw=0.9, ls=":", alpha=0.6)
    ax.set_xlabel(r"Bifurcation parameter $\lambda$")
    ax.set_title(r"(b) Network Size Scaling ($N \in \{10, 50, 200\}$, $D=100$)")
    ax.legend(loc="lower right", ncol=2, framealpha=0.92)
    ax.grid(True, alpha=0.25)

    save_fig(fig, "figS1_stiffness_and_Nscaling")


def main():
    set_pub_style()
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_figS1()
    print("[Figures] All publication figures generated successfully!", flush=True)


if __name__ == "__main__":
    main()
