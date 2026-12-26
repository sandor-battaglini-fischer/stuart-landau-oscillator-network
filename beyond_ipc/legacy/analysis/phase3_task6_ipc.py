"""Phase 3 / Task 6 (Optional) — Linear and Nonlinear Information Processing Capacity (IPC).

Follows Dambre et al. (2012), Sci. Rep. 2, 514 (Ref. [42] in manuscript):
  - Input: bounded i.i.d. scalar u(t) ~ Uniform[-1, 1], T_wash = 1000, T_eval = 5000.
  - Fixed untrained SLON (rk4_h1, N = 50, omega = 0.224, alpha = 0.04, gamma_real = -0.10,
    gamma_imag = 0.0), reading out full 2N = 100 real/imag state coordinates via linear readout.
  - Fading-memory / echo-state property (ESP) check: drive the identical input u(t) from
    two distinct initial conditions z^(1)(0) = 0 and z^(2)(0) ~ N(0, 0.5^2), and measure the
    post-washout relative state discrepancy Delta_IC.
  - Orthonormal Legendre polynomial basis on Uniform[-1, 1]:
      * Degree 1 (linear):    P_1(u_{t-tau}), tau = 1..80
      * Degree 2 (quadratic): P_2(u_{t-tau}) [tau=1..40] + P_1(u_{t-t1})P_1(u_{t-t2}) [1<=t1<t2<=30]
      * Degree 3 (cubic):     P_3(u_{t-tau}) [tau=1..30] + P_2(t1)P_1(t2) [t1!=t2<=20]
                              + P_1(t1)P_1(t2)P_1(t3) [1<=t1<t2<t3<=15]
  - Finite-sample threshold (Dambre et al. 2012): chi^2_r(1 - 1e-4) / T_eval using the effective
    SVD rank r of the centered state matrix S, zeroing sub-threshold capacities.
  - Compares SL (with tanh), SL w/o tanh (intrinsic |z|^2 z only), and LO w/o tanh (pure linear,
    for lambda < 0) across lambda in [-0.50, +0.50] and 5 random network seeds.

Outputs under results/prx_revision/task6_ipc/ and results/prx_revision/figures_png/11_slon_ipc_memory_capacity.png.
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

OUT_BASE = os.path.join(PROJECT_ROOT, "results", "prx_revision", "task6_ipc")
FIG_PNG = os.path.join(PROJECT_ROOT, "results", "prx_revision", "figures_png", "11_slon_ipc_memory_capacity.png")

LAMBDAS = [-0.50, -0.40, -0.30, -0.20, -0.10, -0.05, 0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]
SEEDS = [0, 1, 2, 3, 4]
T_WASH = 1000
T_EVAL = 5000
T_TOTAL = T_WASH + T_EVAL
N_NODES = 50
OMEGA = 2.0 * math.pi / 28.0  # ~0.224, paper sMNIST reference
ALPHA = 0.04                  # paper weak-drive regime map value
GAMMA_REAL = -0.10
GAMMA_IMAG = 0.0
ESP_THRESH = 1e-3


def build_legendre_targets(u: np.ndarray, t_wash: int):
    """Build normalized, mean-zero orthonormal Legendre target matrices for degrees 1, 2, 3.

    u has shape (T_total,) ~ Uniform[-1, 1]. Returns dict {1: Y1, 2: Y2, 3: Y3} where each
    Y_d has shape (T_eval, M_d) with unit-norm, mean-zero columns.
    """
    t_eval = len(u) - t_wash
    # Precompute lagged P1, P2, P3 for tau = 1..80
    max_lag = 80
    p1 = np.empty((max_lag + 1, t_eval), dtype=np.float64)
    p2 = np.empty((max_lag + 1, t_eval), dtype=np.float64)
    p3 = np.empty((max_lag + 1, t_eval), dtype=np.float64)
    for tau in range(1, max_lag + 1):
        ul = u[t_wash - tau : t_wash - tau + t_eval]
        p1[tau] = ul
        p2[tau] = 0.5 * (3.0 * ul * ul - 1.0)
        p3[tau] = 0.5 * (5.0 * ul * ul * ul - 3.0 * ul)

    def normalize_cols(cols):
        Y = np.stack(cols, axis=1)
        Y = Y - Y.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(Y, axis=0, keepdims=True)
        return Y / np.maximum(norms, 1e-15)

    # Degree 1: lags 1..80
    c1 = [p1[tau] for tau in range(1, 81)]

    # Degree 2: P2(tau=1..40) + P1(t1)*P1(t2) (1 <= t1 < t2 <= 30)
    c2 = [p2[tau] for tau in range(1, 41)]
    for t1 in range(1, 31):
        for t2 in range(t1 + 1, 31):
            c2.append(p1[t1] * p1[t2])

    # Degree 3: P3(tau=1..30) + P2(t1)*P1(t2) (t1 != t2 <= 20) + P1(t1)*P1(t2)*P1(t3) (1<=t1<t2<t3<=15)
    c3 = [p3[tau] for tau in range(1, 31)]
    for t1 in range(1, 21):
        for t2 in range(1, 21):
            if t1 != t2:
                c3.append(p2[t1] * p1[t2])
    for t1 in range(1, 16):
        for t2 in range(t1 + 1, 16):
            for t3 in range(t2 + 1, 16):
                c3.append(p1[t1] * p1[t2] * p1[t3])

    return {1: normalize_cols(c1), 2: normalize_cols(c2), 3: normalize_cols(c3)}


@torch.no_grad()
def run_network_states(dynamics: str, use_tanh: bool, lam: float, seed: int, u_tensor: torch.Tensor):
    """Run fixed SLON from two initial conditions (zero & random) on identical input u_tensor (T, 1, 1)."""
    torch.manual_seed(1000 + seed)
    model = build_oscillator(
        dynamics, 1, N_NODES, 1, 1.0, ALPHA, OMEGA, 0.01,
        lambda_param=lam, gamma_real=GAMMA_REAL, gamma_imag=GAMMA_IMAG,
        use_tanh=use_tanh, integrator="rk4", substeps=1,
    )
    model.eval()

    # Run 1: zero initial condition
    ret1 = model(u_tensor, random_init=None, record=True)
    zr1 = ret1["rec_z_real"][0].numpy().astype(np.float64)
    zi1 = ret1["rec_z_imag"][0].numpy().astype(np.float64)
    s1 = np.concatenate([zr1, zi1], axis=1)  # (T_total, 2N)

    # Run 2: random initial condition (same weights, same input)
    torch.manual_seed(9000 + seed)
    ret2 = model(u_tensor, random_init=0.5, record=True)
    zr2 = ret2["rec_z_real"][0].numpy().astype(np.float64)
    zi2 = ret2["rec_z_imag"][0].numpy().astype(np.float64)
    s2 = np.concatenate([zr2, zi2], axis=1)

    if not (np.isfinite(s1).all() and np.isfinite(s2).all()):
        return None, float("inf"), float("inf")

    s1_ev = s1[T_WASH:]
    s2_ev = s2[T_WASH:]
    diff_rms = float(np.sqrt(np.mean(np.sum((s1_ev - s2_ev) ** 2, axis=1))))
    state_rms = float(np.sqrt(np.mean(np.sum(s1_ev ** 2, axis=1))))
    delta_ic = diff_rms / (state_rms + 1e-12)
    max_abs_z = float(np.sqrt(zr1[T_WASH:] ** 2 + zi1[T_WASH:] ** 2).max())
    return s1_ev, delta_ic, max_abs_z


def compute_ipc(states: np.ndarray, targets_by_deg: dict, p_val: float = 1e-4):
    """Compute thresholded degree-1, 2, 3 capacities via thin SVD of centered states."""
    t_eval = states.shape[0]
    sc = states - states.mean(axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(sc, full_matrices=False)
    if s.size == 0 or s[0] < 1e-14:
        return {1: 0.0, 2: 0.0, 3: 0.0, "total": 0.0, "rank": 0, "eps": 0.0}
    keep = s > (1e-10 * s[0])
    U_eff = U[:, keep]
    rank = int(U_eff.shape[1])
    eps = float(chi2.ppf(1.0 - p_val, df=rank) / t_eval)

    out = {"rank": rank, "eps": eps}
    tot = 0.0
    for d in (1, 2, 3):
        proj = U_eff.T @ targets_by_deg[d]  # (rank, M_d)
        caps = np.sum(proj * proj, axis=0)
        caps = np.where(caps >= eps, caps, 0.0)
        cd = float(np.sum(caps))
        out[d] = cd
        tot += cd
    out["total"] = tot
    return out


def run_all():
    os.makedirs(OUT_BASE, exist_ok=True)
    t0 = time.perf_counter()
    results = []

    variants = [
        ("SL", "sl", True, LAMBDAS),
        ("SL w/o tanh", "sl", False, LAMBDAS),
        ("LO w/o tanh", "lo", False, [l for l in LAMBDAS if l < 0.0]),
    ]

    for seed in SEEDS:
        rng = np.random.default_rng(2026 + seed)
        u = rng.uniform(-1.0, 1.0, size=T_TOTAL)
        targets = build_legendre_targets(u, T_WASH)
        u_tensor = torch.from_numpy(u.astype(np.float32)).view(T_TOTAL, 1, 1)

        for vname, dyn, ut, lams in variants:
            for lam in lams:
                states, delta_ic, max_z = run_network_states(dyn, ut, lam, seed, u_tensor)
                if states is None:
                    rec = dict(
                        variant=vname, dynamics=dyn, use_tanh=ut, lam=lam, seed=seed,
                        status="diverged", delta_ic=None, max_abs_z=None,
                        c1=None, c2=None, c3=None, c_tot=None, rank=0,
                    )
                else:
                    ipc = compute_ipc(states, targets)
                    rec = dict(
                        variant=vname, dynamics=dyn, use_tanh=ut, lam=lam, seed=seed,
                        status="ok", delta_ic=delta_ic, max_abs_z=max_z,
                        c1=ipc[1], c2=ipc[2], c3=ipc[3], c_tot=ipc["total"],
                        rank=ipc["rank"], eps=ipc["eps"],
                    )
                results.append(rec)
        print(f"[IPC] Finished seed {seed} ({time.perf_counter() - t0:.1f}s)", flush=True)

    with open(os.path.join(OUT_BASE, "ipc_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[IPC] Saved {len(results)} measurements in {time.perf_counter() - t0:.1f}s", flush=True)
    return results


def summarize_and_plot(results=None):
    if results is None:
        with open(os.path.join(OUT_BASE, "ipc_results.json")) as f:
            results = json.load(f)

    def stats(vname, lam, key):
        vals = [r[key] for r in results if r["variant"] == vname and abs(r["lam"] - lam) < 1e-9
                and r["status"] == "ok" and r[key] is not None and np.isfinite(r[key])]
        if not vals:
            return np.nan, np.nan
        return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

    # Markdown summary
    md = [
        "# Phase 3 / Task 6 — Linear & Nonlinear Information Processing Capacity (IPC)\n",
        f"Protocol: $u(t) \\sim \\mathcal{{U}}[-1, 1]$ i.i.d., $T_{{\\text{{wash}}}}={T_WASH}$, $T_{{\\text{{eval}}}}={T_EVAL}$, "
        f"$N={N_NODES}$ ($2N={2*N_NODES}$ readout dims), `rk4_h1`, $\\omega={OMEGA:.3f}$, $\\alpha={ALPHA}$, "
        f"$\\gamma_{{\\text{{real}}}}={GAMMA_REAL}$, $\\gamma_{{\\text{{imag}}}}={GAMMA_IMAG}$, 5 seeds. "
        f"Legendre basis up to degree 3 (80 deg-1, 475 deg-2, 865 deg-3 targets; $\\chi^2_r$ threshold $p=10^{{-4}}$).\n",
    ]
    for vname in ("SL", "SL w/o tanh", "LO w/o tanh"):
        lams = [l for l in LAMBDAS if l < 0.0] if vname == "LO w/o tanh" else LAMBDAS
        md.append(f"\n## {vname}\n")
        md.append("| $\\lambda$ | $\\Delta_{\\text{IC}}$ | ESP? | $C_1$ (linear) | $C_2$ (quad) | $C_3$ (cubic) | $C_{\\text{tot}}$ |")
        md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for l in lams:
            dic_m, _ = stats(vname, l, "delta_ic")
            c1_m, c1_s = stats(vname, l, "c1")
            c2_m, c2_s = stats(vname, l, "c2")
            c3_m, c3_s = stats(vname, l, "c3")
            ct_m, ct_s = stats(vname, l, "c_tot")
            esp = "Yes" if (np.isfinite(dic_m) and dic_m < ESP_THRESH) else "**No**"
            md.append(
                f"| `{l:+.2f}` | {dic_m:.2e} | {esp} | {c1_m:.2f} ± {c1_s:.2f} | "
                f"{c2_m:.2f} ± {c2_s:.2f} | {c3_m:.2f} ± {c3_s:.2f} | {ct_m:.2f} ± {ct_s:.2f} |"
            )

    with open(os.path.join(OUT_BASE, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    # 3-panel publication figure
    rc = paper_rc(**{
        "font.size": 21,
        "axes.titlesize": 23,
        "axes.labelsize": 23,
        "xtick.labelsize": 19,
        "ytick.labelsize": 19,
        "legend.fontsize": 16,
    })
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 3, figsize=(20.5, 6.6), constrained_layout=True)

        # Determine where ESP breaks for SL (mean delta_ic >= ESP_THRESH)
        esp_break_lams = [l for l in LAMBDAS if stats("SL", l, "delta_ic")[0] >= ESP_THRESH]
        esp_x0 = min(esp_break_lams) - 0.025 if esp_break_lams else 0.025

        # Panel (a): Fading-memory / IC-divergence diagnostic
        ax = axes[0]
        for vname, col, mk, ls in (
            ("SL", PALETTE["red"], "s", "-"),
            ("SL w/o tanh", PALETTE["amber"], "o", "--"),
            ("LO w/o tanh", PALETTE["blue"], "^", ":"),
        ):
            lams = [l for l in LAMBDAS if l < 0.0] if vname == "LO w/o tanh" else LAMBDAS
            ys = [max(stats(vname, l, "delta_ic")[0], 1e-16) for l in lams]
            ax.plot(lams, ys, marker=mk, markersize=6.5, lw=2.2, ls=ls, color=col, label=vname)
        ax.axhline(ESP_THRESH, color="#444444", ls="--", lw=1.3)
        ax.text(-0.48, ESP_THRESH * 2.2, "ESP threshold", fontsize=14, color="#333333")
        ax.axvspan(esp_x0, 0.54, color=PALETTE["gray"], alpha=0.14, zorder=0)
        ax.axvline(0.0, color=PALETTE["gray"], ls=":", lw=1.2)
        ax.set_yscale("log")
        ax.set_ylim(1e-16, 1e1)
        ax.set_xlim(-0.54, 0.54)
        ax.set_xlabel(r"Bifurcation parameter $\lambda$")
        ax.set_ylabel(r"IC divergence $\Delta_{\mathrm{IC}}$")
        ax.set_title("(a) Fading-Memory Check", loc="left", pad=10)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", frameon=True, framealpha=0.92)

        # Helper for IPC panels (b) and (c)
        def plot_ipc_panel(ax, vname, title, show_lo_ref=False):
            ax.axvspan(esp_x0, 0.54, color=PALETTE["gray"], alpha=0.14, zorder=0)
            ax.axvline(0.0, color=PALETTE["gray"], ls=":", lw=1.2)
            series = [
                ("c_tot", r"Total ($C_1+C_2+C_3$)", "#222222", "D", "-"),
                ("c1", r"Linear ($C_1$)", PALETTE["blue"], "s", "-"),
                ("c2", r"Quadratic ($C_2$)", PALETTE["green"], "^", "--"),
                ("c3", r"Cubic ($C_3$)", PALETTE["red"], "o", "-"),
            ]
            for key, lbl, col, mk, ls in series:
                ms_v = np.array([stats(vname, l, key)[0] for l in LAMBDAS])
                sd_v = np.array([stats(vname, l, key)[1] for l in LAMBDAS])
                ax.fill_between(LAMBDAS, ms_v - sd_v, ms_v + sd_v, color=col, alpha=0.16, linewidth=0)
                ax.plot(LAMBDAS, ms_v, marker=mk, markersize=6, lw=2.1, ls=ls, color=col, label=lbl)
            if show_lo_ref:
                lo_lams = [l for l in LAMBDAS if l < 0.0]
                lo_c1 = [stats("LO w/o tanh", l, "c1")[0] for l in lo_lams]
                ax.plot(lo_lams, lo_c1, marker="x", markersize=6.5, lw=1.7, ls=":", color=PALETTE["purple"],
                        label=r"LO w/o tanh ($C_1$)")
            ax.text(
                0.97, 0.96, "ESP broken\n(autonomous)",
                transform=ax.transAxes, ha="right", va="top", fontsize=13.5, color="#555555",
            )
            ax.set_xlim(-0.54, 0.54)
            ax.set_ylim(0, None)
            ax.set_xlabel(r"Bifurcation parameter $\lambda$")
            ax.set_ylabel("Capacity (dims)")
            ax.set_title(title, loc="left", pad=10)
            ax.grid(alpha=0.3)
            ax.legend(loc="upper right", bbox_to_anchor=(0.98, 0.83), fontsize=14.5, frameon=True, framealpha=0.94)

        plot_ipc_panel(axes[1], "SL", "(b) SL (with tanh) Capacity", show_lo_ref=False)
        plot_ipc_panel(axes[2], "SL w/o tanh", "(c) SL w/o tanh Capacity", show_lo_ref=True)

        # Match y-limits across (b) and (c) for direct comparison
        ymax = max(axes[1].get_ylim()[1], axes[2].get_ylim()[1])
        axes[1].set_ylim(0, ymax * 1.05)
        axes[2].set_ylim(0, ymax * 1.05)

        save_prx_figure(fig, os.path.join(OUT_BASE, "slon_ipc_memory_capacity.png"), FIG_PNG)
    print(f"[IPC] Wrote summary and plot -> {FIG_PNG}", flush=True)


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
