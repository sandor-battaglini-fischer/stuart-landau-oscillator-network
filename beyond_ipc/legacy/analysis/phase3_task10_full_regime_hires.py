"""Phase 3 / Task 10 — Stage 2 Publication-Grade High-Resolution Full-Regime Suite (4x H200).

All runs use Heterogeneous frequencies omega_i = linspace(0.05, 0.50, N=50) and
exact black-bounded ranges discovered in Stage 1 Coarse Scout:
  - D in [4, 1000] (2.4 orders of magnitude)
  - lambda in [-0.80, +1.00] (captures both South fading cliff and North clamping black wall)
  - log10(nu) in [-1.0, +2.2] (captures full Inubushi nonlinearity up to black ceiling)

Modes (4 parallel H200 GPUs):
  --mode hires_lin   : 80 delays D in [4, 1000] x 100 lambdas in [-0.80, +1.00], Linear y = a
  --mode hires_nl    : 80 delays D in [4, 1000] x 100 lambdas in [-0.80, +1.00], Nonlinear y = sqrt(3)*a*b
  --mode hires_blend : 32 delays D in [4, 1000] x 32 f_NL in [0, 1] x 16 lambdas in [-0.60, +0.90]
  --mode hires_sin   : 28 delays D in [4, 1000] x 28 log10(nu) in [-1.0, +2.2] x 16 lambdas in [-0.60, +0.90]
  --mode plot        : Render publication figures 20_full_regime_lin_vs_nl.png,
                       21_full_regime_task_space_blend.png, and 22_full_regime_task_space_sin.png
"""
import argparse
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import (
    BEYOND_IPC_R2_TICK_LABELS,
    BEYOND_IPC_R2_TICK_VALS,
    beyond_ipc_r2_map,
    paper_rc,
    save_prx_figure,
)
from analysis.prx_revision.phase3_task8_highres_gpu import (
    _log_edges,
    make_dataset_gpu,
    unique_log_delays,
)
from analysis.prx_revision.phase3_task9_het_and_longD import OMEGA_HET
from analysis.prx_revision.phase3_task10_full_regime_scout import (
    make_dataset_sin_gpu,
    train_batched_safe,
)
from experiments.grid_search.lga_heatmaps import _param_grid_edges, make_task_cmap

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
OUT_BASE = os.path.join(REV_ROOT, "task10_full_regime")
HIRES_LIN_NPZ = os.path.join(OUT_BASE, "hires_lin_80x100.npz")
HIRES_NL_NPZ = os.path.join(OUT_BASE, "hires_nl_80x100.npz")
HIRES_BLEND_NPZ = os.path.join(OUT_BASE, "hires_blend_32x32.npz")
HIRES_SIN_NPZ = os.path.join(OUT_BASE, "hires_sin_28x28.npz")

FIG20_PNG = os.path.join(REV_ROOT, "figures_png", "20_full_regime_lin_vs_nl_het.png")
FIG21_PNG = os.path.join(REV_ROOT, "figures_png", "21_full_regime_task_space_blend_het.png")
FIG22_PNG = os.path.join(REV_ROOT, "figures_png", "22_full_regime_task_space_sin_het.png")

# High-res grids (exact Stage-1 discovered ranges)
HIRES_DELAYS_DL = unique_log_delays(4, 1000, 80)
HIRES_LAMS_DL = np.linspace(-0.80, 1.00, 100, dtype=np.float32)

HIRES_DELAYS_BLEND = unique_log_delays(4, 1000, 32)
HIRES_F_NL = np.linspace(0.0, 1.0, 32, dtype=np.float32)

HIRES_DELAYS_SIN = unique_log_delays(4, 1000, 28)
HIRES_LOG_NU = np.linspace(-1.0, 2.2, 28, dtype=np.float32)  # nu in [0.10, 158.5]

HIRES_LAMS_TS = np.unique(np.round(np.concatenate([
    np.linspace(-0.60, -0.25, 4),
    np.linspace(-0.18, +0.25, 8),
    np.linspace(+0.35, +0.90, 4),
]), 4)).astype(np.float32)


def run_hires_dl(is_nl: bool, device: torch.device):
    os.makedirs(OUT_BASE, exist_ok=True)
    npz_path = HIRES_NL_NPZ if is_nl else HIRES_LIN_NPZ
    tag = "HiResNL" if is_nl else "HiResLin"
    n_l, n_d = len(HIRES_LAMS_DL), len(HIRES_DELAYS_DL)
    grid = np.full((n_l, n_d), np.nan, dtype=np.float32)
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        if d["grid"].shape == grid.shape:
            grid = d["grid"].copy()

    t0 = time.time()
    print(f"[{tag}] {n_d} delays D in [{HIRES_DELAYS_DL[0]}, {HIRES_DELAYS_DL[-1]}] x {n_l} lams on {device}", flush=True)
    for j, delay in enumerate(HIRES_DELAYS_DL):
        if np.all(np.isfinite(grid[:, j])):
            continue
        td = time.time()
        f_val = 1.0 if is_nl else 0.0
        u_tr, y_tr, u_va, y_va, u_te, y_te = make_dataset_gpu(int(delay), [f_val] * n_l, device)
        grid[:, j] = train_batched_safe(
            u_tr, y_tr, u_va, y_va, u_te, y_te,
            HIRES_LAMS_DL.tolist(), device, seed=42 + int(delay),
        )
        np.savez(npz_path, delays=HIRES_DELAYS_DL, lams=HIRES_LAMS_DL, grid=grid, omega_het=OMEGA_HET)
        if (j + 1) % 2 == 0 or j == 0 or j == n_d - 1:
            print(f"[{tag}] {j+1:2d}/{n_d} D={delay:4d} ({time.time()-td:.1f}s, elapsed {(time.time()-t0)/60:.1f}m) "
                  f"maxR2={np.nanmax(grid[:, j]):5.1f}%", flush=True)


def run_hires_ts(kind: str, device: torch.device):
    os.makedirs(OUT_BASE, exist_ok=True)
    if kind == "blend":
        npz_path = HIRES_BLEND_NPZ
        delays = HIRES_DELAYS_BLEND
        y_axis = HIRES_F_NL
        tag = "HiResBlend"
    else:
        npz_path = HIRES_SIN_NPZ
        delays = HIRES_DELAYS_SIN
        y_axis = HIRES_LOG_NU
        tag = "HiResSin"

    n_y, n_d, n_l = len(y_axis), len(delays), len(HIRES_LAMS_TS)
    grid = np.full((n_y, n_d, n_l), np.nan, dtype=np.float32)
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        if d["grid"].shape == grid.shape:
            grid = d["grid"].copy()

    # Chunk across y_axis (e.g. 16 y-values x 16 lams = 256 models per chunk -> fast & safe on H200 144 GB)
    y_chunk = 14 if kind == "sin" else 16
    t0 = time.time()
    print(f"[{tag}] {n_d} delays x {n_y} NL-levels x {n_l} lams on {device} (y_chunk={y_chunk})", flush=True)
    for j, delay in enumerate(delays):
        if np.all(np.isfinite(grid[:, j, :])):
            continue
        td = time.time()
        for y0 in range(0, n_y, y_chunk):
            y1 = min(n_y, y0 + y_chunk)
            ys_sub = y_axis[y0:y1]
            lam_flat = [float(l) for _ in range(len(ys_sub)) for l in HIRES_LAMS_TS]
            y_flat = [float(yv) for yv in ys_sub for _ in range(n_l)]
            if kind == "sin":
                u_tr, y_tr, u_va, y_va, u_te, y_te = make_dataset_sin_gpu(int(delay), y_flat, device)
            else:
                u_tr, y_tr, u_va, y_va, u_te, y_te = make_dataset_gpu(int(delay), y_flat, device)
            res = train_batched_safe(
                u_tr, y_tr, u_va, y_va, u_te, y_te,
                lam_flat, device, seed=100 + int(delay),
            )
            grid[y0:y1, j, :] = res.reshape(len(ys_sub), n_l)
        np.savez(npz_path, delays=delays, y_axis=y_axis, lams=HIRES_LAMS_TS, grid=grid, omega_het=OMEGA_HET)
        print(f"[{tag}] {j+1:2d}/{n_d} D={delay:4d} ({time.time()-td:.1f}s, elapsed {(time.time()-t0)/60:.1f}m) "
              f"best_bot={np.nanmax(grid[0, j]):5.1f}% best_top={np.nanmax(grid[-1, j]):5.1f}%", flush=True)


def plot_all():
    paper_rc()
    cmap, _ = make_task_cmap("mg")

    # Figure 20: Full-Regime High-Res Het Linear vs Nonlinear (D in [10, 1000], lam in [-0.80, +1.00])
    # Uses unified lenient reddish-up-to-99% Beyond-IPC R^2 scale shared with Figs. 18, 19, 22a, 23.
    if os.path.exists(HIRES_LIN_NPZ) and os.path.exists(HIRES_NL_NPZ):
        d_lin = np.load(HIRES_LIN_NPZ)
        d_nl = np.load(HIRES_NL_NPZ)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), sharey=True, constrained_layout=True)
        for ax, d, title, coeff in [
            (ax1, d_lin, r"(a) Linear ($y = a$)", 6.5),
            (ax2, d_nl, r"(b) Nonlinear ($y = \sqrt{3}\,ab$)", 3.2),
        ]:
            mask_d = d["delays"] >= 10
            ds_sub = d["delays"][mask_d]
            g_sub = d["grid"][:, mask_d]
            x_e = _log_edges(ds_sub)
            y_e = _param_grid_edges(d["lams"])
            z_grid = beyond_ipc_r2_map(g_sub)
            im = ax.pcolormesh(x_e, y_e, z_grid, cmap=cmap, vmin=0.0, vmax=1.0, shading="flat")
            ax.axhline(0.0, color="white", lw=1.4, zorder=4)
            ax.set_xscale("log")
            ax.set_xlim(x_e[0], x_e[-1])
            ax.set_ylim(y_e[0], y_e[-1])
            ax.set_xlabel(r"Task delay $D$ (steps)")
            ax.set_title(title, fontsize=13)
        ax1.set_ylabel(r"Bifurcation parameter $\lambda$")
        cbar = fig.colorbar(im, ax=[ax1, ax2], pad=0.02, fraction=0.03)
        cbar.set_ticks(beyond_ipc_r2_map(BEYOND_IPC_R2_TICK_VALS))
        cbar.set_ticklabels(BEYOND_IPC_R2_TICK_LABELS)
        cbar.set_label(r"Test $R^2$ (%)")
        save_prx_figure(fig, FIG20_PNG)
        plt.close(fig)
        print(f"[Task10] Saved {FIG20_PNG}", flush=True)

    # Figure 21: Full-Regime (D, f_NL) Blend Task-Space Phase Diagram
    if os.path.exists(HIRES_BLEND_NPZ):
        d = np.load(HIRES_BLEND_NPZ)
        g, lams, delays, f_nl = d["grid"], d["lams"], d["delays"], d["y_axis"]
        lam_min = np.full((len(f_nl), len(delays)), np.nan, dtype=np.float32)
        for i in range(len(f_nl)):
            for j in range(len(delays)):
                col = g[i, j, :]
                if not np.any(np.isfinite(col)):
                    continue
                pk = np.nanmax(col)
                ok = np.where(col >= 0.90 * pk)[0]
                if len(ok) > 0:
                    lam_min[i, j] = lams[ok[0]]
        best_nondec = np.nanmax(g[:, :, lams >= -1e-6], axis=2)
        best_damped = np.nanmax(g[:, :, lams <= -0.15 + 1e-6], axis=2)
        adv = best_nondec - best_damped

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=True, constrained_layout=True)
        x_e = _log_edges(delays)
        y_e = _param_grid_edges(f_nl)
        im1 = ax1.pcolormesh(x_e, y_e, lam_min, cmap="coolwarm", vmin=-0.60, vmax=0.05, shading="flat")
        ax1.set_xscale("log")
        ax1.set_xlabel(r"Task delay $D$ (steps)")
        ax1.set_ylabel(r"Nonlinear variance fraction $f_{\mathrm{NL}}$")
        ax1.set_title(r"(a) Minimum viable $\lambda_{\min}$", fontsize=13)
        fig.colorbar(im1, ax=ax1, pad=0.02, label=r"$\lambda_{\min}$ ($\geq 90\%$ peak)")

        im2 = ax2.pcolormesh(x_e, y_e, adv, cmap="RdBu_r", vmin=-20.0, vmax=100.0, shading="flat")
        ax2.set_xscale("log")
        ax2.set_xlabel(r"Task delay $D$ (steps)")
        ax2.set_title(r"(b) Non-decaying vs. damped ($\lambda \leq -0.15$)", fontsize=13)
        fig.colorbar(im2, ax=ax2, pad=0.02, label=r"$\Delta R^2$ (pp)")
        save_prx_figure(fig, FIG21_PNG)
        plt.close(fig)
        print(f"[Task10] Saved {FIG21_PNG}", flush=True)

    # Figure 22: Full-Regime Inubushi (D, log10(nu)) Task-Space Phase Diagram
    if os.path.exists(HIRES_SIN_NPZ):
        d = np.load(HIRES_SIN_NPZ)
        g, lams, delays, log_nu = d["grid"], d["lams"], d["delays"], d["y_axis"]
        peak_r2 = np.nanmax(g, axis=2)
        best_sup = np.nanmax(g[:, :, lams >= 0.05], axis=2)
        best_damp = np.nanmax(g[:, :, lams <= -0.10], axis=2)
        adv_sin = best_sup - best_damp

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=True, constrained_layout=True)
        x_e = _log_edges(delays)
        y_e = _param_grid_edges(log_nu)
        im1 = ax1.pcolormesh(x_e, y_e, beyond_ipc_r2_map(peak_r2), cmap=cmap, vmin=0.0, vmax=1.0, shading="flat")
        ax1.set_xscale("log")
        ax1.set_xlabel(r"Task delay $D$ (steps)")
        ax1.set_ylabel(r"Nonlinearity $\log_{10}(\nu)$ in $y = \sin(\nu a)$")
        ax1.set_title(r"(a) Peak SL ($N=50$) $R^2$ across $\lambda$", fontsize=13)
        cb1 = fig.colorbar(im1, ax=ax1, pad=0.02, label=r"Peak Test $R^2$ (%)")
        cb1.set_ticks(beyond_ipc_r2_map(BEYOND_IPC_R2_TICK_VALS))
        cb1.set_ticklabels(BEYOND_IPC_R2_TICK_LABELS)

        im2 = ax2.pcolormesh(x_e, y_e, adv_sin, cmap="RdBu_r", vmin=-20.0, vmax=100.0, shading="flat")
        ax2.set_xscale("log")
        ax2.set_xlabel(r"Task delay $D$ (steps)")
        ax2.set_title(r"(b) Supercritical vs. damped ($\lambda \leq -0.10$)", fontsize=13)
        fig.colorbar(im2, ax=ax2, pad=0.02, label=r"$\Delta R^2$ (pp)")
        save_prx_figure(fig, FIG22_PNG)
        plt.close(fig)
        print(f"[Task10] Saved {FIG22_PNG}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["hires_lin", "hires_nl", "hires_blend", "hires_sin", "plot"], required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "hires_lin":
        run_hires_dl(False, device)
    elif args.mode == "hires_nl":
        run_hires_dl(True, device)
    elif args.mode == "hires_blend":
        run_hires_ts("blend", device)
    elif args.mode == "hires_sin":
        run_hires_ts("sin", device)
    elif args.mode == "plot":
        plot_all()


if __name__ == "__main__":
    main()
