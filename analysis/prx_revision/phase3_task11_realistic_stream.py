"""Phase 3 / Task 11 — Realistic Streaming / Pre-Cue Interference Phase Diagram (H200).

Tests the two missing real-world pressures absent from clean reset episodes:
  1. Pre-cue distractor history (L_pre = 60 steps of full-amplitude U[-1, 1] inputs
     before cue `a`, which the network MUST forget -> favors damped lambda < 0 at short D).
  2. Realistic ongoing background activity during delay D (sigma_bg = 0.20 -> pulls
     supercritical phase-diffusion horizon tau_diff into observable D range).

Predicts a true diagonal optimal "banana" starting deep in the damped regime (lambda << 0)
at short D, climbing smoothly along lambda*(D) ~ -c/D across the Hopf bifurcation into
lambda >= 0 at long D, and bounded on all four sides!

Modes (2 parallel H200 GPUs):
  --mode real_lin : 24 delays D in [6, 1000] x 40 lams in [-0.70, +0.70], Linear y = a
  --mode real_nl  : 24 delays D in [6, 1000] x 40 lams in [-0.70, +0.70], Nonlinear y = sqrt(3)*a*b
  --mode plot     : Render 23_realistic_stream_phase_transition.png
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
from analysis.prx_revision.phase3_task8_highres_gpu import _log_edges, unique_log_delays
from analysis.prx_revision.phase3_task9_het_and_longD import OMEGA_HET
from analysis.prx_revision.phase3_task10_full_regime_scout import train_batched_safe
from experiments.grid_search.lga_heatmaps import _param_grid_edges, make_task_cmap

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
OUT_BASE = os.path.join(REV_ROOT, "task11_realistic_stream")
LIN_NPZ = os.path.join(OUT_BASE, "real_lin_60x80.npz")
NL_NPZ = os.path.join(OUT_BASE, "real_nl_60x80.npz")
FIG23_PNG = os.path.join(REV_ROOT, "figures_png", "23_realistic_stream_phase_transition.png")

L_PRE = 60
CUE_LEN = 10
SIGMA_BG = 0.20

DELAYS = unique_log_delays(6, 1000, 60)
LAMS = np.linspace(-0.70, 0.70, 80, dtype=np.float32)


def make_realistic_dataset_gpu(delay: int, is_nl: bool, n_models: int, device: torch.device,
                               n_train: int = 1600, n_val: int = 400, n_test: int = 600,
                               seed: int = 200):
    """Realistic stream: 60 steps full-amp U[-1,1] pre-cue distractors -> cue a -> D wait (sigma=0.20) -> cue b."""
    rng = np.random.RandomState(seed + delay)
    N_tot = n_train + n_val + n_test
    T = L_PRE + CUE_LEN + delay + CUE_LEN + 2
    u = rng.normal(0.0, SIGMA_BG, size=(N_tot, T)).astype(np.float32)
    # Full-amplitude irrelevant past history before cue `a`
    u[:, :L_PRE] = rng.uniform(-1.0, 1.0, size=(N_tot, L_PRE)).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    u[:, L_PRE:L_PRE + CUE_LEN] += a[:, None]
    u[:, L_PRE + CUE_LEN + delay:L_PRE + CUE_LEN + delay + CUE_LEN] += b[:, None]

    target = (np.sqrt(3.0) * a * b if is_nl else a).astype(np.float32)
    y = np.broadcast_to(target[None, :], (n_models, N_tot)).copy()

    u_t = torch.from_numpy(u.T[:, :, None]).to(device)
    y_t = torch.from_numpy(y).to(device)
    i1 = n_train
    i2 = n_train + n_val
    return (
        u_t[:, :i1], y_t[:, :i1],
        u_t[:, i1:i2], y_t[:, i1:i2],
        u_t[:, i2:], y_t[:, i2:],
    )


def run_realistic(is_nl: bool, device: torch.device):
    os.makedirs(OUT_BASE, exist_ok=True)
    npz_path = NL_NPZ if is_nl else LIN_NPZ
    tag = "RealNL" if is_nl else "RealLin"
    n_l, n_d = len(LAMS), len(DELAYS)
    grid = np.full((n_l, n_d), np.nan, dtype=np.float32)
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        if d["grid"].shape == grid.shape:
            grid = d["grid"].copy()

    t0 = time.time()
    print(f"[{tag}] {n_d} delays x {n_l} lams (L_pre={L_PRE}, sigma_bg={SIGMA_BG}) on {device}", flush=True)
    for j, delay in enumerate(DELAYS):
        if np.all(np.isfinite(grid[:, j])):
            continue
        td = time.time()
        u_tr, y_tr, u_va, y_va, u_te, y_te = make_realistic_dataset_gpu(int(delay), is_nl, n_l, device)
        grid[:, j] = train_batched_safe(
            u_tr, y_tr, u_va, y_va, u_te, y_te,
            LAMS.tolist(), device, seed=242 + int(delay),
        )
        np.savez(npz_path, delays=DELAYS, lams=LAMS, grid=grid, omega_het=OMEGA_HET,
                 l_pre=L_PRE, sigma_bg=SIGMA_BG)
        best_i = int(np.nanargmax(grid[:, j]))
        print(f"[{tag}] {j+1:2d}/{n_d} D={delay:4d} ({time.time()-td:.1f}s, elapsed {(time.time()-t0)/60:.1f}m) "
              f"peak={grid[best_i, j]:5.1f}% at lam*={LAMS[best_i]:+.2f} | "
              f"damp(-0.30)={grid[np.argmin(np.abs(LAMS+0.30)), j]:5.1f}% | "
              f"sup(+0.15)={grid[np.argmin(np.abs(LAMS-0.15)), j]:5.1f}%", flush=True)


def plot_realistic():
    paper_rc()
    cmap, _ = make_task_cmap("mg")
    if not (os.path.exists(LIN_NPZ) and os.path.exists(NL_NPZ)):
        print("[Task11] Waiting for both real_lin and real_nl npz files.", flush=True)
        return

    d_lin = np.load(LIN_NPZ)
    d_nl = np.load(NL_NPZ)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.7), sharey=True, constrained_layout=True)
    for ax, d, title, coeff in [
        (ax1, d_lin, r"(a) Realistic Stream: Linear ($y = a$)", 6.5),
        (ax2, d_nl, r"(b) Realistic Stream: Nonlinear ($y = \sqrt{3}\,ab$)", 3.2),
    ]:
        x_e = _log_edges(d["delays"])
        y_e = _param_grid_edges(d["lams"])
        im = ax.pcolormesh(x_e, y_e, beyond_ipc_r2_map(d["grid"]), cmap=cmap, vmin=0.0, vmax=1.0, shading="flat")
        ax.axhline(0.0, color="white", lw=1.4, zorder=4)
        # Overlay smooth optimal lambda*(D) ridge (within-2pp-of-peak centroid + Gaussian smooth along log D)
        lams = d["lams"]
        g = d["grid"]
        raw_opt = np.full(len(d["delays"]), np.nan, dtype=np.float64)
        for j in range(len(d["delays"])):
            col = g[:, j]
            if not np.any(np.isfinite(col)):
                continue
            pk = float(np.nanmax(col))
            if pk < 30.0:
                continue
            # Tight 0.3 pp band avoids pulling the centroid upward onto the asymmetric flat supercritical plateau
            w = np.clip(col - (pk - 0.3), 0.0, None)
            w = np.where(np.isfinite(w), w, 0.0)
            if w.sum() > 0:
                raw_opt[j] = float(np.sum(w * lams) / np.sum(w))
        ok = np.isfinite(raw_opt)
        if np.any(ok):
            # 1D Gaussian smoothing over index (sigma=2.0 bins) for a clean non-jumpy ridge
            idx_ok = np.where(ok)[0]
            vals = raw_opt[ok]
            smooth_opt = np.empty_like(vals)
            for k in range(len(vals)):
                kern = np.exp(-0.5 * ((np.arange(len(vals)) - k) / 2.0) ** 2)
                smooth_opt[k] = float(np.sum(kern * vals) / np.sum(kern))
            ax.plot(d["delays"][idx_ok], smooth_opt, "-", color="cyan", lw=2.2, alpha=0.95,
                    label=r"Optimal ridge $\bar{\lambda}^*(D)$", zorder=6)
        ax.set_xscale("log")
        ax.set_xlim(x_e[0], x_e[-1])
        ax.set_ylim(y_e[0], y_e[-1])
        ax.set_xlabel(r"Task delay $D$ (steps)")
        ax.set_title(title, fontsize=12.5)
        ax.legend(loc="lower right", frameon=True, facecolor="black", framealpha=0.80,
                  edgecolor="white", labelcolor="white", fontsize=8.5)
    ax1.set_ylabel(r"Bifurcation parameter $\lambda$")
    cbar = fig.colorbar(im, ax=[ax1, ax2], pad=0.02, fraction=0.03)
    cbar.set_ticks(beyond_ipc_r2_map(BEYOND_IPC_R2_TICK_VALS))
    cbar.set_ticklabels(BEYOND_IPC_R2_TICK_LABELS)
    cbar.set_label(r"SL ($N=50$, het. $\omega_i$) Test $R^2$ (%)")
    save_prx_figure(fig, FIG23_PNG)
    plt.close(fig)
    print(f"[Task11] Saved {FIG23_PNG}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["real_lin", "real_nl", "plot"], required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "real_lin":
        run_realistic(False, device)
    elif args.mode == "real_nl":
        run_realistic(True, device)
    elif args.mode == "plot":
        plot_realistic()


if __name__ == "__main__":
    main()
