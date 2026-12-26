"""Phase 3 / Task 14 — Hypothesis 12: Isochrony (gamma_imag != 0) & Phase-Diffusion (tau_diff) Ablation.

Directly tests the two supercritical failure mechanisms in our three-tier timescale theory:
  1. Panel (a) — Isochrony / Frequency-Shear Ablation:
     Sweeps gamma_imag in [-0.30, +0.30] (25 values) x 24 log-spaced delays D in [10, 1000]
     at lam = +0.15 (heterogeneous omega_i, L_pre = 60, sigma_bg = 0.20, Linear y = a).
     Tests Proposition 3: nonzero shear leaks radial perturbations permanently into phase
     drift via d(theta)/dr ~ -(gamma_imag / (gamma_real * r*))(1 - e^{-2*lam*Delta}),
     creating a sharp performance peak centered at isochrony gamma_imag = 0.

  2. Panel (b) — Noise-Driven Phase-Diffusion Wall (tau_diff ~ 1 / sigma_bg^2):
     Sweeps 25 log-spaced background noise levels sigma_bg in [0.02, 1.00] x 24 delays
     D in [10, 1000] at lam = +0.15, gamma_imag = 0.
     Tests the exact diffusive scaling law D_max ~ 1 / sigma_bg^2 (slope -1/2 on log-log
     plot of sigma_bg vs D), directly revealing the East phase-diffusion black wall!

  3. Panel (c) — 3-Seed Direct Regime Comparison vs Delay D (at sigma_bg = 0.25):
     Compares damped (lam=-0.15, gamma_i=0), sheared supercritical (lam=+0.15, gamma_i=0.15),
     and isochronous supercritical (lam=+0.15, gamma_i=0) across D in [10, 1000].

Output: results/prx_revision/figures_png/26_isochrony_and_phase_diffusion.png
"""
import argparse
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import paper_rc, save_prx_figure
from analysis.prx_revision.phase3_task8_highres_gpu import (
    ALPHA,
    GAMMA_REAL,
    N_NODES,
    _log_edges,
    unique_log_delays,
)
from analysis.prx_revision.phase3_task9_het_and_longD import OMEGA_HET
from experiments.grid_search.lga_heatmaps import _param_grid_edges, make_task_cmap

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
OUT_BASE = os.path.join(REV_ROOT, "task14_isochrony_diffusion")
ISO_NPZ = os.path.join(OUT_BASE, "isochrony_and_diffusion.npz")
FIG26_PNG = os.path.join(REV_ROOT, "figures_png", "26_isochrony_and_phase_diffusion.png")

L_PRE = 60
CUE_LEN = 10
LAM_SUP = +0.15

DELAYS = unique_log_delays(10, 1000, 24)
GAMMA_IMAGS = np.linspace(-0.30, 0.30, 25, dtype=np.float32)
SIGMA_BGS = np.geomspace(0.02, 1.00, 25).astype(np.float32)
SEEDS = [42, 43, 44]


def _rk4_step_shear(zr, zi, i2h_t, w_rr, w_ir, b_rec, lam, gamma_imag, omega_vec, gain_rec: float):
    """RK4 step with per-model gamma_imag (cubic frequency shear)."""
    def rhs(xr, xi):
        rec = torch.bmm(xr, w_rr) + torch.bmm(xi, w_ir) + b_rec
        f = ALPHA * torch.tanh(i2h_t + gain_rec * rec)
        r2 = xr * xr + xi * xi
        dr = lam * xr - omega_vec * xi + f + (GAMMA_REAL * xr - gamma_imag * xi) * r2
        di = lam * xi + omega_vec * xr + (GAMMA_REAL * xi + gamma_imag * xr) * r2
        return dr, di

    k1r, k1i = rhs(zr, zi)
    k2r, k2i = rhs(zr + 0.5 * k1r, zi + 0.5 * k1i)
    k3r, k3i = rhs(zr + 0.5 * k2r, zi + 0.5 * k2i)
    k4r, k4i = rhs(zr + k3r, zi + k3i)
    return (
        zr + (1.0 / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r),
        zi + (1.0 / 6.0) * (k1i + 2.0 * k2i + 2.0 * k3i + k4i),
    )


try:
    _rk4_shear_compiled = torch.compile(_rk4_step_shear, dynamic=True)
except Exception:
    _rk4_shear_compiled = _rk4_step_shear


class BatchedSLONShear(nn.Module):
    """Batched SLON supporting per-model lam (M,1,1) and per-model gamma_imag (M,1,1)."""

    def __init__(self, lam_vec: torch.Tensor, gi_vec: torch.Tensor, omega_vec: torch.Tensor, num_nodes: int = N_NODES):
        super().__init__()
        M = lam_vec.numel()
        self.M = M
        self.N = num_nodes
        self.gain_rec = 1.0 / math.sqrt(num_nodes)
        self.register_buffer("lam", lam_vec.view(M, 1, 1).float())
        self.register_buffer("gamma_imag", gi_vec.view(M, 1, 1).float())
        self.register_buffer("omega", omega_vec.view(1, 1, num_nodes).float())

        b_in_bound = 1.0
        b_rec_bound = 1.0 / math.sqrt(2 * num_nodes)
        self.w_in = nn.Parameter(torch.empty(M, 1, num_nodes).uniform_(-b_in_bound, b_in_bound))
        self.b_in = nn.Parameter(torch.empty(M, 1, num_nodes).uniform_(-b_in_bound, b_in_bound))
        self.w_rr = nn.Parameter(torch.empty(M, num_nodes, num_nodes).uniform_(-b_rec_bound, b_rec_bound))
        self.w_ir = nn.Parameter(torch.empty(M, num_nodes, num_nodes).uniform_(-b_rec_bound, b_rec_bound))
        self.b_rec = nn.Parameter(torch.empty(M, 1, num_nodes).uniform_(-b_rec_bound, b_rec_bound))
        self.w_out_r = nn.Parameter(torch.empty(M, num_nodes, 1).uniform_(-b_rec_bound, b_rec_bound))
        self.w_out_i = nn.Parameter(torch.empty(M, num_nodes, 1).uniform_(-b_rec_bound, b_rec_bound))
        self.b_out = nn.Parameter(torch.empty(M, 1, 1).uniform_(-b_rec_bound, b_rec_bound))

    def _run_chunk(self, zr, zi, i2h_chunk, w_rr, w_ir, b_rec):
        for k in range(i2h_chunk.shape[0]):
            zr, zi = _rk4_shear_compiled(
                zr, zi, i2h_chunk[k], w_rr, w_ir, b_rec, self.lam, self.gamma_imag, self.omega, self.gain_rec,
            )
        return zr, zi

    def forward(self, u_seq: torch.Tensor, ckpt_chunk: int = 0) -> torch.Tensor:
        # u_seq: (T, M, B, 1) OR (T, 1, B, 1)
        T, _, B, _ = u_seq.shape
        zr = torch.zeros(self.M, B, self.N, device=u_seq.device, dtype=u_seq.dtype)
        zi = torch.zeros(self.M, B, self.N, device=u_seq.device, dtype=u_seq.dtype)
        i2h = u_seq * self.w_in.unsqueeze(0) + self.b_in.unsqueeze(0)  # (T, M, B, N)
        if ckpt_chunk > 0 and self.training:
            for t0 in range(0, T, ckpt_chunk):
                t1 = min(T, t0 + ckpt_chunk)
                zr, zi = checkpoint(
                    self._run_chunk, zr, zi, i2h[t0:t1], self.w_rr, self.w_ir, self.b_rec,
                    use_reentrant=False,
                )
        else:
            for t in range(T):
                zr, zi = _rk4_shear_compiled(
                    zr, zi, i2h[t], self.w_rr, self.w_ir, self.b_rec, self.lam, self.gamma_imag, self.omega, self.gain_rec,
                )
        out = torch.bmm(zr, self.w_out_r) + torch.bmm(zi, self.w_out_i) + self.b_out
        return out.squeeze(-1)


def make_stream_dataset_multi_sigma(delay: int, sigma_list: list, device: torch.device,
                                    n_train: int = 1600, n_val: int = 400, n_test: int = 600, seed: int = 800):
    """Builds per-model noise streams u: (T, M, N_tot, 1) with shared cue `a` and per-model sigma_bg."""
    rng = np.random.RandomState(seed + delay)
    N_tot = n_train + n_val + n_test
    T = L_PRE + CUE_LEN + delay + CUE_LEN + 2
    base_noise = rng.normal(0.0, 1.0, size=(N_tot, T)).astype(np.float32)
    pre_dist = rng.uniform(-1.0, 1.0, size=(N_tot, L_PRE)).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)

    M = len(sigma_list)
    u_all = np.empty((M, N_tot, T), dtype=np.float32)
    for m, sig in enumerate(sigma_list):
        u = base_noise * float(sig)
        u[:, :L_PRE] = pre_dist
        u[:, L_PRE:L_PRE + CUE_LEN] += a[:, None]
        u[:, L_PRE + CUE_LEN + delay:L_PRE + CUE_LEN + delay + CUE_LEN] += b[:, None]
        u_all[m] = u

    # Transpose to (T, M, N_tot, 1)
    u_t = torch.from_numpy(np.transpose(u_all, (2, 0, 1))[:, :, :, None]).to(device)
    y_t = torch.from_numpy(np.broadcast_to(a[None, :], (M, N_tot)).copy()).to(device)
    i1, i2 = n_train, n_train + n_val
    return u_t[:, :, :i1], y_t[:, :i1], u_t[:, :, i1:i2], y_t[:, i1:i2], u_t[:, :, i2:], y_t[:, i2:]


def train_shear_batch(u_tr, y_tr, u_va, y_va, u_te, y_te, lam_list: list, gi_list: list,
                      device: torch.device, epochs: int = 25, batch_size: int = 128, lr: float = 1e-2, seed: int = 42):
    M = len(lam_list)
    torch.manual_seed(seed)
    T, _, n_train, _ = u_tr.shape
    ckpt_chunk = 80 if T > 180 else 0

    om = torch.tensor(OMEGA_HET, device=device)
    model = BatchedSLONShear(
        torch.tensor(lam_list, device=device),
        torch.tensor(gi_list, device=device),
        om, num_nodes=N_NODES,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    va_ss_tot = ((y_va - y_va.mean(dim=1, keepdim=True)) ** 2).sum(dim=1).clamp(min=1e-12)
    te_ss_tot = ((y_te - y_te.mean(dim=1, keepdim=True)) ** 2).sum(dim=1).clamp(min=1e-12)
    best_val = torch.full((M,), -1e9, device=device)
    best_test = torch.zeros((M,), device=device)

    for ep in range(epochs):
        cur_lr = lr * max(0.0, 1.0 - ep / float(epochs))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        model.train()
        perm = torch.randperm(n_train, device=device)
        for s in range(0, n_train, batch_size):
            idx = perm[s:s + batch_size]
            ub = u_tr[:, :, idx]
            yb = y_tr[:, idx]
            optimizer.zero_grad(set_to_none=True)
            pred = model(ub, ckpt_chunk=ckpt_chunk)
            per_m_loss = ((pred - yb) ** 2).mean(dim=1)
            safe_loss = torch.where(torch.isfinite(per_m_loss), per_m_loss, torch.zeros_like(per_m_loss))
            loss = safe_loss.sum()
            if torch.isfinite(loss) and loss.item() > 0.0:
                loss.backward()
                for p in model.parameters():
                    if p.grad is not None:
                        torch.nan_to_num_(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                        p.grad.clamp_(-1.0, 1.0)
                optimizer.step()

        model.eval()
        with torch.no_grad():
            vp = model(u_va, ckpt_chunk=0)
            vp_ok = torch.isfinite(vp).all(dim=1)
            va_r2 = torch.where(vp_ok, 100.0 * (1.0 - ((vp - y_va) ** 2).sum(dim=1) / va_ss_tot),
                                torch.full((M,), -1e9, device=device))
            tp = model(u_te, ckpt_chunk=0)
            tp_ok = torch.isfinite(tp).all(dim=1)
            te_r2 = torch.where(tp_ok, (100.0 * (1.0 - ((tp - y_te) ** 2).sum(dim=1) / te_ss_tot)).clamp(min=0.0, max=100.0),
                                torch.zeros((M,), device=device))
            improved = va_r2 > best_val
            best_val = torch.where(improved, va_r2, best_val)
            best_test = torch.where(improved, te_r2, best_test)

    return best_test.detach().cpu().numpy()


def run_all(device: torch.device):
    os.makedirs(OUT_BASE, exist_ok=True)
    n_g, n_s, n_d = len(GAMMA_IMAGS), len(SIGMA_BGS), len(DELAYS)
    grid_iso = np.full((n_g, n_d), np.nan, dtype=np.float32)
    grid_diff = np.full((n_s, n_d), np.nan, dtype=np.float32)
    # Panel (c): 3 regimes x 3 seeds x n_d delays at sigma_bg = 0.25
    # Regimes: [0] damped (lam=-0.15, gi=0), [1] sheared (lam=+0.15, gi=0.15), [2] isochronous (lam=+0.15, gi=0)
    curves_3 = np.full((3, len(SEEDS), n_d), np.nan, dtype=np.float32)

    if os.path.exists(ISO_NPZ):
        prev = np.load(ISO_NPZ)
        if prev["grid_iso"].shape == grid_iso.shape:
            grid_iso = prev["grid_iso"].copy()
            grid_diff = prev["grid_diff"].copy()
            curves_3 = prev["curves_3"].copy()

    # Combine all 25 (iso) + 25 (diff) + 9 (3 regimes x 3 seeds) = 59 models in ONE batched pass per delay!
    lam_all = (
        [LAM_SUP] * n_g
        + [LAM_SUP] * n_s
        + [-0.15, LAM_SUP, LAM_SUP] * len(SEEDS)
    )
    gi_all = (
        GAMMA_IMAGS.tolist()
        + [0.0] * n_s
        + [0.0, 0.15, 0.0] * len(SEEDS)
    )
    sig_all = (
        [0.20] * n_g
        + SIGMA_BGS.tolist()
        + [0.25] * (3 * len(SEEDS))
    )

    t0 = time.time()
    print(f"[Task14] Running Isochrony (25) + Phase-Diffusion (25) + 3-Regime Curves (9) = 59 models/delay x {n_d} delays", flush=True)
    for j, delay in enumerate(DELAYS):
        if np.all(np.isfinite(grid_iso[:, j])) and np.all(np.isfinite(grid_diff[:, j])):
            continue
        td = time.time()
        ds = make_stream_dataset_multi_sigma(int(delay), sig_all, device, seed=800)
        res = train_shear_batch(*ds, lam_all, gi_all, device, seed=42 + int(delay))
        grid_iso[:, j] = res[:n_g]
        grid_diff[:, j] = res[n_g:n_g + n_s]
        c_flat = res[n_g + n_s:].reshape(len(SEEDS), 3)  # (3 seeds, 3 regimes)
        curves_3[:, :, j] = c_flat.T
        np.savez(ISO_NPZ, delays=DELAYS, gamma_imags=GAMMA_IMAGS, sigma_bgs=SIGMA_BGS,
                 grid_iso=grid_iso, grid_diff=grid_diff, curves_3=curves_3)
        print(f"[Task14] {j+1:2d}/{n_d} D={delay:4d} ({time.time()-td:.1f}s, elapsed {(time.time()-t0)/60:.1f}m) | "
              f"Iso(gi=0):{grid_iso[n_g//2,j]:5.1f}% Shear(gi=.20):{grid_iso[np.argmin(np.abs(GAMMA_IMAGS-0.20)),j]:5.1f}% | "
              f"Diff(sig=.05):{grid_diff[np.argmin(np.abs(SIGMA_BGS-0.05)),j]:5.1f}% (sig=.50):{grid_diff[np.argmin(np.abs(SIGMA_BGS-0.50)),j]:5.1f}%",
              flush=True)


def plot_iso_diff():
    paper_rc()
    cmap, _ = make_task_cmap("mg")
    d = np.load(ISO_NPZ)
    delays = d["delays"]
    gis = d["gamma_imags"]
    sigs = d["sigma_bgs"]
    g_iso = d["grid_iso"]
    g_diff = d["grid_diff"]
    c3 = d["curves_3"]

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), constrained_layout=True)
    x_e = _log_edges(delays)

    # (a) Isochrony ablation (focused [70%, 99.5%] colorbar so the gamma_i=0 peak pops cleanly)
    ax = axes[0]
    y_e1 = _param_grid_edges(gis)
    im1 = ax.pcolormesh(x_e, y_e1, g_iso, cmap=cmap, vmin=70.0, vmax=99.5, shading="flat")
    ax.axhline(0.0, color="white", ls="--", lw=1.4, label=r"Isochronous ($\gamma_i = 0$)")
    ax.set_xscale("log")
    ax.set_xlabel(r"Task delay $D$ (steps)")
    ax.set_ylabel(r"Cubic frequency shear $\gamma_{\mathrm{imag}}$")
    ax.set_title(r"(a) Isochrony Ablation ($\lambda=+0.15$)", fontsize=12)
    ax.legend(loc="lower right", frameon=True, facecolor="black", framealpha=0.80,
              edgecolor="white", labelcolor="white", fontsize=8.5)

    # (b) Phase-diffusion horizon (log-log)
    ax = axes[1]
    y_e2 = _log_edges(sigs)
    im2 = ax.pcolormesh(x_e, y_e2, g_diff, cmap=cmap, vmin=70.0, vmax=99.5, shading="flat")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(x_e[0], x_e[-1])
    ax.set_ylim(y_e2[0], y_e2[-1])
    ax.set_xlabel(r"Task delay $D$ (steps)")
    ax.set_ylabel(r"Background stream noise $\sigma_{\mathrm{bg}}$")
    ax.set_title(r"(b) Phase-Diffusion Roll-off ($\lambda=+0.15, \gamma_i=0$)", fontsize=12)
    cbar = fig.colorbar(im2, ax=axes[:2], pad=0.02, fraction=0.03)
    cbar.set_label(r"Test $R^2$ (%) [70–99.5%]")

    # (c) Direct 3-regime curves vs D
    ax = axes[2]
    specs = [
        (0, "#1f77b4", "s-", r"Subcritical damped ($\lambda=-0.15$)"),
        (1, "#ff7f0e", "^--", r"Supercritical sheared ($\lambda=+0.15, \gamma_i=0.15$)"),
        (2, "#d62728", "o-", r"Supercritical isochronous ($\lambda=+0.15, \gamma_i=0$)"),
    ]
    for idx, col, fmt, lbl in specs:
        m_c = np.nanmean(c3[idx], axis=0)
        s_c = np.nanstd(c3[idx], axis=0)
        ax.plot(delays, m_c, fmt, color=col, lw=2.0, ms=4.5, label=lbl)
        ax.fill_between(delays, np.clip(m_c - s_c, 0, 100), np.clip(m_c + s_c, 0, 100), color=col, alpha=0.18)
    ax.set_xscale("log")
    ax.set_ylim(-2, 103)
    ax.set_xlabel(r"Task delay $D$ (steps)")
    ax.set_ylabel(r"Test $R^2$ (%) at $\sigma_{\mathrm{bg}}=0.25$")
    ax.set_title(r"(c) Three-Regime Memory Retention", fontsize=12)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor="white", framealpha=1.0)

    save_prx_figure(fig, FIG26_PNG)
    plt.close(fig)
    print(f"[Task14] Saved {FIG26_PNG}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["run", "plot"], default="run")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "run":
        run_all(device)
        plot_iso_diff()
    else:
        plot_iso_diff()


if __name__ == "__main__":
    main()
