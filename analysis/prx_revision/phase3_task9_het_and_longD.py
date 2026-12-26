"""Phase 3 / Task 9 — Heterogeneous-omega Test + Long-Delay Extension (D up to 1200).

Tests two analytical predictions from Figure 16(b):
  1. Heterogeneous frequencies omega_i ~ linspace(0.05, 0.50, N=50) wash out the
     supercritical PRC phase-interference tongues while preserving the exact
     lambda = -3.2/D fading bound and radial clamping funnel.
  2. Extending D out to 1200 tests the ultra-long-horizon crossover from exact
     criticality (lambda = 0, algebraic decay ~ t^{-1/2}) to weakly supercritical
     limit cycles (lambda -> 0^+).

Modes:
  --mode het_main  : 100x100 heterogeneous-omega Nonlinear grid for D in [8, 320]
  --mode long_hom  : 20 log-spaced long delays D in [340, 1200] x 100 lambdas (homogeneous omega)
  --mode long_het  : 20 log-spaced long delays D in [340, 1200] x 100 lambdas (heterogeneous omega)
  --mode plot      : Render comparison figures 18_het_vs_hom_phase_transition.png
                     and 19_long_delay_nonlinear_extension.png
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

from analysis.prx_revision._plot_style import (
    BEYOND_IPC_R2_TICK_LABELS,
    BEYOND_IPC_R2_TICK_VALS,
    PALETTE,
    beyond_ipc_r2_map,
    paper_rc,
    save_prx_figure,
)
from analysis.prx_revision.phase3_task8_highres_gpu import (
    ALPHA,
    CACHE_NPZ as T8_NPZ,
    G1_DELAYS,
    G1_LAMS,
    GAMMA_REAL,
    N_NODES,
    OMEGA,
    _log_edges,
    make_dataset_gpu,
    unique_log_delays,
)
from experiments.grid_search.lga_heatmaps import _param_grid_edges, make_task_cmap

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
OUT_BASE = os.path.join(REV_ROOT, "task9_het_longD")
HET_MAIN_NPZ = os.path.join(OUT_BASE, "het_main_100x100.npz")
LONG_HOM_NPZ = os.path.join(OUT_BASE, "long_hom_ext.npz")
LONG_HET_NPZ = os.path.join(OUT_BASE, "long_het_ext.npz")
FIG18_PNG = os.path.join(REV_ROOT, "figures_png", "18_het_vs_hom_phase_transition.png")
FIG19_PNG = os.path.join(REV_ROOT, "figures_png", "19_long_delay_nonlinear_extension.png")

LONG_DELAYS = unique_log_delays(340, 1200, 20)
OMEGA_HET = np.linspace(0.05, 0.50, N_NODES, dtype=np.float32)


def _rk4_step_vec(zr, zi, i2h_t, w_rr, w_ir, b_rec, lam, omega_vec, gain_rec: float):
    def rhs(xr, xi):
        rec = torch.bmm(xr, w_rr) + torch.bmm(xi, w_ir) + b_rec
        f = ALPHA * torch.tanh(i2h_t + gain_rec * rec)
        r2 = xr * xr + xi * xi
        dr = lam * xr - omega_vec * xi + f + GAMMA_REAL * xr * r2
        di = lam * xi + omega_vec * xr + GAMMA_REAL * xi * r2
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
    _rk4_step_compiled = torch.compile(_rk4_step_vec, dynamic=True)
except Exception:
    _rk4_step_compiled = _rk4_step_vec


class BatchedSLONFlex(nn.Module):
    """Batched SLON supporting per-node omega_vec and optional time-chunk gradient checkpointing."""

    def __init__(self, lam_vec: torch.Tensor, omega_vec: torch.Tensor, num_nodes: int = N_NODES):
        super().__init__()
        M = lam_vec.numel()
        self.M = M
        self.N = num_nodes
        self.gain_rec = 1.0 / math.sqrt(num_nodes)
        self.register_buffer("lam", lam_vec.view(M, 1, 1).float())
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
            zr, zi = _rk4_step_compiled(
                zr, zi, i2h_chunk[k], w_rr, w_ir, b_rec, self.lam, self.omega, self.gain_rec,
            )
        return zr, zi

    def forward(self, u_seq: torch.Tensor, ckpt_chunk: int = 0) -> torch.Tensor:
        T, B, _ = u_seq.shape
        zr = torch.zeros(self.M, B, self.N, device=u_seq.device, dtype=u_seq.dtype)
        zi = torch.zeros(self.M, B, self.N, device=u_seq.device, dtype=u_seq.dtype)
        i2h = u_seq.unsqueeze(1) * self.w_in.unsqueeze(0) + self.b_in.unsqueeze(0)
        if ckpt_chunk > 0 and self.training:
            for t0 in range(0, T, ckpt_chunk):
                t1 = min(T, t0 + ckpt_chunk)
                zr, zi = checkpoint(
                    self._run_chunk, zr, zi, i2h[t0:t1], self.w_rr, self.w_ir, self.b_rec,
                    use_reentrant=False,
                )
        else:
            for t in range(T):
                zr, zi = _rk4_step_compiled(
                    zr, zi, i2h[t], self.w_rr, self.w_ir, self.b_rec, self.lam, self.omega, self.gain_rec,
                )
        out = torch.bmm(zr, self.w_out_r) + torch.bmm(zi, self.w_out_i) + self.b_out
        return out.squeeze(-1)


def train_nl_column(delay: int, lam_list: list, heterogeneous: bool, device: torch.device,
                    epochs: int = 25, batch_size: int = 128, lr: float = 1e-2) -> np.ndarray:
    M = len(lam_list)
    torch.manual_seed(42 + delay)
    u_tr, y_tr, u_va, y_va, u_te, y_te = make_dataset_gpu(delay, [1.0] * M, device)
    n_train = u_tr.shape[1]
    T = u_tr.shape[0]
    ckpt_chunk = 60 if T > 180 else 0

    om = torch.tensor(OMEGA_HET if heterogeneous else np.full(N_NODES, OMEGA, dtype=np.float32), device=device)
    model = BatchedSLONFlex(torch.tensor(lam_list, device=device), om, num_nodes=N_NODES).to(device)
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
            idx = perm[s : s + batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model(u_tr[:, idx], ckpt_chunk=ckpt_chunk)
            per_m_mse = ((pred - y_tr[:, idx]) ** 2).mean(dim=1)
            finite = torch.isfinite(per_m_mse)
            loss = torch.where(finite, per_m_mse, torch.zeros_like(per_m_mse)).sum()
            loss.backward()
            with torch.no_grad():
                sq_norms = torch.zeros(M, device=device)
                for p in model.parameters():
                    if p.grad is not None:
                        g = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                        p.grad.copy_(g)
                        sq_norms += g.view(M, -1).pow(2).sum(dim=1)
                norms = sq_norms.sqrt().clamp(min=1e-12)
                scale = (1.0 / norms).clamp(max=1.0)
                for p in model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(scale.view(M, *([1] * (p.ndim - 1))))
            optimizer.step()

        with torch.no_grad():
            model.eval()
            va_pred = model(u_va, ckpt_chunk=0)
            va_r2 = 100.0 * (1.0 - ((va_pred - y_va) ** 2).sum(dim=1) / va_ss_tot)
            va_r2 = torch.where(torch.isfinite(va_r2), va_r2, torch.full_like(va_r2, -1e9))
            improved = va_r2 > best_val
            if improved.any():
                te_pred = model(u_te, ckpt_chunk=0)
                te_r2 = 100.0 * (1.0 - ((te_pred - y_te) ** 2).sum(dim=1) / te_ss_tot)
                te_r2 = torch.where(torch.isfinite(te_r2), te_r2.clamp(min=0.0, max=100.0), torch.zeros_like(te_r2))
                best_val = torch.where(improved, va_r2, best_val)
                best_test = torch.where(improved, te_r2, best_test)

    return best_test.detach().cpu().numpy()


def run_sweep(delays, npz_path, heterogeneous: bool, tag: str, save_every: int = 5):
    os.makedirs(OUT_BASE, exist_ok=True)
    n_lam = len(G1_LAMS)
    if os.path.isfile(npz_path):
        grid = np.load(npz_path)["grid"].copy()
    else:
        grid = np.full((n_lam, len(delays)), np.nan, dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"[{tag}] Running on {device} ({len(delays)} delays x {n_lam} lams, het={heterogeneous})", flush=True)
    t_start = time.perf_counter()

    for j, D in enumerate(delays):
        t0 = time.perf_counter()
        if not np.all(np.isfinite(grid[:, j])):
            if D > 200:
                grid[:50, j] = train_nl_column(D, G1_LAMS[:50], heterogeneous, device)
                torch.cuda.empty_cache()
                grid[50:, j] = train_nl_column(D, G1_LAMS[50:], heterogeneous, device)
            else:
                grid[:, j] = train_nl_column(D, G1_LAMS, heterogeneous, device)
            torch.cuda.empty_cache()
        if (j + 1) % save_every == 0 or j == len(delays) - 1:
            np.savez_compressed(npz_path, grid=grid, delays=delays, lams=G1_LAMS, heterogeneous=heterogeneous)
            print(f"[{tag}] {j + 1:3d}/{len(delays)} D={D:4d} ({time.perf_counter()-t0:.1f}s, elapsed {(time.perf_counter()-t_start)/60:.1f}m)", flush=True)


def plot_all():
    rc = paper_rc(**{
        "font.size": 20,
        "axes.titlesize": 22,
        "axes.labelsize": 22,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 15,
        "axes.grid": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
    })
    cmap_mg, norm_mg = make_task_cmap("mg", vmax=100.0)
    y_edges = _param_grid_edges(G1_LAMS)

    # Load homogeneous main (100x100) from Task 8
    hom_main = np.load(T8_NPZ)["g1_nl"] if os.path.isfile(T8_NPZ) else None
    het_main = np.load(HET_MAIN_NPZ)["grid"] if os.path.isfile(HET_MAIN_NPZ) else None
    long_hom = np.load(LONG_HOM_NPZ)["grid"] if os.path.isfile(LONG_HOM_NPZ) else None
    long_het = np.load(LONG_HET_NPZ)["grid"] if os.path.isfile(LONG_HET_NPZ) else None

    # ---- Figure 18: Homogeneous vs Heterogeneous (D in [8, 320], 100x100) ----
    if hom_main is not None and het_main is not None:
        x_edges = _log_edges(G1_DELAYS)
        tau_dense = np.logspace(np.log10(x_edges[0]), np.log10(x_edges[-1]), 400)
        with plt.rc_context(rc):
            fig, axes = plt.subplots(1, 2, figsize=(17.6, 6.8), sharey=True, constrained_layout=True)
            fig.set_constrained_layout_pads(w_pad=0.12, h_pad=0.12, wspace=0.05)
            last_im = None
            for idx, (grid, title) in enumerate((
                (hom_main, r"(a) Homogeneous $\omega \equiv 2\pi/28$ (PRC Tongues)"),
                (het_main, r"(b) Heterogeneous $\omega_i \in [0.05, 0.50]$"),
            )):
                ax = axes[idx]
                last_im = ax.pcolormesh(x_edges, y_edges, np.ma.masked_invalid(beyond_ipc_r2_map(grid)),
                                        cmap=cmap_mg, vmin=0.0, vmax=1.0, shading="flat")
                ax.axhline(0.0, color="white", ls="-", lw=2.0, alpha=0.95)
                ax.set_xscale("log")
                ax.set_xlim(x_edges[0], x_edges[-1])
                ax.set_ylim(y_edges[0], y_edges[-1])
                ax.set_xticks([10, 20, 50, 100, 200, 300])
                ax.set_xticklabels(["10", "20", "50", "100", "200", "300"])
                ax.set_yticks([-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
                ax.set_xlabel(r"Task delay $D$ (steps)")
                if idx == 0:
                    ax.set_ylabel(r"Bifurcation parameter $\lambda$")
                ax.set_title(title, loc="left", pad=10)
            cbar = fig.colorbar(last_im, ax=axes, fraction=0.028, pad=0.018)
            cbar.set_label(r"SL ($N=50$) Nonlinear Test $R^2$ (%)", fontsize=20)
            cbar.set_ticks(beyond_ipc_r2_map(BEYOND_IPC_R2_TICK_VALS))
            cbar.set_ticklabels(BEYOND_IPC_R2_TICK_LABELS)
            cbar.ax.tick_params(labelsize=17)
            save_prx_figure(fig, os.path.join(OUT_BASE, "het_vs_hom_phase_transition.png"), FIG18_PNG)
            print(f"[Task9] Saved {FIG18_PNG}", flush=True)

    # ---- Figure 19: Full Extended Range D in [8, 1200] (Homogeneous & Heterogeneous) ----
    all_delays = G1_DELAYS + LONG_DELAYS
    x_edges_ext = _log_edges(all_delays)
    tau_ext = np.logspace(np.log10(x_edges_ext[0]), np.log10(x_edges_ext[-1]), 500)
    panels = []
    if hom_main is not None and long_hom is not None:
        panels.append((np.concatenate([hom_main, long_hom], axis=1), r"(a) Homogeneous $\omega$ ($D = 8\text{–}1200$)"))
    if het_main is not None and long_het is not None:
        panels.append((np.concatenate([het_main, long_het], axis=1), r"(b) Heterogeneous $\omega_i$ ($D = 8\text{–}1200$)"))
    if panels:
        with plt.rc_context(rc):
            fig, axes = plt.subplots(1, len(panels), figsize=(9.2 * len(panels), 6.8), sharey=True, constrained_layout=True)
            if len(panels) == 1:
                axes = [axes]
            last_im = None
            for idx, (grid, title) in enumerate(panels):
                ax = axes[idx]
                last_im = ax.pcolormesh(x_edges_ext, y_edges, np.ma.masked_invalid(beyond_ipc_r2_map(grid)),
                                        cmap=cmap_mg, vmin=0.0, vmax=1.0, shading="flat")
                ax.axhline(0.0, color="white", ls="-", lw=2.0, alpha=0.95)
                ax.set_xscale("log")
                ax.set_xlim(x_edges_ext[0], x_edges_ext[-1])
                ax.set_ylim(y_edges[0], y_edges[-1])
                ax.set_xticks([10, 20, 50, 100, 200, 500, 1000])
                ax.set_xticklabels(["10", "20", "50", "100", "200", "500", "1000"])
                ax.set_yticks([-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
                ax.set_xlabel(r"Task delay $D$ (steps)")
                if idx == 0:
                    ax.set_ylabel(r"Bifurcation parameter $\lambda$")
                ax.set_title(title, loc="left", pad=10)
            cbar = fig.colorbar(last_im, ax=axes, fraction=0.028, pad=0.018)
            cbar.set_label(r"SL ($N=50$) Nonlinear Test $R^2$ (%)", fontsize=20)
            cbar.set_ticks(beyond_ipc_r2_map(BEYOND_IPC_R2_TICK_VALS))
            cbar.set_ticklabels(BEYOND_IPC_R2_TICK_LABELS)
            cbar.ax.tick_params(labelsize=17)
            save_prx_figure(fig, os.path.join(OUT_BASE, "long_delay_nonlinear_extension.png"), FIG19_PNG)
            print(f"[Task9] Saved {FIG19_PNG}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", required=True, choices=["het_main", "long_hom", "long_het", "plot"])
    args = p.parse_args()
    if args.mode == "het_main":
        run_sweep(G1_DELAYS, HET_MAIN_NPZ, heterogeneous=True, tag="HetMain", save_every=5)
        plot_all()
    elif args.mode == "long_hom":
        run_sweep(LONG_DELAYS, LONG_HOM_NPZ, heterogeneous=False, tag="LongHom", save_every=1)
        plot_all()
    elif args.mode == "long_het":
        run_sweep(LONG_DELAYS, LONG_HET_NPZ, heterogeneous=True, tag="LongHet", save_every=1)
        plot_all()
    elif args.mode == "plot":
        plot_all()


if __name__ == "__main__":
    main()
