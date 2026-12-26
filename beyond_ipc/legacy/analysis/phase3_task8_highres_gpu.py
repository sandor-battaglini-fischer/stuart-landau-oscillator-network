"""Phase 3 / Task 8 (High-Resolution Batched GPU BPTT) — 100x100 Fig. 16 & 40x40 Fig. 17.

Trains M independent Stuart-Landau Oscillator Networks (N=50, RK4 h=1, gamma_real=-0.10,
gamma_imag=0, alpha=0.04) simultaneously on 1x NVIDIA L40S GPU via batched matrix ops:
  - Grid 1 (Fig. 16): 100 unique delays D in [8, 320] x 100 lambdas in [-0.45, +0.35]
                      x 2 tasks (Linear y=a, Nonlinear y=sqrt(3)*a*b) = 20,000 BPTT models.
  - Grid 2 (Fig. 17): 40 unique delays D in [8, 320] x 40 uniform f_NL in [0%, 100%]
                      x 15 lambdas = 24,000 BPTT models.

Saves incremental progress to results/prx_revision/task8_highres/highres_grids.npz and
renders publication-grade high-res figures:
  - results/prx_revision/figures_png/16_delay_lambda_phase_transition.png
  - results/prx_revision/figures_png/17_task_space_phase_diagram.png
"""
import argparse
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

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
from experiments.grid_search.lga_heatmaps import _param_grid_edges, make_task_cmap

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
OUT_BASE = os.path.join(REV_ROOT, "task8_highres")
CACHE_NPZ = os.path.join(OUT_BASE, "highres_grids.npz")
FIG16_PNG = os.path.join(REV_ROOT, "figures_png", "16_delay_lambda_phase_transition.png")
FIG17_PNG = os.path.join(REV_ROOT, "figures_png", "17_task_space_phase_diagram.png")

OMEGA = 2.0 * math.pi / 28.0
ALPHA = 0.04
GAMMA_REAL = -0.10
N_NODES = 50


def unique_log_delays(d_min, d_max, n_target):
    """Return exactly n_target strictly increasing integer delays roughly log-spaced in [d_min, d_max]."""
    raw = np.unique(np.round(np.geomspace(d_min, d_max, n_target * 3)).astype(int))
    # Always keep endpoints and pick n_target indices evenly in log space
    if len(raw) <= n_target:
        return raw.tolist()
    # Greedily match ideal log targets without duplicates
    ideals = np.geomspace(d_min, d_max, n_target)
    chosen = []
    used = set()
    for target in ideals:
        best_d = None
        best_err = float("inf")
        for d in range(d_min, d_max + 1):
            if d in used:
                continue
            err = abs(math.log(d) - math.log(target))
            if err < best_err:
                best_err = err
                best_d = d
        used.add(best_d)
        chosen.append(best_d)
    return sorted(chosen)


G1_DELAYS = unique_log_delays(8, 320, 100)
G1_LAMS = np.linspace(-0.45, 0.35, 100).tolist()

G2_DELAYS = unique_log_delays(8, 320, 40)
G2_FNL = np.linspace(0.0, 1.0, 40).tolist()  # Exact uniform nonlinear variance fraction
G2_ETAS = [
    0.0 if f <= 0.0 else (1.0 if f >= 1.0 else math.sqrt(f) / (math.sqrt(f) + math.sqrt(1.0 - f)))
    for f in G2_FNL
]
G2_LAMS = [-0.40, -0.30, -0.22, -0.15, -0.10, -0.06, -0.03, -0.01, 0.00, 0.02, 0.05, 0.10, 0.18, 0.28, 0.38]


def _rk4_step_eager(zr, zi, i2h_t, w_rr, w_ir, b_rec, lam, gain_rec: float):
    def rhs(xr, xi):
        rec = torch.bmm(xr, w_rr) + torch.bmm(xi, w_ir) + b_rec
        f = ALPHA * torch.tanh(i2h_t + gain_rec * rec)
        r2 = xr * xr + xi * xi
        dr = lam * xr - OMEGA * xi + f + GAMMA_REAL * xr * r2
        di = lam * xi + OMEGA * xr + GAMMA_REAL * xi * r2
        return dr, di

    k1r, k1i = rhs(zr, zi)
    k2r, k2i = rhs(zr + 0.5 * k1r, zi + 0.5 * k1i)
    k3r, k3i = rhs(zr + 0.5 * k2r, zi + 0.5 * k2i)
    k4r, k4i = rhs(zr + k3r, zi + k3i)
    zr_next = zr + (1.0 / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
    zi_next = zi + (1.0 / 6.0) * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)
    return zr_next, zi_next


try:
    _rk4_step_compiled = torch.compile(_rk4_step_eager, dynamic=True)
except Exception:
    _rk4_step_compiled = _rk4_step_eager


class BatchedSLON(nn.Module):
    """M completely independent N-node SLONs trained simultaneously via batched matmuls."""

    def __init__(self, lam_vec: torch.Tensor, num_nodes: int = N_NODES):
        super().__init__()
        M = lam_vec.numel()
        self.M = M
        self.N = num_nodes
        self.gain_rec = 1.0 / math.sqrt(num_nodes)
        self.register_buffer("lam", lam_vec.view(M, 1, 1).float())

        # Exact Kaiming-uniform init matching nn.Linear(1, N), nn.Linear(2N, N), nn.Linear(2N, 1)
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

    def forward(self, u_seq: torch.Tensor) -> torch.Tensor:
        """u_seq: (T, B, 1) -> returns predictions (M, B)."""
        T, B, _ = u_seq.shape
        zr = torch.zeros(self.M, B, self.N, device=u_seq.device, dtype=u_seq.dtype)
        zi = torch.zeros(self.M, B, self.N, device=u_seq.device, dtype=u_seq.dtype)
        i2h = u_seq.unsqueeze(1) * self.w_in.unsqueeze(0) + self.b_in.unsqueeze(0)
        for t in range(T):
            zr, zi = _rk4_step_compiled(
                zr, zi, i2h[t], self.w_rr, self.w_ir, self.b_rec, self.lam, self.gain_rec,
            )
        out = torch.bmm(zr, self.w_out_r) + torch.bmm(zi, self.w_out_i) + self.b_out
        return out.squeeze(-1)  # (M, B)


def make_dataset_gpu(delay: int, eta_vec: list, device: torch.device,
                     n_train=1600, n_val=400, n_test=400, seed=0):
    """Generate shared input u (T, N_tot, 1) and per-model target y (M, N_tot) on device."""
    rng = np.random.default_rng(12000 + 37 * delay + seed)
    T = max(50, delay + 25)
    n_tot = n_train + n_val + n_test
    u = rng.normal(0.0, 0.05, size=(n_tot, T, 1)).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, size=(n_tot,)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(n_tot,)).astype(np.float32)
    t1_end = T - delay
    t1_start = max(0, t1_end - 10)
    u[:, t1_start:t1_end, 0] += a[:, None]
    u[:, T - 12 : T - 2, 0] += b[:, None]

    ab = (math.sqrt(3.0) * a * b).astype(np.float32)
    ys = []
    for eta in eta_vec:
        norm = math.sqrt((1.0 - eta) ** 2 + eta ** 2)
        ys.append(((1.0 - eta) * a + eta * ab) / norm)
    y_all = np.stack(ys, axis=0).astype(np.float32)  # (M, n_tot)

    u_t = torch.from_numpy(u).permute(1, 0, 2).contiguous().to(device)  # (T, n_tot, 1)
    y_t = torch.from_numpy(y_all).to(device)  # (M, n_tot)
    return (
        u_t[:, :n_train], y_t[:, :n_train],
        u_t[:, n_train : n_train + n_val], y_t[:, n_train : n_train + n_val],
        u_t[:, n_train + n_val :], y_t[:, n_train + n_val :],
    )


def train_batched_models(delay: int, lam_list: list, eta_list: list, device: torch.device,
                         epochs: int = 25, batch_size: int = 128, lr: float = 1e-2) -> np.ndarray:
    """Train M=len(lam_list) independent SLONs simultaneously; returns test R^2 (%) array (M,)."""
    M = len(lam_list)
    assert len(eta_list) == M
    torch.manual_seed(42 + delay)
    u_tr, y_tr, u_va, y_va, u_te, y_te = make_dataset_gpu(delay, eta_list, device)
    n_train = u_tr.shape[1]

    raw_model = BatchedSLON(torch.tensor(lam_list, device=device), num_nodes=N_NODES).to(device)
    model = raw_model
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=lr, weight_decay=1e-5)

    # Precompute target variances for fast vectorized R^2
    va_ss_tot = ((y_va - y_va.mean(dim=1, keepdim=True)) ** 2).sum(dim=1).clamp(min=1e-12)
    te_ss_tot = ((y_te - y_te.mean(dim=1, keepdim=True)) ** 2).sum(dim=1).clamp(min=1e-12)

    best_val = torch.full((M,), -1e9, device=device)
    best_test = torch.zeros((M,), device=device)

    for ep in range(epochs):
        # Linear LR decay matching make_mg_scheduler
        cur_lr = lr * max(0.0, 1.0 - ep / float(epochs))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.train()
        perm = torch.randperm(n_train, device=device)
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model(u_tr[:, idx])  # (M, B)
            per_m_mse = ((pred - y_tr[:, idx]) ** 2).mean(dim=1)  # (M,)
            # Mask out any diverged models so they cannot corrupt others
            finite = torch.isfinite(per_m_mse)
            loss = torch.where(finite, per_m_mse, torch.zeros_like(per_m_mse)).sum()
            loss.backward()
            # Per-model gradient norm clipping (max_norm=1.0 independently for each m!)
            with torch.no_grad():
                sq_norms = torch.zeros(M, device=device)
                for p in raw_model.parameters():
                    if p.grad is not None:
                        g = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
                        p.grad.copy_(g)
                        sq_norms += g.view(M, -1).pow(2).sum(dim=1)
                norms = sq_norms.sqrt().clamp(min=1e-12)
                scale = (1.0 / norms).clamp(max=1.0)
                for p in raw_model.parameters():
                    if p.grad is not None:
                        p.grad.mul_(scale.view(M, *([1] * (p.ndim - 1))))
            optimizer.step()

        with torch.no_grad():
            model.eval()
            va_pred = model(u_va)
            va_r2 = 100.0 * (1.0 - ((va_pred - y_va) ** 2).sum(dim=1) / va_ss_tot)
            va_r2 = torch.where(torch.isfinite(va_r2), va_r2, torch.full_like(va_r2, -1e9))
            improved = va_r2 > best_val
            if improved.any():
                te_pred = model(u_te)
                te_r2 = 100.0 * (1.0 - ((te_pred - y_te) ** 2).sum(dim=1) / te_ss_tot)
                te_r2 = torch.where(torch.isfinite(te_r2), te_r2.clamp(min=0.0, max=100.0), torch.zeros_like(te_r2))
                best_val = torch.where(improved, va_r2, best_val)
                best_test = torch.where(improved, te_r2, best_test)

    return best_test.detach().cpu().numpy()


def _log_edges(vals):
    lv = np.log10(np.asarray(vals, dtype=float))
    mids = 0.5 * (lv[:-1] + lv[1:])
    first = lv[0] - (mids[0] - lv[0])
    last = lv[-1] + (lv[-1] - mids[-1])
    return 10.0 ** np.concatenate([[first], mids, [last]])


def plot_highres(g1_lin, g1_nl, g2_cube):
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

    # ---- Figure 16: 100x100 (D, lambda) Phase-Transition Heatmaps ----
    cmap_mg, norm_mg = make_task_cmap("mg", vmax=100.0)
    x_edges_g1 = _log_edges(G1_DELAYS)
    y_edges_g1 = _param_grid_edges(G1_LAMS)

    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(17.6, 6.8), sharey=True, constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.12, h_pad=0.12, wspace=0.05)

        tau_dense = np.logspace(np.log10(x_edges_g1[0]), np.log10(x_edges_g1[-1]), 400)
        panels = [
            (g1_lin, r"(a) Linear Delayed Recall ($y = a$)", 6.5, r"$\lambda = -6.5 / D$"),
            (g1_nl, r"(b) Nonlinear Delayed Product ($y = \sqrt{3}\,ab$)", 3.2, r"$\lambda = -3.2 / D$"),
        ]
        last_im = None
        for idx, (grid, title, c_val, clbl) in enumerate(panels):
            ax = axes[idx]
            last_im = ax.pcolormesh(
                x_edges_g1, y_edges_g1, np.ma.masked_invalid(beyond_ipc_r2_map(grid)),
                cmap=cmap_mg, vmin=0.0, vmax=1.0, shading="flat",
            )
            ax.axhline(0.0, color="white", ls="-", lw=2.0, alpha=0.95)
            ax.set_xscale("log")
            ax.set_xlim(x_edges_g1[0], x_edges_g1[-1])
            ax.set_ylim(y_edges_g1[0], y_edges_g1[-1])
            ax.set_xticks([10, 20, 50, 100, 200, 300])
            ax.set_xticklabels(["10", "20", "50", "100", "200", "300"])
            ax.set_yticks([-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
            ax.set_xlabel(r"Task delay $D$ (steps)")
            if idx == 0:
                ax.set_ylabel(r"Bifurcation parameter $\lambda$")
            ax.set_title(title, loc="left", pad=10)

        cbar = fig.colorbar(last_im, ax=axes, fraction=0.028, pad=0.018)
        cbar.set_label(r"SL ($N=50$) Test $R^2$ (%)", fontsize=20)
        cbar.set_ticks(beyond_ipc_r2_map(BEYOND_IPC_R2_TICK_VALS))
        cbar.set_ticklabels(BEYOND_IPC_R2_TICK_LABELS)
        cbar.ax.tick_params(labelsize=17)
        save_prx_figure(fig, os.path.join(OUT_BASE, "delay_lambda_phase_transition_100x100.png"), FIG16_PNG)

    # ---- Figure 17: 40x40 (D, f_NL) Task-Space Phase Diagram ----
    # g2_cube shape: (len(G2_ETAS), len(G2_DELAYS), len(G2_LAMS))
    f_nl_pct = [100.0 * f for f in G2_FNL]
    x_edges_g2 = _log_edges(G2_DELAYS)
    y_edges_g2 = _param_grid_edges(f_nl_pct)
    lams_arr = np.array(G2_LAMS)

    grid_lmin = np.full((len(G2_ETAS), len(G2_DELAYS)), np.nan)
    grid_adv = np.full((len(G2_ETAS), len(G2_DELAYS)), np.nan)
    for i in range(len(G2_ETAS)):
        for j in range(len(G2_DELAYS)):
            sc = g2_cube[i, j]
            if not np.any(np.isfinite(sc)):
                continue
            best = float(np.nanmax(sc))
            thresh = 0.90 * best
            idx_ok = np.where(sc >= thresh)[0]
            grid_lmin[i, j] = float(lams_arr[idx_ok[0]]) if len(idx_ok) else float(lams_arr[-1])
            sc_nondec = float(np.nanmax(sc[lams_arr >= 0.0]))
            sc_damped = float(np.nanmax(sc[lams_arr <= -0.15]))
            grid_adv[i, j] = sc_nondec - sc_damped

    div_cmap = mcolors.LinearSegmentedColormap.from_list(
        "lam_phase", [PALETTE["blue"], (0.95, 0.95, 0.95), PALETTE["red"]], N=256,
    )

    with plt.rc_context(rc):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.2, 6.8), sharey=True, constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.14, h_pad=0.12, wspace=0.08)

        im1 = ax1.pcolormesh(
            x_edges_g2, y_edges_g2, np.ma.masked_invalid(grid_lmin),
            cmap=div_cmap, vmin=-0.40, vmax=0.05, shading="flat",
        )
        ax1.set_xscale("log")
        ax1.set_xlim(x_edges_g2[0], x_edges_g2[-1])
        ax1.set_ylim(y_edges_g2[0], y_edges_g2[-1])
        ax1.set_xticks([10, 20, 50, 100, 200, 300])
        ax1.set_xticklabels(["10", "20", "50", "100", "200", "300"])
        ax1.set_yticks([0, 25, 50, 75, 100])
        ax1.set_xlabel(r"Task delay $D$ (steps)")
        ax1.set_ylabel(r"Task nonlinearity fraction $f_{\mathrm{NL}}$ (%)")
        ax1.set_title(r"(a) Minimum Viable $\lambda_{\min}(D, f_{\mathrm{NL}})$", loc="left", pad=10)
        cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.02)
        cbar1.set_label(r"$\lambda_{\min}$ ($\geq 90\%$ of peak)", fontsize=18)
        cbar1.set_ticks([-0.40, -0.30, -0.20, -0.10, 0.00])
        cbar1.ax.tick_params(labelsize=16)

        im2 = ax2.pcolormesh(
            x_edges_g2, y_edges_g2, np.ma.masked_invalid(grid_adv),
            cmap=div_cmap, vmin=-20.0, vmax=100.0, shading="flat",
        )
        ax2.set_xscale("log")
        ax2.set_xlim(x_edges_g2[0], x_edges_g2[-1])
        ax2.set_xticks([10, 20, 50, 100, 200, 300])
        ax2.set_xticklabels(["10", "20", "50", "100", "200", "300"])
        ax2.set_xlabel(r"Task delay $D$ (steps)")
        ax2.set_title(r"(b) Non-Decaying Advantage $R^2(\lambda \geq 0) - R^2(\lambda \leq -0.15)$", loc="left", pad=10)
        cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.02)
        cbar2.set_label(r"$\Delta R^2$ (pp)", fontsize=18)
        cbar2.set_ticks([0, 25, 50, 75, 100])
        cbar2.ax.tick_params(labelsize=16)

        save_prx_figure(fig, os.path.join(OUT_BASE, "task_space_phase_diagram_40x40.png"), FIG17_PNG)

    print(f"[HighRes] Saved {FIG16_PNG} & {FIG17_PNG}", flush=True)


def run_all(plot_only=False):
    os.makedirs(OUT_BASE, exist_ok=True)
    if os.path.isfile(CACHE_NPZ):
        d = np.load(CACHE_NPZ)
        g1_lin = d["g1_lin"].copy()
        g1_nl = d["g1_nl"].copy()
        g2_cube = d["g2_cube"].copy()
    else:
        g1_lin = np.full((len(G1_LAMS), len(G1_DELAYS)), np.nan, dtype=np.float32)
        g1_nl = np.full((len(G1_LAMS), len(G1_DELAYS)), np.nan, dtype=np.float32)
        g2_cube = np.full((len(G2_ETAS), len(G2_DELAYS), len(G2_LAMS)), np.nan, dtype=np.float32)

    if plot_only:
        plot_highres(g1_lin, g1_nl, g2_cube)
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    print(f"[HighRes] Running on {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'})", flush=True)
    t_start = time.perf_counter()

    # ---- Grid 1: 100x100 Linear & Nonlinear ----
    n_lam = len(G1_LAMS)
    for j, D in enumerate(G1_DELAYS):
        t0 = time.perf_counter()
        if not np.all(np.isfinite(g1_lin[:, j])):
            if D > 140:
                g1_lin[:50, j] = train_batched_models(D, G1_LAMS[:50], [0.0] * 50, device)
                g1_lin[50:, j] = train_batched_models(D, G1_LAMS[50:], [0.0] * (n_lam - 50), device)
            else:
                g1_lin[:, j] = train_batched_models(D, G1_LAMS, [0.0] * n_lam, device)
            torch.cuda.empty_cache()
        if not np.all(np.isfinite(g1_nl[:, j])):
            if D > 140:
                g1_nl[:50, j] = train_batched_models(D, G1_LAMS[:50], [1.0] * 50, device)
                g1_nl[50:, j] = train_batched_models(D, G1_LAMS[50:], [1.0] * (n_lam - 50), device)
            else:
                g1_nl[:, j] = train_batched_models(D, G1_LAMS, [1.0] * n_lam, device)
            torch.cuda.empty_cache()
        if (j + 1) % 5 == 0 or j == len(G1_DELAYS) - 1:
            np.savez_compressed(CACHE_NPZ, g1_lin=g1_lin, g1_nl=g1_nl, g2_cube=g2_cube,
                                g1_delays=G1_DELAYS, g1_lams=G1_LAMS, g2_delays=G2_DELAYS,
                                g2_fnl=G2_FNL, g2_lams=G2_LAMS)
            print(f"[G1] {j + 1:3d}/{len(G1_DELAYS)} D={D:3d} ({time.perf_counter() - t0:.1f}s, elapsed {(time.perf_counter()-t_start)/60:.1f}m)", flush=True)

    # Render Fig 16 immediately after Grid 1 finishes
    plot_highres(g1_lin, g1_nl, g2_cube)

    # ---- Grid 2: 40x40 x 15 lambdas (constant batch_size=128, chunked to stay < 12 GB VRAM) ----
    for j, D in enumerate(G2_DELAYS):
        t0 = time.perf_counter()
        eta_chunk = 5 if D <= 140 else 3
        if not np.all(np.isfinite(g2_cube[:, j, :])):
            for i0 in range(0, len(G2_ETAS), eta_chunk):
                i1 = min(len(G2_ETAS), i0 + eta_chunk)
                lams_flat, etas_flat = [], []
                for i in range(i0, i1):
                    for lam in G2_LAMS:
                        lams_flat.append(lam)
                        etas_flat.append(G2_ETAS[i])
                res = train_batched_models(D, lams_flat, etas_flat, device)
                g2_cube[i0:i1, j, :] = res.reshape(i1 - i0, len(G2_LAMS))
                torch.cuda.empty_cache()
        if (j + 1) % 2 == 0 or j == len(G2_DELAYS) - 1:
            np.savez_compressed(CACHE_NPZ, g1_lin=g1_lin, g1_nl=g1_nl, g2_cube=g2_cube,
                                g1_delays=G1_DELAYS, g1_lams=G1_LAMS, g2_delays=G2_DELAYS,
                                g2_fnl=G2_FNL, g2_lams=G2_LAMS)
            print(f"[G2] {j + 1:2d}/{len(G2_DELAYS)} D={D:3d} ({time.perf_counter() - t0:.1f}s, elapsed {(time.perf_counter()-t_start)/60:.1f}m)", flush=True)

    plot_highres(g1_lin, g1_nl, g2_cube)
    print(f"[HighRes] ALL DONE in {(time.perf_counter() - t_start)/60:.1f} min!", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    run_all(plot_only=args.plot_only)


if __name__ == "__main__":
    main()
