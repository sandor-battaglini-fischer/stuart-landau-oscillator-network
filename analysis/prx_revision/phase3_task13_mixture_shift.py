"""Phase 3 / Task 13 — Shifting the Optimal Bifurcation-Mixture Band p* (Figure 25).

Demonstrates two clean, complementary controls that shift the optimal damped fraction
p* in [0, 1] (mixing lam_damp = -0.08 with lam_sup = +0.20 inside N=50 heterogeneous SLONs
at fixed long delay D = 200, with 60-step pre-cue distractors and sigma_bg = 0.20):

  Panel (a) — Task Weight Sweep w_NL in [0, 1] (21 weights x 51 exact node counts):
    y(w_NL) = sqrt(1 - w_NL)*norm(a_{t-D}) + sqrt(w_NL)*norm(c*d).
    Slides the optimal band p*(w_NL) diagonally from p* -> 0 (pure supercritical at w_NL=0)
    to p* -> 1 (pure damped at w_NL=1).

  Panel (b) — Multi-Cue Long-Term Memory Load K in {1, 2, 3, 4, 6, 8, 10} (fixed 50/50 split):
    Multi-output readout predicting K independent delayed scalars (a_1..a_K) from >= D=200
    steps ago (50% weight) + recent bilinear product c*d (50% weight).
    As K increases, long-term memory demands more supercritical clocks, pushing p*(K)
    monotonically downward from ~0.80 (K=1) toward ~0.25-0.40 (K=10).

Output: results/prx_revision/figures_png/25_mixture_band_shift.png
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
from analysis.prx_revision.phase3_task8_highres_gpu import N_NODES
from analysis.prx_revision.phase3_task9_het_and_longD import OMEGA_HET, _rk4_step_compiled
from analysis.prx_revision.phase3_task12_bifurcation_mixture import (
    CUE_LEN,
    L_PRE,
    LAM_DAMP,
    LAM_SUP,
    SIGMA_BG,
    make_lam_and_mask,
)
from experiments.grid_search.lga_heatmaps import _param_grid_edges, make_task_cmap

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
OUT_BASE = os.path.join(REV_ROOT, "task13_mixture_shift")
SHIFT_NPZ = os.path.join(OUT_BASE, "mixture_band_shift.npz")
FIG25_PNG = os.path.join(REV_ROOT, "figures_png", "25_mixture_band_shift.png")

DELAY_FIXED = 200
P_FRACS = np.arange(0, N_NODES + 1, dtype=np.float32) / float(N_NODES)  # 51 exact counts
W_NL_VALS = np.linspace(0.0, 1.0, 21, dtype=np.float32)
K_MEM_VALS = np.array([1, 2, 3, 4, 6, 8, 10], dtype=np.int32)


class BatchedSLONMixMultiOut(nn.Module):
    """Batched SLON supporting per-node lambda (M, 1, N) and multi-output readout (M, N, D_out)."""

    def __init__(self, lam_mat: torch.Tensor, omega_vec: torch.Tensor,
                 d_out: int = 1, num_nodes: int = N_NODES):
        super().__init__()
        M = lam_mat.shape[0]
        self.M = M
        self.N = num_nodes
        self.d_out = d_out
        self.gain_rec = 1.0 / math.sqrt(num_nodes)
        self.register_buffer("lam", lam_mat.view(M, 1, num_nodes).float())
        self.register_buffer("omega", omega_vec.view(1, 1, num_nodes).float())

        b_in_bound = 1.0
        b_rec_bound = 1.0 / math.sqrt(2 * num_nodes)
        self.w_in = nn.Parameter(torch.empty(M, 1, num_nodes).uniform_(-b_in_bound, b_in_bound))
        self.b_in = nn.Parameter(torch.empty(M, 1, num_nodes).uniform_(-b_in_bound, b_in_bound))
        self.w_rr = nn.Parameter(torch.empty(M, num_nodes, num_nodes).uniform_(-b_rec_bound, b_rec_bound))
        self.w_ir = nn.Parameter(torch.empty(M, num_nodes, num_nodes).uniform_(-b_rec_bound, b_rec_bound))
        self.b_rec = nn.Parameter(torch.empty(M, 1, num_nodes).uniform_(-b_rec_bound, b_rec_bound))
        self.w_out_r = nn.Parameter(torch.empty(M, num_nodes, d_out).uniform_(-b_rec_bound, b_rec_bound))
        self.w_out_i = nn.Parameter(torch.empty(M, num_nodes, d_out).uniform_(-b_rec_bound, b_rec_bound))
        self.b_out = nn.Parameter(torch.empty(M, 1, d_out).uniform_(-b_rec_bound, b_rec_bound))

    def _run_chunk(self, zr, zi, i2h_chunk, w_rr, w_ir, b_rec):
        for k in range(i2h_chunk.shape[0]):
            zr, zi = _rk4_step_compiled(
                zr, zi, i2h_chunk[k], w_rr, w_ir, b_rec, self.lam, self.omega, self.gain_rec,
            )
        return zr, zi

    def forward(self, u_seq: torch.Tensor, ckpt_chunk: int = 80) -> torch.Tensor:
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
        return out  # (M, B, d_out)


def make_weight_dataset_gpu(w_list: list, device: torch.device,
                            n_train: int = 1600, n_val: int = 400, n_test: int = 600, seed: int = 500):
    rng = np.random.RandomState(seed)
    N_tot = n_train + n_val + n_test
    gap_cd = 8
    T = L_PRE + CUE_LEN + DELAY_FIXED + CUE_LEN + gap_cd + CUE_LEN + 2
    u = rng.normal(0.0, SIGMA_BG, size=(N_tot, T)).astype(np.float32)
    u[:, :L_PRE] = rng.uniform(-1.0, 1.0, size=(N_tot, L_PRE)).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    c = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    d_cue = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)

    t_a = L_PRE
    t_c = L_PRE + CUE_LEN + DELAY_FIXED
    t_d = t_c + CUE_LEN + gap_cd
    u[:, t_a:t_a + CUE_LEN] += a[:, None]
    u[:, t_c:t_c + CUE_LEN] += c[:, None]
    u[:, t_d:t_d + CUE_LEN] += d_cue[:, None]

    y_long = (a - a.mean()) / max(float(a.std()), 1e-6)
    cd = c * d_cue
    y_short = (cd - cd.mean()) / max(float(cd.std()), 1e-6)

    M = len(w_list)
    y = np.zeros((M, N_tot, 1), dtype=np.float32)
    for m, w in enumerate(w_list):
        y[m, :, 0] = (math.sqrt(1.0 - float(w)) * y_long + math.sqrt(float(w)) * y_short).astype(np.float32)

    u_t = torch.from_numpy(u.T[:, :, None]).to(device)
    y_t = torch.from_numpy(y).to(device)
    i1, i2 = n_train, n_train + n_val
    return u_t[:, :i1], y_t[:, :i1], u_t[:, i1:i2], y_t[:, i1:i2], u_t[:, i2:], y_t[:, i2:]


def make_multicue_dataset_gpu(K: int, n_models: int, device: torch.device,
                              n_train: int = 1600, n_val: int = 400, n_test: int = 600, seed: int = 600):
    """60 pre-cue distractors -> K sequential 8-step cues (4-step gaps) -> D=200 wait -> recent c, d."""
    rng = np.random.RandomState(seed + K)
    N_tot = n_train + n_val + n_test
    a_len, a_gap = 8, 4
    gap_cd = 8
    mem_block = K * a_len + max(0, K - 1) * a_gap
    T = L_PRE + mem_block + DELAY_FIXED + CUE_LEN + gap_cd + CUE_LEN + 2
    u = rng.normal(0.0, SIGMA_BG, size=(N_tot, T)).astype(np.float32)
    u[:, :L_PRE] = rng.uniform(-1.0, 1.0, size=(N_tot, L_PRE)).astype(np.float32)

    y_single = np.zeros((N_tot, K + 1), dtype=np.float32)
    for k in range(K):
        ak = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
        t0 = L_PRE + k * (a_len + a_gap)
        u[:, t0:t0 + a_len] += ak[:, None]
        y_single[:, k] = (ak - ak.mean()) / max(float(ak.std()), 1e-6)

    c = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    d_cue = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    t_c = L_PRE + mem_block + DELAY_FIXED
    t_d = t_c + CUE_LEN + gap_cd
    u[:, t_c:t_c + CUE_LEN] += c[:, None]
    u[:, t_d:t_d + CUE_LEN] += d_cue[:, None]
    cd = c * d_cue
    y_single[:, K] = (cd - cd.mean()) / max(float(cd.std()), 1e-6)

    y = np.broadcast_to(y_single[None, :, :], (n_models, N_tot, K + 1)).copy()
    u_t = torch.from_numpy(u.T[:, :, None]).to(device)
    y_t = torch.from_numpy(y).to(device)
    i1, i2 = n_train, n_train + n_val
    return u_t[:, :i1], y_t[:, :i1], u_t[:, i1:i2], y_t[:, i1:i2], u_t[:, i2:], y_t[:, i2:]


def train_multiout_batch(u_tr, y_tr, u_va, y_va, u_te, y_te, lam_mat: np.ndarray,
                         out_weights: np.ndarray, device: torch.device,
                         epochs: int = 25, batch_size: int = 128, lr: float = 1e-2, seed: int = 42) -> np.ndarray:
    """Trains M models with weighted multi-output MSE and returns weighted composite Test R^2 (%)."""
    M = lam_mat.shape[0]
    d_out = y_tr.shape[-1]
    torch.manual_seed(seed)
    T, n_train, _ = u_tr.shape
    ckpt_chunk = 80 if T > 180 else 0

    om = torch.tensor(OMEGA_HET, device=device)
    w_out_t = torch.tensor(out_weights, device=device, dtype=torch.float32).view(1, 1, d_out)
    model = BatchedSLONMixMultiOut(torch.tensor(lam_mat, device=device), om, d_out=d_out).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    va_ss_tot = ((y_va - y_va.mean(dim=1, keepdim=True)) ** 2).sum(dim=1).clamp(min=1e-12)  # (M, d_out)
    te_ss_tot = ((y_te - y_te.mean(dim=1, keepdim=True)) ** 2).sum(dim=1).clamp(min=1e-12)
    w_r2 = torch.tensor(out_weights, device=device, dtype=torch.float32).view(1, d_out)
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
            ub = u_tr[:, idx]
            yb = y_tr[:, idx]
            optimizer.zero_grad(set_to_none=True)
            pred = model(ub, ckpt_chunk=ckpt_chunk)
            per_m_loss = (((pred - yb) ** 2) * w_out_t).sum(dim=-1).mean(dim=1)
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
            vp_ok = torch.isfinite(vp).all(dim=(1, 2))
            va_r2_each = 100.0 * (1.0 - ((vp - y_va) ** 2).sum(dim=1) / va_ss_tot)
            va_r2 = torch.where(vp_ok, (va_r2_each * w_r2).sum(dim=1), torch.full((M,), -1e9, device=device))

            tp = model(u_te, ckpt_chunk=0)
            tp_ok = torch.isfinite(tp).all(dim=(1, 2))
            te_r2_each = (100.0 * (1.0 - ((tp - y_te) ** 2).sum(dim=1) / te_ss_tot)).clamp(min=0.0, max=100.0)
            te_r2 = torch.where(tp_ok, (te_r2_each * w_r2).sum(dim=1), torch.zeros((M,), device=device))

            improved = va_r2 > best_val
            best_val = torch.where(improved, va_r2, best_val)
            best_test = torch.where(improved, te_r2, best_test)

    return best_test.detach().cpu().numpy()


def run_all(device: torch.device):
    os.makedirs(OUT_BASE, exist_ok=True)
    n_p = len(P_FRACS)
    n_w = len(W_NL_VALS)
    n_k = len(K_MEM_VALS)
    lam_51, _ = make_lam_and_mask(P_FRACS.tolist(), modular=False)

    grid_w = np.full((n_p, n_w), np.nan, dtype=np.float32)
    grid_k = np.full((n_p, n_k), np.nan, dtype=np.float32)

    t0 = time.time()
    print(f"[Task13] Panel (a): 21 w_NL x 51 p at D={DELAY_FIXED} on {device}", flush=True)
    # Chunk 3 w_NL values at a time -> 153 models per pass
    w_chunk = 3
    for w0 in range(0, n_w, w_chunk):
        w1 = min(n_w, w0 + w_chunk)
        ws = W_NL_VALS[w0:w1]
        td = time.time()
        w_flat = [float(wv) for wv in ws for _ in range(n_p)]
        lam_flat = np.tile(lam_51, (len(ws), 1))
        ds = make_weight_dataset_gpu(w_flat, device, seed=500)
        res = train_multiout_batch(*ds, lam_flat, np.array([1.0]), device, seed=42 + w0)
        grid_w[:, w0:w1] = res.reshape(len(ws), n_p).T
        np.savez(SHIFT_NPZ, p_fracs=P_FRACS, w_nl=W_NL_VALS, k_mem=K_MEM_VALS,
                 grid_w=grid_w, grid_k=grid_k)
        for j_loc, wv in enumerate(ws):
            col = grid_w[:, w0 + j_loc]
            bi = int(np.nanargmax(col))
            print(f"[Weight] w_NL={wv:.2f} | peak={col[bi]:5.1f}% at p*={P_FRACS[bi]:.2f} "
                  f"(p=0:{col[0]:4.1f}%, p=1:{col[-1]:4.1f}%) ({time.time()-td:.1f}s, elapsed {(time.time()-t0)/60:.1f}m)",
                  flush=True)

    print(f"[Task13] Panel (b): 7 K_mem values x 51 p at D={DELAY_FIXED} (fixed 50/50 split)...", flush=True)
    for j, K in enumerate(K_MEM_VALS):
        td = time.time()
        ds = make_multicue_dataset_gpu(int(K), n_p, device, seed=600)
        out_w = np.array([0.5 / float(K)] * int(K) + [0.5], dtype=np.float32)
        grid_k[:, j] = train_multiout_batch(*ds, lam_51, out_w, device, seed=142 + int(K))
        np.savez(SHIFT_NPZ, p_fracs=P_FRACS, w_nl=W_NL_VALS, k_mem=K_MEM_VALS,
                 grid_w=grid_w, grid_k=grid_k)
        col = grid_k[:, j]
        bi = int(np.nanargmax(col))
        print(f"[MultiK] K={K:2d} | peak={col[bi]:5.1f}% at p*={P_FRACS[bi]:.2f} "
              f"(p=0:{col[0]:4.1f}%, p=1:{col[-1]:4.1f}%) ({time.time()-td:.1f}s, elapsed {(time.time()-t0)/60:.1f}m)",
              flush=True)


def _smooth_ridge(grid, y_axis, band_pp=2.5, sigma=1.2):
    n_x = grid.shape[1]
    raw = np.full(n_x, np.nan, dtype=np.float64)
    for j in range(n_x):
        col = grid[:, j]
        if not np.any(np.isfinite(col)):
            continue
        pk = float(np.nanmax(col))
        w = np.clip(col - (pk - band_pp), 0.0, None)
        w = np.where(np.isfinite(w), w, 0.0)
        if w.sum() > 0:
            raw[j] = float(np.sum(w * y_axis) / np.sum(w))
    ok = np.isfinite(raw)
    if not np.any(ok):
        return np.array([]), np.array([])
    idx = np.where(ok)[0]
    vals = raw[ok]
    sm = np.empty_like(vals)
    for k in range(len(vals)):
        kern = np.exp(-0.5 * ((np.arange(len(vals)) - k) / sigma) ** 2)
        sm[k] = float(np.sum(kern * vals) / np.sum(kern))
    return idx, sm


def plot_shift():
    paper_rc()
    cmap, _ = make_task_cmap("mg")
    d = np.load(SHIFT_NPZ)
    p_fracs = d["p_fracs"]
    w_nl = d["w_nl"]
    k_mem = d["k_mem"]
    grid_w = d["grid_w"]
    grid_k = d["grid_k"]

    def _stretch(r2_pct, lo=40.0, hi=98.0):
        u = np.clip((np.asarray(r2_pct, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0)
        return u ** 2.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.9), sharey=True, constrained_layout=True)
    y_e = _param_grid_edges(p_fracs)

    # Panel (a): w_NL sweep
    x_e1 = _param_grid_edges(w_nl)
    im1 = ax1.pcolormesh(x_e1, y_e, _stretch(grid_w), cmap=cmap, vmin=0.0, vmax=1.0, shading="flat")
    idx1, sm1 = _smooth_ridge(grid_w, p_fracs, band_pp=2.5, sigma=1.2)
    if len(idx1) > 0:
        ax1.plot(w_nl[idx1], sm1, "-", color="cyan", lw=2.4, label=r"Optimal ridge $\bar{p}^*(w_{\mathrm{NL}})$")
    ax1.set_xlabel(r"Nonlinearity weight $w_{\mathrm{NL}}$ ($0$: memory, $1$: NL)")
    ax1.set_ylabel(r"Damped fraction $p$ ($\lambda=-0.08$ vs $+0.20$)")
    ax1.set_title(r"(a) Shift with Memory-vs-Nonlinearity Weight", fontsize=12)
    ax1.legend(loc="lower right", frameon=True, facecolor="black", framealpha=0.80,
               edgecolor="white", labelcolor="white", fontsize=9)

    # Panel (b): Multi-cue K sweep
    k_idx = np.arange(len(k_mem), dtype=np.float32)
    x_e2 = _param_grid_edges(k_idx)
    im2 = ax2.pcolormesh(x_e2, y_e, _stretch(grid_k), cmap=cmap, vmin=0.0, vmax=1.0, shading="flat")
    idx2, sm2 = _smooth_ridge(grid_k, p_fracs, band_pp=2.5, sigma=0.8)
    if len(idx2) > 0:
        ax2.plot(k_idx[idx2], sm2, "o-", color="cyan", lw=2.4, ms=5.0, label=r"Optimal ridge $\bar{p}^*(K)$")
    ax2.set_xticks(k_idx)
    ax2.set_xticklabels([str(int(k)) for k in k_mem])
    ax2.set_xlabel(r"Long-term memory load $K$ (cues at $D=200$)")
    ax2.set_title(r"(b) Shift with Memory Capacity Demand (50/50)", fontsize=12)
    ax2.legend(loc="lower right", frameon=True, facecolor="black", framealpha=0.80,
               edgecolor="white", labelcolor="white", fontsize=9)

    cbar = fig.colorbar(im1, ax=[ax1, ax2], pad=0.02, fraction=0.03)
    ticks = [40.0, 60.0, 75.0, 84.0, 90.0, 94.0, 98.0]
    cbar.set_ticks([float(_stretch(v)) for v in ticks])
    cbar.set_ticklabels(["40", "60", "75", "84", "90", "94", "98"])
    cbar.set_label(r"Composite Test $R^2$ (%) [top-stretched]")

    save_prx_figure(fig, FIG25_PNG)
    plt.close(fig)
    print(f"[Task13] Saved {FIG25_PNG}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["run", "plot"], default="run")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "run":
        run_all(device)
        plot_shift()
    else:
        plot_shift()


if __name__ == "__main__":
    main()
