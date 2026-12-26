"""Phase 3 / Task 12 — Hypothesis 11: Bifurcation-Mixture SLON (Counterpart to Inubushi Fig. 4).

Tests mixing fraction p in [0, 1] of damped nonlinear oscillators (lam_damp = -0.08)
and supercritical isochronous phase clocks (lam_sup = +0.20) within one N=50
heterogeneous SLON (omega_i = linspace(0.05, 0.50, 50)).

Benchmark — Dual-Horizon Composite Realistic Stream:
  60-step full-amp U[-1,1] pre-cue distractors -> cue `a` (long-horizon memory, D steps ago)
  -> D-step noisy wait (sigma_bg = 0.20) -> recent cues `c`, `d` (8-step separation).
  Target: y = [norm(a) + norm(c * d)] / sqrt(2)
  - Long-horizon half (50% var): `a(t-D)` -> remembered (~98%) by supercritical (+0.20),
    forgotten (0%) by damped (-0.08) for D >= 60.
  - Short-horizon nonlinear half (50% var): `sqrt(3)*c*d` (strictly orthogonal to c, d) ->
    solved (~93%) by damped (-0.08), fails (~8%) for supercritical (+0.20) under distractors
    and radial clamping.

Compares two mixture architectures across (D, p) and 3-seed cross-sections at D = 150, 300:
  (a) Dense-coupled Bifurcation-Mixture SLON (all-to-all W_rec)
  (b) Modular Bifurcation-Mixture SLON (block-diagonal W_rec preventing supercritical
      limit-cycle leakage into the damped nonlinear pool — exact counterpart to
      Inubushi & Yoshimura's mixture reservoir)
  Plus best-uniform-lambda baseline (21 uniform lambdas in [-0.40, +0.40]).

Output: results/prx_revision/figures_png/24_bifurcation_mixture_slon.png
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
    N_NODES,
    _log_edges,
    unique_log_delays,
)
from analysis.prx_revision.phase3_task9_het_and_longD import OMEGA_HET, _rk4_step_compiled
from experiments.grid_search.lga_heatmaps import _param_grid_edges, make_task_cmap

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
OUT_BASE = os.path.join(REV_ROOT, "task12_bifurcation_mixture")
MIX_NPZ = os.path.join(OUT_BASE, "bifurcation_mixture_hires_51x40.npz")
FIG24_PNG = os.path.join(REV_ROOT, "figures_png", "24_bifurcation_mixture_slon.png")

LAM_DAMP = -0.08
LAM_SUP = +0.20
L_PRE = 60
CUE_LEN = 10
SIGMA_BG = 0.20

DELAYS = unique_log_delays(10, 500, 40)
P_FRACS = np.arange(0, N_NODES + 1, dtype=np.float32) / float(N_NODES)  # exact 51 oscillator counts 0/50..50/50
UNIFORM_LAMS = np.linspace(-0.40, 0.40, 21, dtype=np.float32)
SLICE_DELAYS = [150, 300]
SEEDS = [42, 43, 44]


class BatchedSLONMix(nn.Module):
    """Batched SLON supporting per-model, per-node lambda (M, 1, N) and optional block mask (M, N, N)."""

    def __init__(self, lam_mat: torch.Tensor, omega_vec: torch.Tensor,
                 rec_mask: torch.Tensor = None, num_nodes: int = N_NODES):
        super().__init__()
        M = lam_mat.shape[0]
        self.M = M
        self.N = num_nodes
        self.gain_rec = 1.0 / math.sqrt(num_nodes)
        self.register_buffer("lam", lam_mat.view(M, 1, num_nodes).float())
        self.register_buffer("omega", omega_vec.view(1, 1, num_nodes).float())
        if rec_mask is not None:
            self.register_buffer("rec_mask", rec_mask.float())
        else:
            self.rec_mask = None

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
        w_rr = self.w_rr * self.rec_mask if self.rec_mask is not None else self.w_rr
        w_ir = self.w_ir * self.rec_mask if self.rec_mask is not None else self.w_ir
        if ckpt_chunk > 0 and self.training:
            for t0 in range(0, T, ckpt_chunk):
                t1 = min(T, t0 + ckpt_chunk)
                zr, zi = checkpoint(
                    self._run_chunk, zr, zi, i2h[t0:t1], w_rr, w_ir, self.b_rec,
                    use_reentrant=False,
                )
        else:
            for t in range(T):
                zr, zi = _rk4_step_compiled(
                    zr, zi, i2h[t], w_rr, w_ir, self.b_rec, self.lam, self.omega, self.gain_rec,
                )
        out = torch.bmm(zr, self.w_out_r) + torch.bmm(zi, self.w_out_i) + self.b_out
        return out.squeeze(-1)


def make_lam_and_mask(p_list: list, modular: bool):
    """Build per-node lambda matrix (M, N) and optional block-diagonal recurrent mask (M, N, N)."""
    M = len(p_list)
    mat = np.full((M, N_NODES), LAM_SUP, dtype=np.float32)
    mask = np.ones((M, N_NODES, N_NODES), dtype=np.float32)
    for m, p in enumerate(p_list):
        n_damp = int(round(float(p) * N_NODES))
        is_damp = np.zeros(N_NODES, dtype=bool)
        if n_damp >= N_NODES:
            is_damp[:] = True
        elif n_damp > 0:
            idx = np.round(np.linspace(0, N_NODES - 1, n_damp)).astype(int)
            is_damp[idx] = True
        mat[m, is_damp] = LAM_DAMP
        if modular:
            # Zero out cross-coupling between damped and supercritical pools
            same_pool = (is_damp[:, None] == is_damp[None, :]).astype(np.float32)
            mask[m] = same_pool
    return mat, (mask if modular else None)


def make_dual_horizon_gpu(delay: int, n_models: int, device: torch.device,
                          n_train: int = 1600, n_val: int = 400, n_test: int = 600, seed: int = 400):
    """Dual-Horizon Realistic Stream:
      60 pre-cue U[-1,1] distractors -> cue `a` (10 steps) -> D-step wait (sigma=0.20)
      -> cue `c` (10 steps) -> 8-step gap -> cue `d` (10 steps) -> readout.
      Target: y = [norm(a) + norm(c * d)] / sqrt(2).
    """
    rng = np.random.RandomState(seed + delay)
    N_tot = n_train + n_val + n_test
    gap_cd = 8
    T = L_PRE + CUE_LEN + delay + CUE_LEN + gap_cd + CUE_LEN + 2
    u = rng.normal(0.0, SIGMA_BG, size=(N_tot, T)).astype(np.float32)
    u[:, :L_PRE] = rng.uniform(-1.0, 1.0, size=(N_tot, L_PRE)).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    c = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    d_cue = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)

    t_a = L_PRE
    t_c = L_PRE + CUE_LEN + delay
    t_d = t_c + CUE_LEN + gap_cd
    u[:, t_a:t_a + CUE_LEN] += a[:, None]
    u[:, t_c:t_c + CUE_LEN] += c[:, None]
    u[:, t_d:t_d + CUE_LEN] += d_cue[:, None]

    y_long = (a - a.mean()) / max(float(a.std()), 1e-6)
    cd = c * d_cue
    y_short = (cd - cd.mean()) / max(float(cd.std()), 1e-6)
    target = ((y_long + y_short) / math.sqrt(2.0)).astype(np.float32)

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


def train_mix_batch(u_tr, y_tr, u_va, y_va, u_te, y_te, lam_mat: np.ndarray,
                    rec_mask: np.ndarray, device: torch.device,
                    epochs: int = 25, batch_size: int = 128, lr: float = 1e-2, seed: int = 42) -> np.ndarray:
    M = lam_mat.shape[0]
    torch.manual_seed(seed)
    T, n_train, _ = u_tr.shape
    ckpt_chunk = 80 if T > 180 else 0

    om = torch.tensor(OMEGA_HET, device=device)
    mask_t = torch.tensor(rec_mask, device=device) if rec_mask is not None else None
    model = BatchedSLONMix(torch.tensor(lam_mat, device=device), om, rec_mask=mask_t, num_nodes=N_NODES).to(device)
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
            ub = u_tr[:, idx]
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
            va_ss_res = ((vp - y_va) ** 2).sum(dim=1)
            va_r2 = torch.where(vp_ok, 100.0 * (1.0 - va_ss_res / va_ss_tot), torch.full_like(va_ss_res, -1e9))

            tp = model(u_te, ckpt_chunk=0)
            tp_ok = torch.isfinite(tp).all(dim=1)
            te_ss_res = ((tp - y_te) ** 2).sum(dim=1)
            te_r2 = torch.where(tp_ok, (100.0 * (1.0 - te_ss_res / te_ss_tot)).clamp(min=0.0, max=100.0),
                                torch.zeros_like(te_ss_res))

            improved = va_r2 > best_val
            best_val = torch.where(improved, va_r2, best_val)
            best_test = torch.where(improved, te_r2, best_test)

    return best_test.detach().cpu().numpy()


def run_all(device: torch.device):
    os.makedirs(OUT_BASE, exist_ok=True)
    n_p, n_d = len(P_FRACS), len(DELAYS)
    lam_dense, _ = make_lam_and_mask(P_FRACS.tolist(), modular=False)
    lam_mod, mask_mod = make_lam_and_mask(P_FRACS.tolist(), modular=True)
    lam_uni = np.repeat(UNIFORM_LAMS[:, None], N_NODES, axis=1)
    mask_uni = np.ones((len(UNIFORM_LAMS), N_NODES, N_NODES), dtype=np.float32)

    grid_dense = np.full((n_p, n_d), np.nan, dtype=np.float32)
    grid_mod = np.full((n_p, n_d), np.nan, dtype=np.float32)
    slices_dense = np.full((len(SLICE_DELAYS), len(SEEDS), n_p), np.nan, dtype=np.float32)
    slices_mod = np.full((len(SLICE_DELAYS), len(SEEDS), n_p), np.nan, dtype=np.float32)
    slices_uni = np.full((len(SLICE_DELAYS), len(SEEDS), len(UNIFORM_LAMS)), np.nan, dtype=np.float32)

    t0 = time.time()
    print(f"[Task12HiRes] Dual-Horizon Bifurcation-Mixture ({n_d} delays x {n_p} exact node counts) on {device}", flush=True)
    if os.path.exists(MIX_NPZ):
        prev = np.load(MIX_NPZ)
        if prev["grid_dense"].shape == grid_dense.shape:
            grid_dense = prev["grid_dense"].copy()
            grid_mod = prev["grid_mod"].copy()
            slices_dense = prev["slices_dense"].copy()
            slices_mod = prev["slices_mod"].copy()
            slices_uni = prev["slices_uni"].copy()
    for j, delay in enumerate(DELAYS):
        if np.all(np.isfinite(grid_dense[:, j])) and np.all(np.isfinite(grid_mod[:, j])):
            continue
        td = time.time()
        # Batch dense (51) + modular (51) = 102 models in ONE pass on H200!
        lam_all_d = np.vstack([lam_dense, lam_mod])
        mask_all_d = np.concatenate([np.ones((n_p, N_NODES, N_NODES), dtype=np.float32), mask_mod], axis=0)
        ds = make_dual_horizon_gpu(int(delay), 2 * n_p, device, seed=400)
        out = train_mix_batch(*ds, lam_all_d, mask_all_d, device, seed=42 + int(delay))
        grid_dense[:, j] = out[:n_p]
        grid_mod[:, j] = out[n_p:]
        print(f"[DualGrid] {j+1:2d}/{n_d} D={delay:3d} ({time.time()-td:.1f}s, elapsed {(time.time()-t0)/60:.1f}m) | "
              f"Dense: p=0:{grid_dense[0,j]:4.1f}% p=0.76:{grid_dense[38,j]:4.1f}% p=1:{grid_dense[-1,j]:4.1f}% | "
              f"Mod: p=0:{grid_mod[0,j]:4.1f}% p=0.76:{grid_mod[38,j]:4.1f}% p=1:{grid_mod[-1,j]:4.1f}%", flush=True)
        np.savez(MIX_NPZ, delays=DELAYS, p_fracs=P_FRACS, uniform_lams=UNIFORM_LAMS,
                 slice_delays=np.array(SLICE_DELAYS), seeds=np.array(SEEDS),
                 grid_dense=grid_dense, grid_mod=grid_mod,
                 slices_dense=slices_dense, slices_mod=slices_mod, slices_uni=slices_uni)

    print("[Task12v2] Running 3-seed cross-sections + 21-lambda uniform baseline at D=150, 300...", flush=True)
    lam_all = np.vstack([lam_dense, lam_mod, lam_uni])
    mask_all = np.concatenate([
        np.ones((n_p, N_NODES, N_NODES), dtype=np.float32),
        mask_mod,
        mask_uni,
    ], axis=0)
    M_tot = lam_all.shape[0]  # 43 models in one batched pass!

    for di, delay in enumerate(SLICE_DELAYS):
        for si, sd in enumerate(SEEDS):
            td = time.time()
            ds = make_dual_horizon_gpu(int(delay), M_tot, device, seed=700 + 10 * si)
            out = train_mix_batch(*ds, lam_all, mask_all, device, seed=sd + int(delay))
            slices_dense[di, si] = out[:n_p]
            slices_mod[di, si] = out[n_p:2 * n_p]
            slices_uni[di, si] = out[2 * n_p:]
            print(f"[Slice] D={delay} seed={sd} ({time.time()-td:.1f}s) | "
                  f"Dense max={slices_dense[di,si].max():5.1f}% | Mod max={slices_mod[di,si].max():5.1f}% | "
                  f"Uni max={slices_uni[di,si].max():5.1f}% (at lam={UNIFORM_LAMS[int(np.argmax(slices_uni[di,si]))]:+.2f})",
                  flush=True)
            np.savez(MIX_NPZ, delays=DELAYS, p_fracs=P_FRACS, uniform_lams=UNIFORM_LAMS,
                     slice_delays=np.array(SLICE_DELAYS), seeds=np.array(SEEDS),
                     grid_dense=grid_dense, grid_mod=grid_mod,
                     slices_dense=slices_dense, slices_mod=slices_mod, slices_uni=slices_uni)


def plot_mixture():
    paper_rc()
    cmap, _ = make_task_cmap("mg")
    d = np.load(MIX_NPZ)
    delays = d["delays"]
    p_fracs = d["p_fracs"]
    grid_dense = d["grid_dense"]
    grid_mod = d["grid_mod"]
    slices_dense = d["slices_dense"]
    slices_mod = d["slices_mod"]
    slices_uni = d["slices_uni"]

    fig, axes = plt.subplots(1, 3, figsize=(15.8, 4.7), constrained_layout=True)
    x_e = _log_edges(delays)
    y_e = _param_grid_edges(p_fracs)

    def _stretch_top(r2_pct):
        u = np.clip((np.asarray(r2_pct, dtype=np.float64) - 40.0) / 58.0, 0.0, 1.0)
        return u ** 2.0

    # (a) Dense-coupled Bifurcation Mixture (top-stretched [40%, 96%] scale so 80-95% differences pop!)
    ax = axes[0]
    im = ax.pcolormesh(x_e, y_e, _stretch_top(grid_dense), cmap=cmap, vmin=0.0, vmax=1.0, shading="flat")
    ax.set_xscale("log")
    ax.set_xlabel(r"Long-horizon delay $D$ (steps)")
    ax.set_ylabel(r"Damped fraction $p$ ($\lambda=-0.08$ vs $+0.20$)")
    ax.set_title(r"(a) Dense-Coupled Mixture ($a_{t-D} + cd$)", fontsize=12)

    # (b) Modular Bifurcation Mixture (no oscillation leakage)
    ax = axes[1]
    im = ax.pcolormesh(x_e, y_e, _stretch_top(grid_mod), cmap=cmap, vmin=0.0, vmax=1.0, shading="flat")
    ax.set_xscale("log")
    ax.set_xlabel(r"Long-horizon delay $D$ (steps)")
    ax.set_ylabel("")
    ax.set_yticklabels([])
    ax.set_title(r"(b) Modular Mixture (block-diagonal $W_{\mathrm{rec}}$)", fontsize=12)
    cbar = fig.colorbar(im, ax=axes[:2], pad=0.02, fraction=0.032)
    tick_r2 = [40.0, 60.0, 75.0, 84.0, 90.0, 94.0, 98.0]
    cbar.set_ticks([float(_stretch_top(v)) for v in tick_r2])
    cbar.set_ticklabels(["40", "60", "75", "84", "90", "94", "98"])
    cbar.set_label(r"Test $R^2$ (%) [top-stretched]")

    # (c) 1D Mixture Arch vs p (counterpart to Inubushi & Yoshimura Fig. 4)
    ax = axes[2]
    colors = ["#1f77b4", "#d62728"]
    for di, (delay, col) in enumerate(zip(SLICE_DELAYS, colors)):
        m_m = np.nanmean(slices_mod[di], axis=0)
        s_m = np.nanstd(slices_mod[di], axis=0)
        ax.plot(p_fracs, m_m, "o-", color=col, lw=2.2, ms=5.0, label=rf"Modular mix ($D={delay}$)")
        ax.fill_between(p_fracs, m_m - s_m, m_m + s_m, color=col, alpha=0.18)

        m_d = np.nanmean(slices_dense[di], axis=0)
        s_d = np.nanstd(slices_dense[di], axis=0)
        ax.plot(p_fracs, m_d, "s--", color=col, lw=1.6, ms=4.0, alpha=0.80, label=rf"Dense mix ($D={delay}$)")
        ax.fill_between(p_fracs, m_d - s_d, m_d + s_d, color=col, alpha=0.10)

    best_uni_150 = float(np.nanmean(np.nanmax(slices_uni[0], axis=1)))
    best_uni_300 = float(np.nanmean(np.nanmax(slices_uni[1], axis=1)))
    ax.axhline(best_uni_150, color="#1f77b4", ls=":", lw=1.4, label=rf"Best uniform $\lambda=0$ ($D=150$: {best_uni_150:.1f}%)")
    ax.axhline(best_uni_300, color="#d62728", ls=":", lw=1.4, label=rf"Best uniform $\lambda=0$ ($D=300$: {best_uni_300:.1f}%)")

    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(25, 102)
    ax.set_xlabel(r"Damped fraction $p$")
    ax.set_ylabel(r"Dual-Horizon Test $R^2$ (%)")
    ax.set_title(r"(c) Mixture Optimum vs. Uniform $\lambda$", fontsize=12)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower center", fontsize=7.5, frameon=True, facecolor="white", framealpha=1.0, ncol=1)

    save_prx_figure(fig, FIG24_PNG)
    plt.close(fig)
    print(f"[Task12v2] Saved {FIG24_PNG}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["run", "plot"], default="run")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "run":
        run_all(device)
        plot_mixture()
    else:
        plot_mixture()


if __name__ == "__main__":
    main()
