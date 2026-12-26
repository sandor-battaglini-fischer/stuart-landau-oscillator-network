"""Phase 3.6b: Clean Underdamped Van der Pol Universality Slice (D=100, omega_i in [0.5, 1.0], substeps=4).

Uses omega_i in [0.50, 1.00] so that for all lambda in [-0.30, +0.50], |lambda| < omega_i
(always underdamped spiral for lambda < 0, matching Stuart-Landau's linear decay rate lam,
never entering the overdamped real-eigenvalue regime), and 4 RK4 substeps (h=0.25) so zero
numerical divergences occur across the supercritical relaxation-oscillation regime.

Saves to beyond_ipc/results/phase3/vdp_clean.npz and plots fig_p3_6b_vdp_clean.png.
"""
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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from beyond_ipc.common.slon_gpu import (
    ALPHA_DEFAULT,
    GAMMA_REAL_DEFAULT,
    N_NODES_DEFAULT,
    BatchedSLON,
    make_cue_dataset,
    train_batched_slon,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase3")
OUT_NPZ = os.path.join(OUT_DIR, "vdp_clean.npz")
OUT_PNG = os.path.join(OUT_DIR, "fig_p3_6b_vdp_clean.png")

DELAY = 100
LAMS = np.linspace(-0.25, 0.50, 26, dtype=np.float32)
OMEGA_VDP = np.linspace(0.50, 1.00, N_NODES_DEFAULT, dtype=np.float32)
N_SEEDS = 3
BETA_VDP = 4.0 * abs(GAMMA_REAL_DEFAULT)  # 0.40


def _vdp_step_eager(x, y, i2h_t, w_rr, w_ir, b_rec, lam, omega, alpha: float, gain_rec: float, beta: float):
    h = 0.25
    half_h = 0.125
    sixth_h = h / 6.0

    def rhs(px, py):
        rec = torch.bmm(px, w_rr) + torch.bmm(py, w_ir) + b_rec
        f = alpha * torch.tanh(i2h_t + gain_rec * rec)
        dx = omega * py + f
        dy = -omega * px + (2.0 * lam - beta * px * px) * py
        return dx, dy

    for _ in range(4):
        k1x, k1y = rhs(x, y)
        k2x, k2y = rhs(x + half_h * k1x, y + half_h * k1y)
        k3x, k3y = rhs(x + half_h * k2x, y + half_h * k2y)
        k4x, k4y = rhs(x + h * k3x, y + h * k3y)
        x = x + sixth_h * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        y = y + sixth_h * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
    return x, y


try:
    _vdp_step = torch.compile(_vdp_step_eager, dynamic=True)
except Exception:
    _vdp_step = _vdp_step_eager


class BatchedVanDerPolClean(nn.Module):
    def __init__(self, lam_vec: torch.Tensor, omega_vec: torch.Tensor, num_nodes: int = N_NODES_DEFAULT):
        super().__init__()
        self.M = lam_vec.numel()
        self.N = num_nodes
        self.gain_rec = 1.0 / math.sqrt(num_nodes)
        self.register_buffer("lam", lam_vec.view(self.M, 1, 1).float())
        self.register_buffer("omega", omega_vec.view(1, 1, num_nodes).float())

        b_in_bound = 1.0
        b_rec_bound = 1.0 / math.sqrt(2 * num_nodes)
        self.w_in = nn.Parameter(torch.empty(self.M, 1, num_nodes).uniform_(-b_in_bound, b_in_bound))
        self.b_in = nn.Parameter(torch.empty(self.M, 1, num_nodes).uniform_(-b_in_bound, b_in_bound))
        self.w_rr = nn.Parameter(torch.empty(self.M, num_nodes, num_nodes).uniform_(-b_rec_bound, b_rec_bound))
        self.w_ir = nn.Parameter(torch.empty(self.M, num_nodes, num_nodes).uniform_(-b_rec_bound, b_rec_bound))
        self.b_rec = nn.Parameter(torch.empty(self.M, 1, num_nodes).uniform_(-b_rec_bound, b_rec_bound))
        self.w_out_r = nn.Parameter(torch.empty(self.M, num_nodes, 1).uniform_(-b_rec_bound, b_rec_bound))
        self.w_out_i = nn.Parameter(torch.empty(self.M, num_nodes, 1).uniform_(-b_rec_bound, b_rec_bound))
        self.b_out = nn.Parameter(torch.empty(self.M, 1, 1).uniform_(-b_rec_bound, b_rec_bound))

    def forward(self, u_seq: torch.Tensor, ckpt_chunk: int = 0) -> torch.Tensor:
        T, B, _ = u_seq.shape
        x = torch.zeros(self.M, B, self.N, device=u_seq.device, dtype=u_seq.dtype)
        y = torch.zeros(self.M, B, self.N, device=u_seq.device, dtype=u_seq.dtype)
        i2h = u_seq.unsqueeze(1) * self.w_in.unsqueeze(0) + self.b_in.unsqueeze(0)
        for t in range(T):
            x, y = _vdp_step(
                x, y, i2h[t], self.w_rr, self.w_ir, self.b_rec,
                self.lam, self.omega, ALPHA_DEFAULT, self.gain_rec, BETA_VDP,
            )
        out = torch.bmm(x, self.w_out_r) + torch.bmm(y, self.w_out_i) + self.b_out
        return out.squeeze(-1)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    lam_one = np.repeat(LAMS, N_SEEDS)
    M_one = len(lam_one)
    lam_both = np.concatenate([lam_one, lam_one])
    om_t = torch.tensor(OMEGA_VDP, device=device)

    u_tr, y_tr_lin, u_va, y_va_lin, u_te, y_te_lin = make_cue_dataset(DELAY, "d1_lin", M_one, device, seed=0)
    _, y_tr_nl, _, y_va_nl, _, y_te_nl = make_cue_dataset(DELAY, "d2_bilin", M_one, device, seed=0)
    y_tr = torch.cat([y_tr_lin, y_tr_nl], dim=0)
    y_va = torch.cat([y_va_lin, y_va_nl], dim=0)
    y_te = torch.cat([y_te_lin, y_te_nl], dim=0)

    torch.manual_seed(555)
    vdp = BatchedVanDerPolClean(torch.tensor(lam_both, device=device), om_t).to(device)
    r2_vdp, div_vdp = train_batched_slon(vdp, u_tr, y_tr, u_va, y_va, u_te, y_te, epochs=25, batch_size=128, lr=1e-2)
    vdp_lin = r2_vdp[:M_one].reshape(len(LAMS), N_SEEDS)
    vdp_nl = r2_vdp[M_one:].reshape(len(LAMS), N_SEEDS)

    torch.manual_seed(555)
    slon = BatchedSLON(torch.tensor(lam_both, device=device), om_t).to(device)
    r2_sl, div_sl = train_batched_slon(slon, u_tr, y_tr, u_va, y_va, u_te, y_te, epochs=25, batch_size=128, lr=1e-2)
    sl_lin = r2_sl[:M_one].reshape(len(LAMS), N_SEEDS)
    sl_nl = r2_sl[M_one:].reshape(len(LAMS), N_SEEDS)

    print(f"[Phase 3.6b Clean VdP] ({time.time()-t0:.1f}s) div_vdp={int(div_vdp.sum())}, div_sl={int(div_sl.sum())}", flush=True)
    for lv in [-0.15, -0.05, 0.0, 0.10, 0.25, 0.45]:
        i = int(np.argmin(np.abs(LAMS - lv)))
        print(
            f"  lam={LAMS[i]:+5.2f} | SL Lin={sl_lin[i].mean():5.1f}% NL={sl_nl[i].mean():5.1f}% "
            f"| VdP Lin={vdp_lin[i].mean():5.1f}% NL={vdp_nl[i].mean():5.1f}%",
            flush=True,
        )

    np.savez(OUT_NPZ, delay=DELAY, lams=LAMS, omega=OMEGA_VDP,
             vdp_lin=vdp_lin, vdp_nl=vdp_nl, sl_lin=sl_lin, sl_nl=sl_nl)

    fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
    ax.plot(LAMS, sl_lin.mean(axis=1), "-o", color="#1f77b4", ms=3.5, lw=2.0, label="Stuart–Landau Linear")
    ax.plot(LAMS, sl_nl.mean(axis=1), "-s", color="#d62728", ms=3.5, lw=2.0, label="Stuart–Landau Nonlinear")
    ax.plot(LAMS, vdp_lin.mean(axis=1), "--o", color="#17becf", ms=3.5, lw=2.0, label="Van der Pol Linear")
    ax.plot(LAMS, vdp_nl.mean(axis=1), "--s", color="#ff7f0e", ms=3.5, lw=2.0, label="Van der Pol Nonlinear")
    ax.axvline(0.0, color="black", lw=1.0, ls=":", alpha=0.6)
    ax.set_xlabel(r"Hopf bifurcation parameter $\lambda$")
    ax.set_ylabel(r"Test $R^2$ (%)")
    ax.set_title(r"Hopf Universality: Van der Pol vs. Stuart–Landau ($D=100, \omega_i \in [0.5, 1.0]$)")
    ax.set_ylim(-2, 104)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    ax.grid(True, alpha=0.25)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[Phase 3.6b] Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
