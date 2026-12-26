"""Phase 3.6: Universality Check Beyond Stuart-Landau (Van der Pol Oscillator) + N-Scaling (N = 10, 50, 200).

Part A (Van der Pol Universality):
  Coupled N=50 heterogeneous Van der Pol network (non-normal-form supercritical Hopf bifurcation):
    dx/dt = omega * y + f(t)
    dy/dt = -omega * x + 2*lam*(1 - (2/r_scale^2)*x^2)*y  [Wait: for lam<0, use damped + cubic friction]
  Specifically, the smooth supercritical Hopf form of Van der Pol / Rayleigh-Van der Pol:
    dx/dt = omega * y + f(t)
    dy/dt = -omega * x + (2*lam - beta * x^2) * y
  Notice:
    - For lam < 0: origin is a stable spiral with linear decay rate lam (eigenvalues lam +- i*omega)!
    - At lam = 0: exact supercritical Hopf bifurcation!
    - For lam > 0: limit cycle of amplitude A = 2*sqrt(2*lam/beta) (matching Stuart-Landau r* = sqrt(lam/|gamma_r|)
      when beta = 4*|gamma_r| = 0.40!), non-circular/relaxation waveform, non-normal-form!
  Tests a vertical slice at D=100 across lam in [-0.30, +0.80] (30 lams x 3 seeds) for both
  Linear (y=a) and Nonlinear (y=sqrt(3)*a*b), proving the two-sided computing corridor is universal!

Part B (N-Scaling Check):
  Standard SLON at D=100 across lam in [-0.30, +0.80] (30 lams x 3 seeds) for N in {10, 50, 200}
  on both Linear and Nonlinear tasks, confirming Proposition 3's scaling with N.

Saves to beyond_ipc/results/phase3/universality_and_N.npz and plots fig_p3_6_universality_N.png.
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
    OMEGA_HET_DEFAULT,
    BatchedSLON,
    make_cue_dataset,
    train_batched_slon,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase3")
OUT_NPZ = os.path.join(OUT_DIR, "universality_and_N.npz")
OUT_PNG = os.path.join(OUT_DIR, "fig_p3_6_universality_N.png")

DELAY = 100
LAMS = np.linspace(-0.30, 0.80, 30, dtype=np.float32)
N_SEEDS = 3
BETA_VDP = 4.0 * abs(GAMMA_REAL_DEFAULT)  # 0.40 -> matches SL limit-cycle amplitude scale


def _vdp_rk4_eager(x, y, i2h_t, w_rr, w_ir, b_rec, lam, omega, alpha: float, gain_rec: float, beta: float):
    """2-substep RK4 (h=0.5) for Van der Pol network: dx = omega*y + f, dy = -omega*x + (2*lam - beta*x^2)*y."""
    h = 0.5
    half_h = 0.25
    sixth_h = h / 6.0

    def rhs(px, py):
        rec = torch.bmm(px, w_rr) + torch.bmm(py, w_ir) + b_rec
        f = alpha * torch.tanh(i2h_t + gain_rec * rec)
        dx = omega * py + f
        dy = -omega * px + (2.0 * lam - beta * px * px) * py
        return dx, dy

    for _ in range(2):
        k1x, k1y = rhs(x, y)
        k2x, k2y = rhs(x + half_h * k1x, y + half_h * k1y)
        k3x, k3y = rhs(x + half_h * k2x, y + half_h * k2y)
        k4x, k4y = rhs(x + h * k3x, y + h * k3y)
        x = x + sixth_h * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
        y = y + sixth_h * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
    return x, y


try:
    _vdp_rk4 = torch.compile(_vdp_rk4_eager, dynamic=True)
except Exception:
    _vdp_rk4 = _vdp_rk4_eager


class BatchedVanDerPol(nn.Module):
    """Batched coupled Van der Pol oscillator network (non-normal-form supercritical Hopf)."""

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
            x, y = _vdp_rk4(
                x, y, i2h[t], self.w_rr, self.w_ir, self.b_rec,
                self.lam, self.omega, ALPHA_DEFAULT, self.gain_rec, BETA_VDP,
            )
        out = torch.bmm(x, self.w_out_r) + torch.bmm(y, self.w_out_i) + self.b_out
        return out.squeeze(-1)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    out = {"delay": DELAY, "lams": LAMS, "n_seeds": N_SEEDS}

    lam_one = np.repeat(LAMS, N_SEEDS)
    M_one = len(lam_one)
    lam_both = np.concatenate([lam_one, lam_one])

    u_tr, y_tr_lin, u_va, y_va_lin, u_te, y_te_lin = make_cue_dataset(DELAY, "d1_lin", M_one, device, seed=0)
    _, y_tr_nl, _, y_va_nl, _, y_te_nl = make_cue_dataset(DELAY, "d2_bilin", M_one, device, seed=0)
    y_tr = torch.cat([y_tr_lin, y_tr_nl], dim=0)
    y_va = torch.cat([y_va_lin, y_va_nl], dim=0)
    y_te = torch.cat([y_te_lin, y_te_nl], dim=0)

    # Part A: Van der Pol (N=50)
    print(f"[Phase 3.6 Part A] Van der Pol Universality (N=50, D={DELAY}, {len(LAMS)} lams x {N_SEEDS} seeds)", flush=True)
    ts = time.time()
    torch.manual_seed(555)
    vdp = BatchedVanDerPol(torch.tensor(lam_both, device=device), torch.tensor(OMEGA_HET_DEFAULT, device=device)).to(device)
    r2_vdp, div_vdp = train_batched_slon(vdp, u_tr, y_tr, u_va, y_va, u_te, y_te, epochs=25, batch_size=128, lr=1e-2)
    vdp_lin = r2_vdp[:M_one].reshape(len(LAMS), N_SEEDS)
    vdp_nl = r2_vdp[M_one:].reshape(len(LAMS), N_SEEDS)
    out["vdp_lin"] = vdp_lin
    out["vdp_nl"] = vdp_nl
    print(
        f"  Van der Pol ({time.time()-ts:.1f}s, div={int(div_vdp.sum())}): "
        f"Lin(lam=0.0/0.2/0.6)={vdp_lin[np.argmin(np.abs(LAMS)),:].mean():.1f}/"
        f"{vdp_lin[np.argmin(np.abs(LAMS-0.2)),:].mean():.1f}/{vdp_lin[np.argmin(np.abs(LAMS-0.6)),:].mean():.1f}% | "
        f"NL(lam=0.0/0.2/0.6)={vdp_nl[np.argmin(np.abs(LAMS)),:].mean():.1f}/"
        f"{vdp_nl[np.argmin(np.abs(LAMS-0.2)),:].mean():.1f}/{vdp_nl[np.argmin(np.abs(LAMS-0.6)),:].mean():.1f}%",
        flush=True,
    )

    # Part B: N-scaling for SLON (N in {10, 50, 200})
    N_list = [10, 50, 200]
    out["N_list"] = np.array(N_list, dtype=np.int32)
    print(f"\n[Phase 3.6 Part B] SLON Size Scaling N in {N_list} (D={DELAY})", flush=True)
    for N_val in N_list:
        ts = time.time()
        om_n = torch.tensor(np.linspace(0.05, 0.50, N_val, dtype=np.float32), device=device)
        torch.manual_seed(666 + N_val)
        slon = BatchedSLON(torch.tensor(lam_both, device=device), om_n, num_nodes=N_val).to(device)
        ckpt_chunk = 35 if N_val >= 200 else 0
        r2_n, _ = train_batched_slon(slon, u_tr, y_tr, u_va, y_va, u_te, y_te,
                                     epochs=25, batch_size=128, lr=1e-2, ckpt_chunk=ckpt_chunk)
        n_lin = r2_n[:M_one].reshape(len(LAMS), N_SEEDS)
        n_nl = r2_n[M_one:].reshape(len(LAMS), N_SEEDS)
        out[f"slon_N{N_val}_lin"] = n_lin
        out[f"slon_N{N_val}_nl"] = n_nl
        print(
            f"  SLON N={N_val:3d} ({time.time()-ts:.1f}s): "
            f"Lin(lam=-0.05/0.0/0.6)={n_lin[np.argmin(np.abs(LAMS+0.05)),:].mean():.1f}/"
            f"{n_lin[np.argmin(np.abs(LAMS)),:].mean():.1f}/{n_lin[np.argmin(np.abs(LAMS-0.6)),:].mean():.1f}% | "
            f"NL(lam=0.0/0.2/0.6)={n_nl[np.argmin(np.abs(LAMS)),:].mean():.1f}/"
            f"{n_nl[np.argmin(np.abs(LAMS-0.2)),:].mean():.1f}/{n_nl[np.argmin(np.abs(LAMS-0.6)),:].mean():.1f}%",
            flush=True,
        )

    np.savez(OUT_NPZ, **out)
    print(f"\n[Phase 3.6] Saved {OUT_NPZ} (total {(time.time()-t0)/60:.2f} min)", flush=True)

    # Diagnostic 2-panel plot
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True, constrained_layout=True)

    # (a) Van der Pol vs Stuart-Landau (N=50)
    ax = axes[0]
    ax.plot(LAMS, out["slon_N50_lin"].mean(axis=1), "-o", color="#1f77b4", ms=3.5, lw=2.0, label="SLON Linear ($N=50$)")
    ax.plot(LAMS, out["slon_N50_nl"].mean(axis=1), "-s", color="#d62728", ms=3.5, lw=2.0, label="SLON Nonlinear ($N=50$)")
    ax.plot(LAMS, vdp_lin.mean(axis=1), "--o", color="#17becf", ms=3.5, lw=1.8, label="Van der Pol Linear ($N=50$)")
    ax.plot(LAMS, vdp_nl.mean(axis=1), "--s", color="#ff7f0e", ms=3.5, lw=1.8, label="Van der Pol Nonlinear ($N=50$)")
    ax.axvline(0.0, color="black", lw=1.0, ls=":", alpha=0.6)
    ax.set_xlabel(r"Hopf bifurcation parameter $\lambda$")
    ax.set_ylabel(r"Test $R^2$ (%)")
    ax.set_title(r"(a) Universality: Van der Pol vs. Stuart–Landau ($D=100$)")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    # (b) N-scaling (N = 10, 50, 200)
    ax = axes[1]
    n_colors = {10: "#2ca02c", 50: "#1f77b4", 200: "#9467bd"}
    for N_val in N_list:
        ax.plot(LAMS, out[f"slon_N{N_val}_lin"].mean(axis=1), "-o", color=n_colors[N_val], ms=3.2, lw=1.8,
                label=rf"Linear ($N={N_val}$)")
        ax.plot(LAMS, out[f"slon_N{N_val}_nl"].mean(axis=1), "--s", color=n_colors[N_val], ms=3.2, lw=1.8,
                label=rf"Nonlinear ($N={N_val}$)")
    ax.axvline(0.0, color="black", lw=1.0, ls=":", alpha=0.6)
    ax.set_xlabel(r"Bifurcation parameter $\lambda$")
    ax.set_title(r"(b) Network Size Scaling ($N \in \{10, 50, 200\}$, $D=100$)")
    ax.legend(loc="lower right", fontsize=8.0, ncol=2, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[Phase 3.6] Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
