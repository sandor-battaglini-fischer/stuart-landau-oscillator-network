"""Phase 3.4: Fixed Reservoir (Ridge Readout) vs BPTT + Adjoint BPTT Gradient Norm Duality.

Part A: Coarse (D, lambda) Linear and Nonlinear atlases for a FIXED random reservoir
        (W_in, W_rec frozen; linear ridge readout trained analytically on GPU) across
        16 log-spaced delays D in [10, 300] x 40 lambdas in [-0.60, +1.00] (3 seeds).
        Directly separates intrinsic Hopf dynamics from BPTT weight optimization.
Part B: Exact BPTT adjoint gradient norm ||dL / dz(t)|| as a function of backward lag
        Delta = T - t in [0, 100] at D = 100 across lambda in [-0.20, +0.40], decomposed
        into radial |g_r(t)| and angular |g_theta(t)| components in the co-rotating frame.
        Directly validates Proposition 2 (Forward-Backward Gradient Duality).

Saves to beyond_ipc/results/phase3/reservoir_and_grads.npz and plots fig_p3_4_reservoir_grads.png.
"""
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

from beyond_ipc.common.slon_gpu import (
    N_NODES_DEFAULT,
    OMEGA_HET_DEFAULT,
    BatchedSLON,
    make_cue_dataset,
    unique_log_delays,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase3")
OUT_NPZ = os.path.join(OUT_DIR, "reservoir_and_grads.npz")
OUT_PNG = os.path.join(OUT_DIR, "fig_p3_4_reservoir_grads.png")

DELAYS = unique_log_delays(10, 300, 16)
LAMS_RES = np.linspace(-0.60, 1.00, 40, dtype=np.float32)
N_SEEDS = 3

LAMS_GRAD = np.array([-0.20, -0.10, -0.05, 0.00, 0.05, 0.10, 0.20, 0.40], dtype=np.float32)


@torch.no_grad()
def eval_fixed_reservoir_ridge(delay: int, lams: np.ndarray, omega_t: torch.Tensor, device: torch.device):
    """Evaluate fixed-weight SLON + ridge readout for d1_lin and d2_bilin simultaneously."""
    lam_rep = np.repeat(lams, N_SEEDS)
    M = len(lam_rep)
    u_tr, y_tr_lin, _, _, u_te, y_te_lin = make_cue_dataset(delay, "d1_lin", M, device, n_train=2000, n_val=200, n_test=600, seed=0)
    _, y_tr_nl, _, _, _, y_te_nl = make_cue_dataset(delay, "d2_bilin", M, device, n_train=2000, n_val=200, n_test=600, seed=0)

    torch.manual_seed(42 + delay)
    model = BatchedSLON(torch.tensor(lam_rep, device=device), omega_t, num_nodes=N_NODES_DEFAULT).to(device)
    model.eval()

    def collect_states(u_seq):
        T, B, _ = u_seq.shape
        zr = torch.zeros(M, B, N_NODES_DEFAULT, device=device)
        zi = torch.zeros(M, B, N_NODES_DEFAULT, device=device)
        i2h = u_seq.unsqueeze(1) * model.w_in.unsqueeze(0) + model.b_in.unsqueeze(0)
        for t in range(T):
            zr, zi = model.step(zr, zi, i2h[t])
        ones = torch.ones(M, B, 1, device=device)
        return torch.cat([zr, zi, ones], dim=-1)  # (M, B, 2N+1)

    X_tr = collect_states(u_tr).double()
    X_te = collect_states(u_te).double()
    D_feat = X_tr.shape[-1]
    eye = torch.eye(D_feat, device=device, dtype=torch.float64).unsqueeze(0)

    # Solve ridge regression for both targets simultaneously: Y_tr has shape (M, B, 2)
    Y_tr = torch.stack([y_tr_lin.double(), y_tr_nl.double()], dim=-1)
    Y_te = torch.stack([y_te_lin.double(), y_te_nl.double()], dim=-1)

    XtX = torch.bmm(X_tr.transpose(1, 2), X_tr) + 1e-4 * eye
    XtY = torch.bmm(X_tr.transpose(1, 2), Y_tr)
    W = torch.linalg.solve(XtX, XtY)  # (M, 2N+1, 2)
    pred = torch.bmm(X_te, W)  # (M, B_te, 2)

    ss_res = ((pred - Y_te) ** 2).sum(dim=1)  # (M, 2)
    ss_tot = ((Y_te - Y_te.mean(dim=1, keepdim=True)) ** 2).sum(dim=1).clamp(min=1e-12)
    r2 = (100.0 * (1.0 - ss_res / ss_tot)).clamp(min=0.0, max=100.0).float().cpu().numpy()
    r2 = r2.reshape(len(lams), N_SEEDS, 2).mean(axis=1)  # (n_l, 2)
    return r2[:, 0], r2[:, 1]


def measure_bptt_gradient_norms(lams: np.ndarray, omega_t: torch.Tensor, device: torch.device, delay: int = 100):
    """Measure ||dL/dz(t)|| decomposed into radial |g_r(t)| and angular |g_theta(t)| across backward lag."""
    lam_rep = np.repeat(lams, N_SEEDS)
    M = len(lam_rep)
    u_tr, y_tr, _, _, _, _ = make_cue_dataset(delay, "d1_lin", M, device, n_train=128, n_val=32, n_test=32, seed=7)
    T, B, _ = u_tr.shape

    torch.manual_seed(999)
    model = BatchedSLON(torch.tensor(lam_rep, device=device), omega_t, num_nodes=N_NODES_DEFAULT).to(device)

    # Burn-in 200 steps of autonomous dynamics for supercritical nodes so they start on the limit cycle
    with torch.no_grad():
        zr0 = 0.25 * torch.randn(M, B, N_NODES_DEFAULT, device=device)
        zi0 = 0.25 * torch.randn(M, B, N_NODES_DEFAULT, device=device)
        zero_in = model.b_in.expand(M, B, N_NODES_DEFAULT)
        for _ in range(200):
            zr0, zi0 = model.step(zr0, zi0, zero_in)

    zr = zr0.detach().requires_grad_(True)
    zi = zi0.detach().requires_grad_(True)
    i2h = u_tr.unsqueeze(1) * model.w_in.unsqueeze(0) + model.b_in.unsqueeze(0)

    zr_hist, zi_hist = [], []
    for t in range(T):
        zr, zi = model.step(zr, zi, i2h[t])
        zr.retain_grad()
        zi.retain_grad()
        zr_hist.append(zr)
        zi_hist.append(zi)

    out = (torch.bmm(zr, model.w_out_r) + torch.bmm(zi, model.w_out_i) + model.b_out).squeeze(-1)
    loss = ((out - y_tr) ** 2).mean(dim=1).sum()
    loss.backward()

    g_tot = np.zeros((len(lams), T), dtype=np.float32)
    g_rad = np.zeros((len(lams), T), dtype=np.float32)
    g_ang = np.zeros((len(lams), T), dtype=np.float32)

    with torch.no_grad():
        for t in range(T):
            xr = zr_hist[t].detach()
            xi = zi_hist[t].detach()
            gr = zr_hist[t].grad.detach()
            gi = zi_hist[t].grad.detach()
            r = torch.sqrt(xr * xr + xi * xi).clamp(min=1e-12)
            er_x, er_y = xr / r, xi / r
            et_x, et_y = -xi / r, xr / r

            proj_r = (gr * er_x + gi * er_y).abs().mean(dim=(1, 2))  # (M,)
            proj_t = (gr * et_x + gi * et_y).abs().mean(dim=(1, 2))  # (M,)
            tot = torch.sqrt(gr * gr + gi * gi).mean(dim=(1, 2))     # (M,)

            g_tot[:, t] = tot.view(len(lams), N_SEEDS).mean(dim=1).cpu().numpy()
            g_rad[:, t] = proj_r.view(len(lams), N_SEEDS).mean(dim=1).cpu().numpy()
            g_ang[:, t] = proj_t.view(len(lams), N_SEEDS).mean(dim=1).cpu().numpy()

    return g_tot, g_rad, g_ang


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    omega_t = torch.tensor(OMEGA_HET_DEFAULT, device=device)

    print(f"[Phase 3.4 Part A] Fixed Reservoir Ridge: {len(DELAYS)} delays x {len(LAMS_RES)} lams x {N_SEEDS} seeds", flush=True)
    grid_lin = np.zeros((len(LAMS_RES), len(DELAYS)), dtype=np.float32)
    grid_nl = np.zeros((len(LAMS_RES), len(DELAYS)), dtype=np.float32)
    for j, d in enumerate(DELAYS):
        r2_lin, r2_nl = eval_fixed_reservoir_ridge(int(d), LAMS_RES, omega_t, device)
        grid_lin[:, j] = r2_lin
        grid_nl[:, j] = r2_nl
    d100_idx = int(np.argmin(np.abs(np.array(DELAYS) - 100)))
    print(f"  Fixed Reservoir at D={DELAYS[d100_idx]}: max Lin={grid_lin[:, d100_idx].max():.1f}%, max NL={grid_nl[:, d100_idx].max():.1f}%", flush=True)

    print(f"[Phase 3.4 Part B] BPTT Adjoint Gradient Norms at D=100 across {len(LAMS_GRAD)} lambdas", flush=True)
    g_tot, g_rad, g_ang = measure_bptt_gradient_norms(LAMS_GRAD, omega_t, device, delay=100)
    T = g_tot.shape[1]
    for i, lv in enumerate(LAMS_GRAD):
        ratio_tot = g_tot[i, T - 100] / max(g_tot[i, T - 2], 1e-30)
        ratio_rad = g_rad[i, T - 100] / max(g_rad[i, T - 2], 1e-30)
        ratio_ang = g_ang[i, T - 100] / max(g_ang[i, T - 2], 1e-30)
        print(f"  lam={lv:+5.2f} | g(T-100)/g(T-2): tot={ratio_tot:.3e}, rad={ratio_rad:.3e}, ang={ratio_ang:.3e}", flush=True)

    np.savez(
        OUT_NPZ,
        delays=np.array(DELAYS, dtype=np.int32),
        lams_res=LAMS_RES,
        res_lin=grid_lin,
        res_nl=grid_nl,
        lams_grad=LAMS_GRAD,
        g_tot=g_tot,
        g_rad=g_rad,
        g_ang=g_ang,
    )
    print(f"[Phase 3.4] Saved {OUT_NPZ} ({time.time()-t0:.1f}s)", flush=True)

    # Diagnostic 3-panel plot
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4), constrained_layout=True)
    ds_arr = np.array(DELAYS, dtype=np.float32)

    for ax, g, title in [
        (axes[0], grid_lin, r"(a) Fixed Reservoir Ridge: Linear ($y=a$)"),
        (axes[1], grid_nl, r"(b) Fixed Reservoir Ridge: Nonlinear ($y=\sqrt{3}\,ab$)"),
    ]:
        im = ax.pcolormesh(ds_arr, LAMS_RES, g, cmap="inferno", vmin=0, vmax=100, shading="nearest")
        ax.axhline(0.0, color="white", lw=1.1)
        ax.set_xscale("log")
        ax.set_xlabel(r"Delay $D$ (steps)")
        ax.set_ylabel(r"Bifurcation parameter $\lambda$")
        ax.set_title(title)
    fig.colorbar(im, ax=[axes[0], axes[1]], pad=0.02, fraction=0.03, label=r"Test $R^2$ (%)")

    ax = axes[2]
    lags = np.arange(T)[::-1]  # backward lag Delta = T - 1 - t
    cmap_g = plt.cm.coolwarm(np.linspace(0.05, 0.95, len(LAMS_GRAD)))
    for i, lv in enumerate(LAMS_GRAD):
        norm_ang = g_ang[i] / max(g_ang[i, -1], 1e-30)
        norm_rad = g_rad[i] / max(g_rad[i, -1], 1e-30)
        ax.semilogy(lags, norm_ang, "-", color=cmap_g[i], lw=1.8, label=rf"$\lambda={lv:+.2f}$ ($\theta$)")
        if lv > 0.04:
            ax.semilogy(lags, norm_rad, "--", color=cmap_g[i], lw=1.1, alpha=0.65)
    ax.set_xlabel(r"Backward lag $\Delta = T - t$")
    ax.set_ylabel(r"Normalized gradient $|g(T-\Delta)| / |g(T)|$")
    ax.set_title(r"(c) BPTT Gradient Duality (solid: $\theta$, dashed: $r$)")
    ax.set_ylim(1e-8, 5.0)
    ax.set_xlim(0, 100)
    ax.legend(loc="lower left", fontsize=7.0, ncol=2, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[Phase 3.4] Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
