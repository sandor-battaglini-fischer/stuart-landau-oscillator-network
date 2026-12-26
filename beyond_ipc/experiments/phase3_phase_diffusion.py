"""Phase 3.5: Direct Empirical Phase-Variance Collapse Var(Delta theta(D)) vs Proposition 6.

Directly measures the unwrapped phase variance Var(theta(D) - theta_0(D)) of uncoupled
supercritical Stuart-Landau oscillators driven by additive noise f(t) = alpha * tanh(u(t)),
u(t) ~ N(0, sigma_bg^2), across:
  - Shear gamma_imag in [-0.30, +0.30] (13 values)
  - Noise sigma_bg in [0.02, 1.00] (12 log-spaced values)
  - Bifurcation lambda in {0.05, 0.10, 0.20, 0.40}
  - Delay D in [1, 500]

Compares directly with the zero-parameter stochastic phase reduction law (Proposition 6):
  Var(Delta theta(D)) / D = [alpha^2 * Var(tanh(u)) / (2 * r*^2)] * [1 + (gamma_imag / gamma_real)^2]

Saves to beyond_ipc/results/phase3/phase_diffusion.npz and plots fig_p3_5_phase_diffusion.png.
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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase3")
OUT_NPZ = os.path.join(OUT_DIR, "phase_diffusion.npz")
OUT_PNG = os.path.join(OUT_DIR, "fig_p3_5_phase_diffusion.png")

ALPHA = 0.04
GAMMA_REAL = -0.10
OMEGA = 2.0 * math.pi / 28.0

LAMS = np.array([0.05, 0.10, 0.20, 0.40], dtype=np.float32)
GAMMA_IMAGS = np.linspace(-0.30, 0.30, 13, dtype=np.float32)
SIGMA_BGS = np.geomspace(0.02, 1.00, 12).astype(np.float32)
N_TRAJ = 2048
T_STEPS = 500
SUBSTEPS = 4  # h = 0.25 for continuous-time accuracy


@torch.no_grad()
def simulate_phase_variance(lam_grid, gi_grid, sig_grid, device: torch.device):
    """Simulate M oscillators x N_TRAJ trajectories for T_STEPS; return empirical Var(Delta theta(t))."""
    M = lam_grid.numel()
    lam = lam_grid.view(M, 1).double()
    gi = gi_grid.view(M, 1).double()
    sig = sig_grid.view(M, 1).double()
    gr = float(GAMMA_REAL)
    r_star = torch.sqrt(lam / abs(gr))  # (M, 1)

    # Start exactly on limit cycle at random phases theta0 ~ U[0, 2*pi] (common across trials for clean diff)
    gen = torch.Generator(device=device).manual_seed(12345)
    th0 = torch.zeros(M, N_TRAJ, device=device, dtype=torch.float64)
    xr = r_star.expand(M, N_TRAJ).clone()
    xi = torch.zeros(M, N_TRAJ, device=device, dtype=torch.float64)

    # Track unwrapped phase directly via incremental angle differences
    th_unwrap = th0.clone()
    prev_th = th0.clone()

    h = 1.0 / float(SUBSTEPS)
    half_h = 0.5 * h
    sixth_h = h / 6.0

    var_t = torch.zeros(M, T_STEPS, device=device, dtype=torch.float64)
    sigma_eff_sq = torch.zeros(M, device=device, dtype=torch.float64)

    def rhs(zr, zi, f):
        r2 = zr * zr + zi * zi
        dr = lam * zr - OMEGA * zi + f + (gr * zr - gi * zi) * r2
        di = lam * zi + OMEGA * zr + (gr * zi + gi * zr) * r2
        return dr, di

    for t in range(T_STEPS):
        # One piece-wise constant noise sample per unit step (matching discrete-time SLON!)
        u_t = torch.randn(M, N_TRAJ, device=device, dtype=torch.float64, generator=gen) * sig
        th_u = torch.tanh(u_t)
        sigma_eff_sq += (th_u * th_u).mean(dim=1)
        f = ALPHA * th_u

        for _ in range(SUBSTEPS):
            k1r, k1i = rhs(xr, xi, f)
            k2r, k2i = rhs(xr + half_h * k1r, xi + half_h * k1i, f)
            k3r, k3i = rhs(xr + half_h * k2r, xi + half_h * k2i, f)
            k4r, k4i = rhs(xr + h * k3r, xi + h * k3i, f)
            xr = xr + sixth_h * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
            xi = xi + sixth_h * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)

        cur_th = torch.atan2(xi, xr)
        dth = cur_th - prev_th
        dth = dth - 2.0 * math.pi * torch.round(dth / (2.0 * math.pi))
        th_unwrap = th_unwrap + dth
        prev_th = cur_th

        # Variance across ensemble of N_TRAJ trajectories (cancels deterministic drift Omega*t exactly)
        var_t[:, t] = th_unwrap.var(dim=1, unbiased=True)

    sigma_eff_sq /= float(T_STEPS)
    # Linear fit slope of Var(Delta theta(t)) over t in [100, 500] (asymptotic diffusive regime)
    t_idx = torch.arange(100, T_STEPS, device=device, dtype=torch.float64) + 1.0
    v_sub = var_t[:, 100:]
    # Least-squares slope through origin: sum(t*v)/sum(t^2)
    emp_rate = (v_sub * t_idx.unsqueeze(0)).sum(dim=1) / (t_idx * t_idx).sum()

    # Exact zero-parameter analytical prediction (Proposition 6):
    # v_theta = alpha^2 * sigma_eff^2 / (2 * r*^2) * [1 + (gamma_imag / gamma_real)^2]
    pred_rate = (ALPHA ** 2 * sigma_eff_sq / (2.0 * (r_star.squeeze(1) ** 2))) * (
        1.0 + (gi.squeeze(1) / gr) ** 2
    )
    return (
        emp_rate.cpu().numpy().astype(np.float64),
        pred_rate.cpu().numpy().astype(np.float64),
        var_t[:, [49, 99, 199, 499]].cpu().numpy().astype(np.float64),
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()

    # Build full cartesian grid: 4 lams x 13 gamma_imags x 12 sigma_bgs = 624 conditions
    ll, gg, ss = np.meshgrid(LAMS, GAMMA_IMAGS, SIGMA_BGS, indexing="ij")
    M = ll.size
    print(f"[Phase 3.5 Phase Diffusion] Device={device}, {M} conditions x {N_TRAJ} trajs x {T_STEPS} steps", flush=True)

    emp_rate, pred_rate, var_snaps = simulate_phase_variance(
        torch.tensor(ll.ravel(), device=device),
        torch.tensor(gg.ravel(), device=device),
        torch.tensor(ss.ravel(), device=device),
        device,
    )
    shape = (len(LAMS), len(GAMMA_IMAGS), len(SIGMA_BGS))
    emp_3d = emp_rate.reshape(shape)
    pred_3d = pred_rate.reshape(shape)
    snaps_4d = var_snaps.reshape(*shape, 4)

    # Check global R^2 in log-space and median relative error
    ratio = emp_rate / np.maximum(pred_rate, 1e-30)
    log_r2 = 1.0 - np.sum((np.log10(emp_rate) - np.log10(pred_rate)) ** 2) / np.sum(
        (np.log10(emp_rate) - np.mean(np.log10(emp_rate))) ** 2
    )
    print(
        f"  Global collapse across 624 conditions (4 decades): "
        f"median(emp/pred) = {np.median(ratio):.4f}, IQR = [{np.percentile(ratio, 25):.4f}, {np.percentile(ratio, 75):.4f}], "
        f"log10-R^2 = {100.0 * log_r2:.3f}%",
        flush=True,
    )

    np.savez(
        OUT_NPZ,
        lams=LAMS,
        gamma_imags=GAMMA_IMAGS,
        sigma_bgs=SIGMA_BGS,
        emp_rate=emp_3d,
        pred_rate=pred_3d,
        var_snaps=snaps_4d,
        snap_delays=np.array([50, 100, 200, 500], dtype=np.int32),
    )
    print(f"[Phase 3.5] Saved {OUT_NPZ} ({time.time()-t0:.1f}s)", flush=True)

    # Diagnostic 2-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6), constrained_layout=True)

    # (a) Master collapse: empirical vs analytical v_theta across all 624 points
    ax = axes[0]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for i, lv in enumerate(LAMS):
        ax.loglog(pred_3d[i].ravel(), emp_3d[i].ravel(), "o", ms=3.8, alpha=0.75, color=colors[i],
                  label=rf"$\lambda={lv:.2f}$")
    lo = min(pred_rate.min(), emp_rate.min()) * 0.7
    hi = max(pred_rate.max(), emp_rate.max()) * 1.4
    ax.loglog([lo, hi], [lo, hi], "k--", lw=1.4, label=r"Exact 1:1 (Prop. 6)")
    ax.set_xlabel(r"Analytical $v_\theta = \frac{\alpha^2 \sigma_{\mathrm{eff}}^2}{2 r^{*2}}[1 + (\gamma_i/\gamma_r)^2]$")
    ax.set_ylabel(r"Empirical $\mathrm{Var}(\Delta\theta(D)) / D$")
    ax.set_title(rf"(a) Zero-Parameter Collapse ($\log_{{10}} R^2 = {100*log_r2:.2f}\%$)")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax.grid(True, which="both", alpha=0.25)

    # (b) Exact quadratic shear amplification 1 + (gamma_i / gamma_r)^2
    ax = axes[1]
    g_ratio = GAMMA_IMAGS / abs(GAMMA_REAL)
    g_fine = np.linspace(g_ratio[0], g_ratio[-1], 200)
    ax.plot(g_fine, 1.0 + g_fine ** 2, "k--", lw=1.8, label=r"Exact $1 + (\gamma_i/\gamma_r)^2$")
    sig_idx = 5  # moderate noise sigma_bg ~ 0.12
    for i, lv in enumerate(LAMS):
        iso_val = emp_3d[i, len(GAMMA_IMAGS) // 2, sig_idx]
        ax.plot(g_ratio, emp_3d[i, :, sig_idx] / iso_val, "o-", ms=4.5, lw=1.4, color=colors[i],
                label=rf"$\lambda={lv:.2f}$ ($\sigma_{{\mathrm{{bg}}}}={SIGMA_BGS[sig_idx]:.2f}$)")
    ax.set_xlabel(r"Normalized shear $\gamma_{\mathrm{imag}} / |\gamma_{\mathrm{real}}|$")
    ax.set_ylabel(r"Diffusion amplification $D_\theta(\gamma_i) / D_\theta(0)$")
    ax.set_title("(b) Quadratic Shear-Enhanced Phase Diffusion")
    ax.legend(loc="upper center", fontsize=8.5, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[Phase 3.5] Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
