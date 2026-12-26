"""Phase 1.2: Post-training Lyapunov spectrum and autonomous dynamics along D = 100.

Trains BPTT networks along a vertical slice at D = 100, lambda in [-0.30, +0.40] (15 values x 3 seeds)
for both Linear (y = a) and Nonlinear (y = sqrt(3)*a*b) tasks, plus an Untrained random control.
Then turns off external input (u_t = 0) and measures:
  1. Full 2N = 100 Lyapunov spectrum via exact linearized RK4 + Benettin QR orthogonalization
  2. Steady-state node amplitudes r_i = |z_i| vs theoretical r* = sqrt(max(lambda, 0)/|gamma_r|)
  3. Temporal oscillation std_t(z_r) to distinguish limit cycles from fixed points
  4. Origin linearized Jacobian eigenvalues max Re(eig(J(0))) to measure effective lambda_eff

Saves results to beyond_ipc/results/phase1/lyapunov_D100.npz and plots fig_p1_2_lyapunov.png.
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
    ALPHA_DEFAULT,
    GAMMA_REAL_DEFAULT,
    N_NODES_DEFAULT,
    OMEGA_HET_DEFAULT,
    BatchedSLON,
    make_cue_dataset,
    train_batched_slon,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase1")
OUT_NPZ = os.path.join(OUT_DIR, "lyapunov_D100.npz")
OUT_PNG = os.path.join(OUT_DIR, "fig_p1_2_lyapunov.png")

DELAY = 100
LAMS = np.array(
    [-0.30, -0.20, -0.10, -0.05, -0.02, 0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40],
    dtype=np.float32,
)
N_SEEDS = 3


@torch.no_grad()
def compute_autonomous_diagnostics(model: BatchedSLON, t_burn: int = 1500, t_meas: int = 1000, qr_every: int = 5):
    """Compute steady-state amplitudes, temporal oscillation std, origin eigvals, and full 2N Lyapunov spectrum."""
    device = model.lam.device
    M, N = model.M, model.N
    dim = 2 * N

    # Use double precision for Lyapunov QR accuracy
    w_rr = model.w_rr.double()          # (M, N, N)
    w_ir = model.w_ir.double()          # (M, N, N)
    b_in = model.b_in.double().squeeze(1)    # (M, N)
    b_rec = model.b_rec.double().squeeze(1)  # (M, N)
    lam = model.lam.double().squeeze(1)      # (M, 1)
    omega = model.omega.double().squeeze(1)  # (1, N)
    gr = model.gamma_real.double().squeeze(1)
    alpha = float(model.alpha)
    g_rec = float(model.gain_rec)

    # 1. Origin continuous-time Jacobian J(0) eigenvalues
    # At z=0: p0 = b_in + g_rec * b_rec, sech2 = 1 - tanh(p0)^2
    p0 = b_in + g_rec * b_rec  # (M, N)
    sech2_0 = 1.0 - torch.tanh(p0) ** 2  # (M, N)
    scale_0 = (alpha * g_rec) * sech2_0  # (M, N)
    # Note: torch.bmm(xr, w_rr) has (xr @ w_rr)_j = sum_k xr_k w_rr[k, j], so d(rec_j)/d(xr_k) = w_rr[k, j] = (w_rr^T)[j, k]
    J0 = torch.zeros(M, dim, dim, device=device, dtype=torch.float64)
    idx_n = torch.arange(N, device=device)
    # Top-left: lam*I + diag(scale_0) @ w_rr^T
    J0[:, :N, :N] = scale_0.unsqueeze(2) * w_rr.transpose(1, 2)
    J0[:, idx_n, idx_n] += lam
    # Top-right: -omega*I + diag(scale_0) @ w_ir^T
    J0[:, :N, N:] = scale_0.unsqueeze(2) * w_ir.transpose(1, 2)
    J0[:, idx_n, N + idx_n] -= omega
    # Bottom-left: +omega*I
    J0[:, N + idx_n, idx_n] = omega
    # Bottom-right: +lam*I
    J0[:, N + idx_n, N + idx_n] = lam

    eig0 = torch.linalg.eigvals(J0)  # (M, 2N) complex
    eig0_real = eig0.real.sort(dim=1, descending=True).values  # (M, 2N)

    # 2. Autonomous rollout (burn-in) from small random IC
    gen = torch.Generator(device=device).manual_seed(777)
    zr = 0.25 * torch.randn(M, N, device=device, dtype=torch.float64, generator=gen)
    zi = 0.25 * torch.randn(M, N, device=device, dtype=torch.float64, generator=gen)

    def rhs_state(xr, xi):
        # xr, xi: (M, N)
        rec = torch.bmm(xr.unsqueeze(1), w_rr).squeeze(1) + torch.bmm(xi.unsqueeze(1), w_ir).squeeze(1) + b_rec
        p = b_in + g_rec * rec
        f = alpha * torch.tanh(p)
        r2 = xr * xr + xi * xi
        dr = lam * xr - omega * xi + f + gr * xr * r2
        di = lam * xi + omega * xr + gr * xi * r2
        return dr, di

    def rk4_state(xr, xi):
        k1r, k1i = rhs_state(xr, xi)
        k2r, k2i = rhs_state(xr + 0.5 * k1r, xi + 0.5 * k1i)
        k3r, k3i = rhs_state(xr + 0.5 * k2r, xi + 0.5 * k2i)
        k4r, k4i = rhs_state(xr + k3r, xi + k3i)
        return (
            xr + (1.0 / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r),
            xi + (1.0 / 6.0) * (k1i + 2.0 * k2i + 2.0 * k3i + k4i),
        )

    for _ in range(t_burn):
        zr, zi = rk4_state(zr, zi)

    # 3. Simultaneous state + linearized tangent RK4 with Benettin QR
    # Q has shape (M, 2N, 2N): columns are orthonormal tangent vectors
    Q = torch.eye(dim, device=device, dtype=torch.float64).unsqueeze(0).expand(M, dim, dim).clone()
    log_sum = torch.zeros(M, dim, device=device, dtype=torch.float64)

    # Also record trajectory stats over t_meas
    r_sum = torch.zeros(M, N, device=device, dtype=torch.float64)
    r_sq_sum = torch.zeros(M, N, device=device, dtype=torch.float64)
    zr_sum = torch.zeros(M, N, device=device, dtype=torch.float64)
    zr_sq_sum = torch.zeros(M, N, device=device, dtype=torch.float64)

    w_rr_t = w_rr.transpose(1, 2)  # (M, N, N)
    w_ir_t = w_ir.transpose(1, 2)  # (M, N, N)

    def rhs_both(xr, xi, dqr, dqi):
        # xr, xi: (M, N); dqr, dqi: (M, N, 2N)
        rec = torch.bmm(xr.unsqueeze(1), w_rr).squeeze(1) + torch.bmm(xi.unsqueeze(1), w_ir).squeeze(1) + b_rec
        p = b_in + g_rec * rec
        th = torch.tanh(p)
        f = alpha * th
        sech2 = 1.0 - th * th
        r2 = xr * xr + xi * xi

        dr = lam * xr - omega * xi + f + gr * xr * r2
        di = lam * xi + omega * xr + gr * xi * r2

        # Tangent forcing: df = (alpha * g_rec * sech2) * (w_rr^T @ dqr + w_ir^T @ dqi)
        drec = torch.bmm(w_rr_t, dqr) + torch.bmm(w_ir_t, dqi)  # (M, N, 2N)
        df = (alpha * g_rec * sech2).unsqueeze(2) * drec

        dr2 = 2.0 * (xr.unsqueeze(2) * dqr + xi.unsqueeze(2) * dqi)
        ddr = lam.unsqueeze(2) * dqr - omega.unsqueeze(2) * dqi + df + gr.unsqueeze(2) * (
            dqr * r2.unsqueeze(2) + xr.unsqueeze(2) * dr2
        )
        ddi = lam.unsqueeze(2) * dqi + omega.unsqueeze(2) * dqr + gr.unsqueeze(2) * (
            dqi * r2.unsqueeze(2) + xi.unsqueeze(2) * dr2
        )
        return dr, di, ddr, ddi

    for step in range(1, t_meas + 1):
        dqr, dqi = Q[:, :N, :], Q[:, N:, :]
        k1r, k1i, dk1r, dk1i = rhs_both(zr, zi, dqr, dqi)
        k2r, k2i, dk2r, dk2i = rhs_both(zr + 0.5 * k1r, zi + 0.5 * k1i, dqr + 0.5 * dk1r, dqi + 0.5 * dk1i)
        k3r, k3i, dk3r, dk3i = rhs_both(zr + 0.5 * k2r, zi + 0.5 * k2i, dqr + 0.5 * dk2r, dqi + 0.5 * dk2i)
        k4r, k4i, dk4r, dk4i = rhs_both(zr + k3r, zi + k3i, dqr + dk3r, dqi + dk3i)

        zr = zr + (1.0 / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        zi = zi + (1.0 / 6.0) * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)
        Q = torch.cat([
            dqr + (1.0 / 6.0) * (dk1r + 2.0 * dk2r + 2.0 * dk3r + dk4r),
            dqi + (1.0 / 6.0) * (dk1i + 2.0 * dk2i + 2.0 * dk3i + dk4i),
        ], dim=1)

        r = torch.sqrt(zr * zr + zi * zi)
        r_sum += r
        r_sq_sum += r * r
        zr_sum += zr
        zr_sq_sum += zr * zr

        if step % qr_every == 0:
            Q, R = torch.linalg.qr(Q)
            diag_r = torch.diagonal(R, dim1=-2, dim2=-1).abs().clamp(min=1e-30)
            log_sum += torch.log(diag_r)

    lyap = (log_sum / float(t_meas)).sort(dim=1, descending=True).values  # (M, 2N)
    r_mean = r_sum / float(t_meas)  # (M, N)
    zr_mean = zr_sum / float(t_meas)
    zr_std = torch.sqrt((zr_sq_sum / float(t_meas) - zr_mean * zr_mean).clamp(min=0.0))  # (M, N)

    return {
        "lyap": lyap.cpu().numpy().astype(np.float32),               # (M, 2N)
        "eig0_real": eig0_real.cpu().numpy().astype(np.float32),     # (M, 2N)
        "r_mean": r_mean.cpu().numpy().astype(np.float32),           # (M, N)
        "zr_osc_std": zr_std.cpu().numpy().astype(np.float32),       # (M, N)
    }


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 1.2 Lyapunov] Device={device}, D={DELAY}, {len(LAMS)} lams x {N_SEEDS} seeds", flush=True)

    omega = torch.tensor(OMEGA_HET_DEFAULT, device=device)
    lam_rep = np.repeat(LAMS, N_SEEDS)
    M = len(lam_rep)
    n_l = len(LAMS)

    out = {"delay": DELAY, "lams": LAMS, "n_seeds": N_SEEDS}
    t0 = time.time()

    for cond in ["untrained", "d1_lin", "d2_bilin"]:
        ts = time.time()
        torch.manual_seed(2025)
        model = BatchedSLON(
            torch.tensor(lam_rep, device=device),
            omega,
            num_nodes=N_NODES_DEFAULT,
            integrator="rk4",
            substeps=1,
        ).to(device)

        if cond != "untrained":
            u_tr, y_tr, u_va, y_va, u_te, y_te = make_cue_dataset(DELAY, cond, M, device, seed=0)
            r2, _ = train_batched_slon(
                model, u_tr, y_tr, u_va, y_va, u_te, y_te,
                epochs=25, batch_size=128, lr=1e-2, return_best_state=True,
            )
            out[f"r2__{cond}"] = r2.reshape(n_l, N_SEEDS)
        else:
            out[f"r2__{cond}"] = np.zeros((n_l, N_SEEDS), dtype=np.float32)

        diag = compute_autonomous_diagnostics(model, t_burn=1500, t_meas=1000, qr_every=5)
        for k, v in diag.items():
            out[f"{k}__{cond}"] = v.reshape(n_l, N_SEEDS, -1)

        ly = out[f"lyap__{cond}"]  # (n_l, n_seeds, 2N)
        rm = out[f"r_mean__{cond}"]  # (n_l, n_seeds, N)
        osc = out[f"zr_osc_std__{cond}"]
        print(f"\n  [{cond}] finished in {time.time()-ts:.1f}s:", flush=True)
        print("    lam   |  R2(%) | L_max   L_med(topN) L_med(botN) | r_mean (r_th) | osc_std", flush=True)
        for i, lv in enumerate(LAMS):
            r2_m = out[f"r2__{cond}"][i].mean()
            l_max = ly[i, :, 0].mean()
            l_top = np.median(ly[i, :, :N_NODES_DEFAULT], axis=-1).mean()
            l_bot = np.median(ly[i, :, N_NODES_DEFAULT:], axis=-1).mean()
            r_m = rm[i].mean()
            r_th = np.sqrt(max(float(lv), 0.0) / abs(GAMMA_REAL_DEFAULT))
            o_m = osc[i].mean()
            print(
                f"   {lv:+5.2f} | {r2_m:6.1f} | {l_max:+7.4f}   {l_top:+7.4f}     {l_bot:+7.4f}   "
                f"| {r_m:5.3f} ({r_th:5.3f}) | {o_m:5.3f}",
                flush=True,
            )

    np.savez(OUT_NPZ, **out)
    print(f"\n[Phase 1.2] Saved {OUT_NPZ} (total {(time.time()-t0)/60:.2f} min)", flush=True)

    # Diagnostic 3-panel figure
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.4), constrained_layout=True)
    colors = {"untrained": "#7f7f7f", "d1_lin": "#1f77b4", "d2_bilin": "#d62728"}
    labels = {"untrained": "Untrained", "d1_lin": "BPTT Linear", "d2_bilin": "BPTT Nonlinear"}

    # (a) Polar Lyapunov split: top-N median (phase) and bottom-N median (radial) + L_max
    ax = axes[0]
    ls_grid = np.linspace(LAMS[0], LAMS[-1], 200)
    ax.plot(ls_grid, np.where(ls_grid < 0, ls_grid, 0.0), "k--", lw=1.2, alpha=0.7, label=r"Theory: $\Lambda_\theta$")
    ax.plot(ls_grid, np.where(ls_grid < 0, ls_grid, -2.0 * ls_grid), "k:", lw=1.2, alpha=0.7, label=r"Theory: $\Lambda_r=-2\lambda$")
    for cond in ["untrained", "d1_lin", "d2_bilin"]:
        ly = out[f"lyap__{cond}"]
        l_top = np.median(ly[:, :, :N_NODES_DEFAULT], axis=-1).mean(axis=1)
        l_bot = np.median(ly[:, :, N_NODES_DEFAULT:], axis=-1).mean(axis=1)
        l_max = ly[:, :, 0].mean(axis=1)
        ax.plot(LAMS, l_top, "-o", color=colors[cond], ms=3.5, lw=1.8, label=f"{labels[cond]} (phase med)")
        ax.plot(LAMS, l_bot, "--s", color=colors[cond], ms=3.0, lw=1.4, alpha=0.8)
        ax.plot(LAMS, l_max, ":", color=colors[cond], lw=1.1, alpha=0.7)
    ax.axvline(0.0, color="gray", lw=0.9, ls=":")
    ax.axhline(0.0, color="gray", lw=0.9, ls=":")
    ax.set_xlabel(r"Bifurcation parameter $\lambda$")
    ax.set_ylabel(r"Lyapunov exponent $\Lambda$")
    ax.set_title(r"(a) Autonomous Lyapunov Spectrum ($u_t \equiv 0$)")
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    # (b) Steady-state amplitude r_mean vs r* = sqrt(max(lam, 0)/|gamma_r|)
    ax = axes[1]
    ax.plot(ls_grid, np.sqrt(np.maximum(ls_grid, 0.0) / abs(GAMMA_REAL_DEFAULT)),
            "k--", lw=1.5, label=r"Theory $r^*=\sqrt{\lambda/|\gamma_r|}$")
    for cond in ["untrained", "d1_lin", "d2_bilin"]:
        rm = out[f"r_mean__{cond}"].mean(axis=(1, 2))
        ax.plot(LAMS, rm, "-o", color=colors[cond], ms=4.0, lw=1.8, label=labels[cond])
    ax.axvline(0.0, color="gray", lw=0.9, ls=":")
    ax.set_xlabel(r"Bifurcation parameter $\lambda$")
    ax.set_ylabel(r"Steady-state amplitude $\langle |z_i| \rangle$")
    ax.set_title("(b) Autonomous Limit-Cycle Radius")
    ax.legend(loc="upper left", fontsize=8.5, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    # (c) Maximal Lyapunov exponent & origin spectral abscissa
    ax = axes[2]
    ax.plot(ls_grid, ls_grid, "k--", lw=1.2, alpha=0.6, label=r"Uncoupled $\lambda$")
    for cond in ["untrained", "d1_lin", "d2_bilin"]:
        l_max = out[f"lyap__{cond}"][:, :, 0].mean(axis=1)
        e0_med = np.median(out[f"eig0_real__{cond}"], axis=-1).mean(axis=1)
        ax.plot(LAMS, l_max, "-o", color=colors[cond], ms=3.5, lw=1.8, label=f"{labels[cond]} $\\Lambda_{{\\max}}$")
        ax.plot(LAMS, e0_med, "--", color=colors[cond], lw=1.2, alpha=0.75)
    ax.axvline(0.0, color="gray", lw=0.9, ls=":")
    ax.axhline(0.0, color="gray", lw=0.9, ls=":")
    ax.set_xlabel(r"Bifurcation parameter $\lambda$")
    ax.set_ylabel(r"$\Lambda_{\max}$ (solid) / $\mathrm{med}\,\mathrm{Re}\,\mu(0)$ (dashed)")
    ax.set_title("(c) Chaos Check & Origin Stability")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[Phase 1.2] Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
