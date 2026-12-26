"""Phase 3 / Task 10 — Stage 1 Coarse Full-Regime Scout on H200 GPUs (Heterogeneous omega).

Explores all 4 directions of the (D, lambda) and task-space phase diagrams until
reaching black / near-black failure boundaries, so Stage 2 fine-grained 100x100
grids can be framed with exact limits.

Modes (run in parallel across 4 H200 GPUs):
  --mode scout_lin   : 15 delays D in [4, 2500] x 32 lambdas in [-0.80, +1.25], Linear y = a
  --mode scout_nl    : 15 delays D in [4, 2500] x 32 lambdas in [-0.80, +1.25], Nonlinear y = sqrt(3)*a*b
  --mode scout_sin   : 12 delays D in [4, 1500] x 12 log10(nu) in [-1.0, +1.2] x 16 lambdas in [-0.60, +0.90], y = sin(nu*a)
  --mode scout_blend : 12 delays D in [4, 1500] x 11 f_NL in [0, 1] x 16 lambdas in [-0.60, +0.90], blended y_eta
  --mode plot        : Render 2x2 scout_overview.png showing all boundaries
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

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import paper_rc, save_prx_figure
from analysis.prx_revision.phase3_task8_highres_gpu import (
    N_NODES,
    _log_edges,
    make_dataset_gpu,
    unique_log_delays,
)
from analysis.prx_revision.phase3_task9_het_and_longD import BatchedSLONFlex, OMEGA_HET
from experiments.grid_search.lga_heatmaps import _param_grid_edges, make_task_cmap

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
OUT_BASE = os.path.join(REV_ROOT, "task10_full_regime")
SCOUT_LIN_NPZ = os.path.join(OUT_BASE, "scout_lin.npz")
SCOUT_NL_NPZ = os.path.join(OUT_BASE, "scout_nl.npz")
SCOUT_SIN_NPZ = os.path.join(OUT_BASE, "scout_sin.npz")
SCOUT_BLEND_NPZ = os.path.join(OUT_BASE, "scout_blend.npz")
SCOUT_PNG = os.path.join(OUT_BASE, "scout_overview.png")

# Stage 1 Coarse Grids (Heterogeneous omega_i = linspace(0.05, 0.50, 50))
SCOUT_DELAYS_DL = unique_log_delays(4, 2500, 15)
SCOUT_LAMS_DL = np.unique(np.round(np.concatenate([
    np.linspace(-0.80, -0.35, 6),
    np.linspace(-0.30, +0.35, 16),
    np.linspace(+0.42, +1.25, 10),
]), 4)).astype(np.float32)

SCOUT_DELAYS_TS = unique_log_delays(4, 1500, 12)
SCOUT_LAMS_TS = np.unique(np.round(np.concatenate([
    np.linspace(-0.60, -0.25, 4),
    np.linspace(-0.18, +0.25, 8),
    np.linspace(+0.35, +0.90, 4),
]), 4)).astype(np.float32)

SCOUT_LOG_NU = np.linspace(-1.0, 1.2, 12).astype(np.float32)  # nu in [0.10, 15.85]
SCOUT_F_NL = np.linspace(0.0, 1.0, 11).astype(np.float32)


def make_dataset_sin_gpu(delay: int, log_nu_list: list, device: torch.device,
                         n_train: int = 1600, n_val: int = 400, n_test: int = 600,
                         cue_len: int = 10, noise_std: float = 0.05, seed: int = 100):
    """Same input pulse structure as make_dataset_gpu, target y = sin(nu * a) / std."""
    rng = np.random.RandomState(seed + delay)
    N_tot = n_train + n_val + n_test
    T = cue_len + delay + cue_len + 2
    u = rng.normal(0.0, noise_std, size=(N_tot, T)).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    u[:, :cue_len] += a[:, None]
    u[:, cue_len + delay:cue_len + delay + cue_len] += b[:, None]

    M = len(log_nu_list)
    y = np.zeros((M, N_tot), dtype=np.float32)
    for m, lnu in enumerate(log_nu_list):
        nu = 10.0 ** float(lnu)
        raw = np.sin(nu * a)
        raw = raw - raw.mean()
        std = max(float(raw.std()), 1e-6)
        y[m] = (raw / std).astype(np.float32)

    u_t = torch.from_numpy(u.T[:, :, None]).to(device)  # (T, N_tot, 1)
    y_t = torch.from_numpy(y).to(device)                # (M, N_tot)
    i1 = n_train
    i2 = n_train + n_val
    return (
        u_t[:, :i1], y_t[:, :i1],
        u_t[:, i1:i2], y_t[:, i1:i2],
        u_t[:, i2:], y_t[:, i2:],
    )


def train_batched_safe(u_tr, y_tr, u_va, y_va, u_te, y_te, lam_list: list, device: torch.device,
                       epochs: int = 25, batch_size: int = 128, lr: float = 1e-2, seed: int = 42) -> np.ndarray:
    """NaN-isolated batched GPU BPTT for Heterogeneous SLONs."""
    M = len(lam_list)
    torch.manual_seed(seed)
    T, n_train, _ = u_tr.shape
    ckpt_chunk = 80 if T > 180 else 0

    om = torch.tensor(OMEGA_HET, device=device)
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


def run_scout_dl(is_nl: bool, device: torch.device):
    os.makedirs(OUT_BASE, exist_ok=True)
    npz_path = SCOUT_NL_NPZ if is_nl else SCOUT_LIN_NPZ
    tag = "ScoutNL" if is_nl else "ScoutLin"
    n_l, n_d = len(SCOUT_LAMS_DL), len(SCOUT_DELAYS_DL)
    grid = np.full((n_l, n_d), np.nan, dtype=np.float32)
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        if d["grid"].shape == grid.shape:
            grid = d["grid"].copy()

    t0 = time.time()
    print(f"[{tag}] {n_d} delays x {n_l} lams on {device} (het omega)", flush=True)
    for j, delay in enumerate(SCOUT_DELAYS_DL):
        if np.all(np.isfinite(grid[:, j])):
            continue
        td = time.time()
        f_val = 1.0 if is_nl else 0.0
        u_tr, y_tr, u_va, y_va, u_te, y_te = make_dataset_gpu(int(delay), [f_val] * n_l, device)
        grid[:, j] = train_batched_safe(
            u_tr, y_tr, u_va, y_va, u_te, y_te,
            SCOUT_LAMS_DL.tolist(), device, seed=42 + int(delay),
        )
        np.savez(npz_path, delays=SCOUT_DELAYS_DL, lams=SCOUT_LAMS_DL, grid=grid, omega_het=OMEGA_HET)
        print(f"[{tag}] {j+1:2d}/{n_d} D={delay:4d} ({time.time()-td:.1f}s, elapsed {(time.time()-t0)/60:.1f}m) "
              f"maxR2={np.nanmax(grid[:, j]):5.1f}% | lam=+0.80:{grid[np.argmin(np.abs(SCOUT_LAMS_DL-0.80)), j]:5.1f}% "
              f"| lam=+1.25:{grid[-1, j]:5.1f}%", flush=True)


def run_scout_ts(kind: str, device: torch.device):
    os.makedirs(OUT_BASE, exist_ok=True)
    npz_path = SCOUT_SIN_NPZ if kind == "sin" else SCOUT_BLEND_NPZ
    tag = "ScoutSin" if kind == "sin" else "ScoutBlend"
    y_axis = SCOUT_LOG_NU if kind == "sin" else SCOUT_F_NL
    n_y, n_d, n_l = len(y_axis), len(SCOUT_DELAYS_TS), len(SCOUT_LAMS_TS)
    grid = np.full((n_y, n_d, n_l), np.nan, dtype=np.float32)
    if os.path.exists(npz_path):
        d = np.load(npz_path)
        if d["grid"].shape == grid.shape:
            grid = d["grid"].copy()

    # Flatten (n_y * n_l) models per delay into one batch (<= 192 models, easily fits H200 141 GB!)
    lam_flat = [float(l) for _ in range(n_y) for l in SCOUT_LAMS_TS]
    y_flat = [float(yv) for yv in y_axis for _ in range(n_l)]

    t0 = time.time()
    print(f"[{tag}] {n_d} delays x {n_y} NL-levels x {n_l} lams ({len(lam_flat)} models/delay) on {device}", flush=True)
    for j, delay in enumerate(SCOUT_DELAYS_TS):
        if np.all(np.isfinite(grid[:, j, :])):
            continue
        td = time.time()
        if kind == "sin":
            u_tr, y_tr, u_va, y_va, u_te, y_te = make_dataset_sin_gpu(int(delay), y_flat, device)
        else:
            u_tr, y_tr, u_va, y_va, u_te, y_te = make_dataset_gpu(int(delay), y_flat, device)
        res = train_batched_safe(
            u_tr, y_tr, u_va, y_va, u_te, y_te,
            lam_flat, device, seed=100 + int(delay),
        )
        grid[:, j, :] = res.reshape(n_y, n_l)
        np.savez(npz_path, delays=SCOUT_DELAYS_TS, y_axis=y_axis, lams=SCOUT_LAMS_TS,
                 grid=grid, omega_het=OMEGA_HET)
        print(f"[{tag}] {j+1:2d}/{n_d} D={delay:4d} ({time.time()-td:.1f}s, elapsed {(time.time()-t0)/60:.1f}m) "
              f"best_bot={np.nanmax(grid[0, j]):5.1f}% best_top={np.nanmax(grid[-1, j]):5.1f}%", flush=True)


def plot_scouts():
    paper_rc()
    cmap, _ = make_task_cmap("mg")
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 9.2))

    # (a) Linear (D, lam)
    ax = axes[0, 0]
    if os.path.exists(SCOUT_LIN_NPZ):
        d = np.load(SCOUT_LIN_NPZ)
        x_e = _log_edges(d["delays"])
        y_e = _param_grid_edges(d["lams"])
        im = ax.pcolormesh(x_e, y_e, d["grid"], cmap=cmap, vmin=0.0, vmax=100.0, shading="flat")
        ax.axhline(0.0, color="white", lw=1.2)
        ds = np.geomspace(d["delays"][0], d["delays"][-1], 200)
        ax.plot(ds, -6.5 / ds, color="white", ls="--", lw=1.2, label=r"$\lambda=-6.5/D$")
        ax.legend(loc="lower right", fontsize=8, facecolor="black", framealpha=0.7, labelcolor="white")
    ax.set_xscale("log")
    ax.set_title("(a) Scout: Het Linear (y = a)")
    ax.set_xlabel("Delay D")
    ax.set_ylabel(r"$\lambda$")

    # (b) Nonlinear (D, lam)
    ax = axes[0, 1]
    if os.path.exists(SCOUT_NL_NPZ):
        d = np.load(SCOUT_NL_NPZ)
        x_e = _log_edges(d["delays"])
        y_e = _param_grid_edges(d["lams"])
        im = ax.pcolormesh(x_e, y_e, d["grid"], cmap=cmap, vmin=0.0, vmax=100.0, shading="flat")
        ax.axhline(0.0, color="white", lw=1.2)
        ds = np.geomspace(d["delays"][0], d["delays"][-1], 200)
        ax.plot(ds, -3.2 / ds, color="white", ls="--", lw=1.2, label=r"$\lambda=-3.2/D$")
        ax.legend(loc="lower right", fontsize=8, facecolor="black", framealpha=0.7, labelcolor="white")
    ax.set_xscale("log")
    ax.set_title(r"(b) Scout: Het Nonlinear ($y = \sqrt{3}ab$)")
    ax.set_xlabel("Delay D")
    ax.set_ylabel(r"$\lambda$")

    # (c) Inubushi sin(nu*a) peak R2 over lambda
    ax = axes[1, 0]
    if os.path.exists(SCOUT_SIN_NPZ):
        d = np.load(SCOUT_SIN_NPZ)
        peak = np.nanmax(d["grid"], axis=2)
        x_e = _log_edges(d["delays"])
        y_e = _param_grid_edges(d["y_axis"])
        im = ax.pcolormesh(x_e, y_e, peak, cmap=cmap, vmin=0.0, vmax=100.0, shading="flat")
    ax.set_xscale("log")
    ax.set_title(r"(c) Scout: Peak $R^2$ on $y=\sin(\nu a)$")
    ax.set_xlabel("Delay D")
    ax.set_ylabel(r"$\log_{10}(\nu)$")

    # (d) Blend (D, f_NL) non-decaying advantage
    ax = axes[1, 1]
    if os.path.exists(SCOUT_BLEND_NPZ):
        d = np.load(SCOUT_BLEND_NPZ)
        lams = d["lams"]
        g = d["grid"]
        best_nondec = np.nanmax(g[:, :, lams >= -1e-6], axis=2)
        best_damped = np.nanmax(g[:, :, lams <= -0.15 + 1e-6], axis=2)
        adv = best_nondec - best_damped
        x_e = _log_edges(d["delays"])
        y_e = _param_grid_edges(d["y_axis"])
        im_adv = ax.pcolormesh(x_e, y_e, adv, cmap="RdBu_r", vmin=-10.0, vmax=100.0, shading="flat")
        fig.colorbar(im_adv, ax=ax, label=r"$\Delta R^2$ ($\lambda\geq 0$ vs $\lambda\leq -0.15$)")
    ax.set_xscale("log")
    ax.set_title(r"(d) Scout: Full-Range $(D, f_{\mathrm{NL}})$ Advantage")
    ax.set_xlabel("Delay D")
    ax.set_ylabel(r"Nonlinear fraction $f_{\mathrm{NL}}$")

    fig.tight_layout()
    save_prx_figure(fig, SCOUT_PNG)
    plt.close(fig)
    print(f"[Scout] Saved {SCOUT_PNG}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["scout_lin", "scout_nl", "scout_sin", "scout_blend", "plot"], required=True)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.mode == "scout_lin":
        run_scout_dl(False, device)
    elif args.mode == "scout_nl":
        run_scout_dl(True, device)
    elif args.mode == "scout_sin":
        run_scout_ts("sin", device)
    elif args.mode == "scout_blend":
        run_scout_ts("blend", device)
    elif args.mode == "plot":
        plot_scouts()


if __name__ == "__main__":
    main()
