"""Phase 1.3: Degree d = 3 cubic tasks to test the 1/d fading-bound universality.

Runs a coarse (D, lambda) slice across 16 log-spaced delays D in [10, 300] x 40 lambdas in [-0.60, +0.50]
(2 seeds each) for 6 canonical tasks covering d = 1, 2, 3:
  - d1_lin       : y = a                         (degree 1 in delayed cue a)
  - d2_bilin     : y = sqrt(3) * a * b           (Fig. 20b bilinear task; a at lag D, b at end)
  - d2_leg       : y = P_2(a) = (3a^2 - 1)/2     (pure degree 2 in delayed cue a)
  - d3_leg       : y = P_3(a) = (5a^3 - 3a)/2    (pure degree 3 in delayed cue a)
  - d3_tri_early : y = a * b * c                 (all 3 cues at lag D -> degree 3 in delayed cues)
  - d3_tri_late  : y = a * b * c                 (a at lag D, b and c at end)

Batches the 4 tasks that share the exact same input sequence u (d1_lin, d2_bilin, d2_leg, d3_leg)
into a single GPU call (4x faster), and saves incrementally to beyond_ipc/results/phase1/cubic_d3_slice.npz.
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
    train_batched_slon,
    unique_log_delays,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase1")
OUT_NPZ = os.path.join(OUT_DIR, "cubic_d3_slice.npz")
OUT_PNG = os.path.join(OUT_DIR, "fig_p1_3_cubic_d3.png")

DELAYS = unique_log_delays(10, 300, 16)
LAMS = np.unique(np.round(np.concatenate([
    np.linspace(-0.60, -0.25, 10),
    np.linspace(-0.22, +0.05, 20),
    np.linspace(+0.08, +0.50, 10),
]), 4)).astype(np.float32)
N_SEEDS = 2

SHARED_TASKS = ["d1_lin", "d2_bilin", "d2_leg", "d3_leg"]
EXTRA_TASKS = ["d3_tri_early", "d3_tri_late"]
TASKS = [
    ("d1_lin", r"$d=1$: $y=a$"),
    ("d2_bilin", r"$d=2$: $y=\sqrt{3}\,ab$ (Fig. 20b)"),
    ("d2_leg", r"$d=2$: $y=P_2(a)$"),
    ("d3_leg", r"$d=3$: $y=P_3(a)$"),
    ("d3_tri_early", r"$d=3$: $y=abc$ (all at $D$)"),
    ("d3_tri_late", r"$d=3$: $y=abc$ ($a$ at $D$)"),
]


def extract_cliff(grid_2d: np.ndarray, delays: np.ndarray, lams: np.ndarray, frac: float = 0.50):
    """Extract lower fading cliff lambda_min(D) where R^2 crosses frac * peak (linear interp)."""
    lam_cliff = np.full(len(delays), np.nan, dtype=np.float32)
    for j in range(len(delays)):
        col = grid_2d[:, j]
        pk = np.nanmax(col)
        if not np.isfinite(pk) or pk < 30.0:
            continue
        thresh = frac * pk
        above = np.where(col >= thresh)[0]
        if len(above) == 0:
            continue
        i = int(above[0])
        if i == 0:
            lam_cliff[j] = lams[0]
        else:
            y0, y1 = col[i - 1], col[i]
            t = (thresh - y0) / max(y1 - y0, 1e-6)
            lam_cliff[j] = lams[i - 1] + t * (lams[i] - lams[i - 1])
    valid = np.isfinite(lam_cliff) & (delays >= 25) & (lam_cliff > lams[0] + 0.02) & (lam_cliff < -1e-3)
    if valid.sum() >= 3:
        c_vals = -lam_cliff[valid] * delays[valid]
        c_med = float(np.median(c_vals))
        c_iqr = float(np.percentile(c_vals, 75) - np.percentile(c_vals, 25))
    else:
        c_med, c_iqr = np.nan, np.nan
    return lam_cliff, c_med, c_iqr


def save_progress(grids):
    save_dict = {"delays": np.array(DELAYS, dtype=np.int32), "lams": LAMS, "n_seeds": N_SEEDS}
    for k, g in grids.items():
        save_dict[f"grid__{k}"] = g
    np.savez(OUT_NPZ, **save_dict)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 1.3 Cubic d=3] Device={device}, {len(DELAYS)} delays x {len(LAMS)} lams x {N_SEEDS} seeds", flush=True)

    omega = torch.tensor(OMEGA_HET_DEFAULT, device=device)
    lam_one = np.repeat(LAMS, N_SEEDS)
    M_one = len(lam_one)
    n_l, n_d = len(LAMS), len(DELAYS)

    grids = {k: np.full((n_l, n_d), np.nan, dtype=np.float32) for k, _ in TASKS}
    t0 = time.time()

    # 1. Batch the 4 tasks sharing input sequence u (M = 4 * 80 = 320 models)
    lam_shared = np.tile(lam_one, len(SHARED_TASKS))
    print(f"  [Shared 4-task batch: {SHARED_TASKS}] M={len(lam_shared)}", flush=True)
    for j, d in enumerate(DELAYS):
        td = time.time()
        y_trs, y_vas, y_tes = [], [], []
        for tk in SHARED_TASKS:
            u_tr, y_tr, u_va, y_va, u_te, y_te = make_cue_dataset(int(d), tk, M_one, device, seed=0)
            y_trs.append(y_tr)
            y_vas.append(y_va)
            y_tes.append(y_te)
        y_tr_all = torch.cat(y_trs, dim=0)
        y_va_all = torch.cat(y_vas, dim=0)
        y_te_all = torch.cat(y_tes, dim=0)

        torch.manual_seed(42 + int(d))
        model = BatchedSLON(
            torch.tensor(lam_shared, device=device),
            omega,
            num_nodes=N_NODES_DEFAULT,
            integrator="rk4",
            substeps=1,
        ).to(device)
        ckpt_chunk = 80 if d > 180 else 0
        r2, _ = train_batched_slon(
            model, u_tr, y_tr_all, u_va, y_va_all, u_te, y_te_all,
            epochs=25, batch_size=128, lr=1e-2, ckpt_chunk=ckpt_chunk,
        )
        for ti, tk in enumerate(SHARED_TASKS):
            grids[tk][:, j] = r2[ti * M_one : (ti + 1) * M_one].reshape(n_l, N_SEEDS).mean(axis=1)
        save_progress(grids)
        if (j + 1) % 4 == 0 or j == 0 or j == n_d - 1:
            print(
                f"    D={d:3d} ({j+1:2d}/{n_d}, {time.time()-td:4.1f}s) "
                + " | ".join(f"{tk}:{grids[tk][:, j].max():5.1f}%" for tk in SHARED_TASKS),
                flush=True,
            )

    # 2. Extra tasks with distinct input pulse layouts
    for tk in EXTRA_TASKS:
        ts = time.time()
        for j, d in enumerate(DELAYS):
            u_tr, y_tr, u_va, y_va, u_te, y_te = make_cue_dataset(int(d), tk, M_one, device, seed=0)
            torch.manual_seed(42 + int(d))
            model = BatchedSLON(
                torch.tensor(lam_one, device=device),
                omega,
                num_nodes=N_NODES_DEFAULT,
                integrator="rk4",
                substeps=1,
            ).to(device)
            ckpt_chunk = 80 if d > 180 else 0
            r2, _ = train_batched_slon(
                model, u_tr, y_tr, u_va, y_va, u_te, y_te,
                epochs=25, batch_size=128, lr=1e-2, ckpt_chunk=ckpt_chunk,
            )
            grids[tk][:, j] = r2.reshape(n_l, N_SEEDS).mean(axis=1)
        save_progress(grids)
        print(f"  [{tk:12s}] finished in {time.time()-ts:.1f}s", flush=True)

    # Summary table
    ds_arr = np.array(DELAYS, dtype=np.float32)
    print("\n=== Phase 1.3 Summary (Lower Cliff c_eff in lambda_min = -c_eff / D) ===", flush=True)
    for tk, _ in TASKS:
        _, c50, iqr50 = extract_cliff(grids[tk], ds_arr, LAMS, frac=0.50)
        _, c80, iqr80 = extract_cliff(grids[tk], ds_arr, LAMS, frac=0.80)
        pk100 = grids[tk][:, np.argmin(np.abs(ds_arr - 100))].max()
        print(
            f"  [{tk:12s}] maxR2(D=100)={pk100:5.1f}% | c_eff(50%)={c50:5.2f} (IQR {iqr50:4.2f}) "
            f"| c_eff(80%)={c80:5.2f} (IQR {iqr80:4.2f})",
            flush=True,
        )
    print(f"[Phase 1.3] Saved {OUT_NPZ} (total {(time.time()-t0)/60:.2f} min)", flush=True)

    # Diagnostic 2x3 heatmap plot
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.0), sharex=True, sharey=True, constrained_layout=True)
    ds_line = np.geomspace(ds_arr[0], ds_arr[-1], 200)
    for ax, (task_key, title) in zip(axes.flat, TASKS):
        g = grids[task_key]
        im = ax.pcolormesh(ds_arr, LAMS, g, cmap="inferno", vmin=0.0, vmax=100.0, shading="nearest")
        ax.axhline(0.0, color="white", lw=1.0, alpha=0.8)
        cliff50, c50, _ = extract_cliff(g, ds_arr, LAMS, frac=0.50)
        ax.plot(ds_arr, cliff50, "c.", ms=5, label=rf"50% cliff ($c\approx{c50:.2f}$)")
        ax.plot(ds_line, -6.5 / ds_line, "w--", lw=1.0, alpha=0.7, label=r"$-6.5/D$")
        ax.plot(ds_line, -3.25 / ds_line, "g--", lw=1.0, alpha=0.8, label=r"$-3.25/D$")
        ax.plot(ds_line, -2.17 / ds_line, "c--", lw=1.1, alpha=0.9, label=r"$-2.17/D$")
        ax.set_xscale("log")
        ax.set_ylim(LAMS[0], LAMS[-1])
        ax.set_title(f"{title}\n" + rf"($c_{{50}}={c50:.2f}$)", fontsize=10.5)
        ax.legend(loc="lower right", fontsize=7.5, facecolor="black", framealpha=0.7, labelcolor="white")
    for ax in axes[1, :]:
        ax.set_xlabel(r"Delay $D$ (steps)")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"Bifurcation parameter $\lambda$")
    fig.colorbar(im, ax=axes.ravel().tolist(), pad=0.015, fraction=0.025, label=r"Test $R^2$ (%)")
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[Phase 1.3] Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
