"""Phase 1.1: Verify the upper nonlinear ceiling (lambda >= +0.60) against RK4 h=1 numerical stiffness.

Re-runs a vertical slice at D = 100 across lambda in [-0.30, +1.00] (40 values x 3 seeds)
for both Nonlinear (y = sqrt(3)*a*b) and Linear (y = a) tasks simultaneously in one GPU batch,
comparing 4 integrators:
  1. rk4_h1         : RK4 with h = 1.0  (1 substep, exact baseline from Fig. 20b)
  2. rk4_h01        : RK4 with h = 0.1  (10 substeps)
  3. lie_trotter_h1 : Exact Lie-Trotter split-step with h = 1.0 (1 substep)
  4. strang_h025    : Exact Strang split-step with h = 0.25 (4 substeps)

Saves incrementally to beyond_ipc/results/phase1/stiffness_D100.npz and plots fig_p1_1_stiffness.png.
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
)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase1")
OUT_NPZ = os.path.join(OUT_DIR, "stiffness_D100.npz")
OUT_PNG = os.path.join(OUT_DIR, "fig_p1_1_stiffness.png")

DELAY = 100
LAMS = np.linspace(-0.30, 1.00, 40, dtype=np.float32)
N_SEEDS = 3
INTEGRATORS = [
    ("rk4_h1", "rk4", 1),
    ("lie_trotter_h1", "lie_trotter", 1),
    ("strang_h025", "strang", 4),
    ("rk4_h01", "rk4", 10),
]
TASKS = ["d2_bilin", "d1_lin"]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Phase 1.1 Stiffness] Device={device}, D={DELAY}, {len(LAMS)} lams x {N_SEEDS} seeds x 2 tasks batched", flush=True)

    omega = torch.tensor(OMEGA_HET_DEFAULT, device=device)
    lam_one = np.repeat(LAMS, N_SEEDS)
    M_one = len(lam_one)
    # Batch both tasks (d2_bilin and d1_lin) together since they share the exact same input sequence u!
    u_tr, y_tr_nl, u_va, y_va_nl, u_te, y_te_nl = make_cue_dataset(DELAY, "d2_bilin", M_one, device, seed=0)
    _, y_tr_lin, _, y_va_lin, _, y_te_lin = make_cue_dataset(DELAY, "d1_lin", M_one, device, seed=0)
    y_tr = torch.cat([y_tr_nl, y_tr_lin], dim=0)
    y_va = torch.cat([y_va_nl, y_va_lin], dim=0)
    y_te = torch.cat([y_te_nl, y_te_lin], dim=0)
    lam_both = np.concatenate([lam_one, lam_one])

    results = {}
    div_counts = {}
    t0 = time.time()

    for name, integ, substeps in INTEGRATORS:
        ts = time.time()
        torch.manual_seed(1000)
        model = BatchedSLON(
            torch.tensor(lam_both, device=device),
            omega,
            num_nodes=N_NODES_DEFAULT,
            integrator=integ,
            substeps=substeps,
        ).to(device)
        ckpt_chunk = 25 if substeps >= 4 else 0
        r2, div = train_batched_slon(
            model, u_tr, y_tr, u_va, y_va, u_te, y_te,
            epochs=25, batch_size=128, lr=1e-2, ckpt_chunk=ckpt_chunk,
        )
        for ti, task in enumerate(TASKS):
            sl = slice(ti * M_one, (ti + 1) * M_one)
            r2_2d = r2[sl].reshape(len(LAMS), N_SEEDS)
            div_2d = div[sl].reshape(len(LAMS), N_SEEDS)
            results[f"{task}__{name}"] = r2_2d
            div_counts[f"{task}__{name}"] = div_2d
            mean_r2 = r2_2d.mean(axis=1)
            def at_lam(val):
                idx = int(np.argmin(np.abs(LAMS - val)))
                return mean_r2[idx]
            print(
                f"  [{task:8s} | {name:14s}] ({time.time()-ts:5.1f}s) "
                f"lam=0.0:{at_lam(0.0):5.1f}%  0.2:{at_lam(0.2):5.1f}%  "
                f"0.4:{at_lam(0.4):5.1f}%  0.6:{at_lam(0.6):5.1f}%  "
                f"0.8:{at_lam(0.8):5.1f}%  1.0:{at_lam(1.0):5.1f}%  "
                f"diverged={int(div_2d.sum())}/{M_one}",
                flush=True,
            )

        # Save incrementally after each integrator
        save_dict = {"delay": DELAY, "lams": LAMS, "n_seeds": N_SEEDS}
        for k, v in results.items():
            save_dict[f"r2__{k}"] = v
        for k, v in div_counts.items():
            save_dict[f"div__{k}"] = v
        np.savez(OUT_NPZ, **save_dict)

    print(f"[Phase 1.1] Saved {OUT_NPZ} (total {(time.time()-t0)/60:.2f} min)", flush=True)

    # Diagnostic plot
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), sharey=True, constrained_layout=True)
    styles = {
        "rk4_h1": dict(color="#1f77b4", lw=2.2, ls="-", marker="o", ms=3.5, label=r"RK4 ($h=1.0$, baseline)"),
        "rk4_h01": dict(color="#d62728", lw=2.0, ls="--", marker="s", ms=3.0, label=r"RK4 ($h=0.1$, 10 substeps)"),
        "lie_trotter_h1": dict(color="#2ca02c", lw=1.8, ls="-.", label=r"Lie-Trotter exact ($h=1.0$)"),
        "strang_h025": dict(color="#9467bd", lw=2.0, ls=":", marker="^", ms=3.0, label=r"Strang exact ($h=0.25$)"),
    }
    for ax, task, title in [
        (axes[0], "d2_bilin", r"(a) Nonlinear ($y = \sqrt{3}\,ab$, $D=100$)"),
        (axes[1], "d1_lin", r"(b) Linear ($y = a$, $D=100$)"),
    ]:
        for name, _, _ in INTEGRATORS:
            arr = results[f"{task}__{name}"]
            mu = arr.mean(axis=1)
            sd = arr.std(axis=1)
            st = styles[name]
            ax.plot(LAMS, mu, **st)
            ax.fill_between(LAMS, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100),
                            color=st["color"], alpha=0.14)
        ax.axvline(0.0, color="black", lw=1.0, ls=":", alpha=0.6)
        ax.axvline(0.6, color="gray", lw=1.0, ls="--", alpha=0.6)
        ax.set_xlabel(r"Bifurcation parameter $\lambda$")
        ax.set_title(title)
        ax.set_xlim(LAMS[0], LAMS[-1])
        ax.set_ylim(-2, 104)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel(r"Test $R^2$ (%)")
    axes[0].legend(loc="lower left", fontsize=8.5, framealpha=0.9)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[Phase 1.1] Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
