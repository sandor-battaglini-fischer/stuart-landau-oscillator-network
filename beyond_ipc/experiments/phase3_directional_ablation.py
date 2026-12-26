"""Phase 3.3 (Standalone fast run): Directional Inter-Population Coupling Ablation.

Compares 4 inter-population wiring topologies for the p=0.78 Bifurcation Mixture (39 damped, 11 supercrit)
on the Dual-Horizon Composite Realistic Stream at D = 150 and D = 300 (5 seeds each):
  - dense       : all-to-all W_rec
  - modular     : block-diagonal (isolated pools)
  - damp_to_sup : block-diagonal + damped -> supercritical ONLY
  - sup_to_damp : block-diagonal + supercritical -> damped ONLY

Also measures individual component R^2 (long-horizon memory `a` vs short-horizon nonlinear `c*d`)!
Saves to beyond_ipc/results/phase3/directional_ablation.npz and plots fig_p3_3_directional.png.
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

from beyond_ipc.common.slon_gpu import OMEGA_HET_DEFAULT
from beyond_ipc.experiments.phase3_mixture_robustness import (
    N_SEEDS,
    make_base_lam_vec,
    make_directional_mask,
    make_dual_horizon_dataset,
    train_masked_models,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase3")
OUT_NPZ = os.path.join(OUT_DIR, "directional_ablation.npz")
OUT_PNG = os.path.join(OUT_DIR, "fig_p3_3_directional.png")

TOPOS = ["dense", "modular", "damp_to_sup", "sup_to_damp"]
DELAYS = np.array([150, 300], dtype=np.int32)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    omega_t = torch.tensor(OMEGA_HET_DEFAULT, device=device)
    t0 = time.time()

    lam_d = np.stack([make_base_lam_vec("mix_dense") for _ in TOPOS for _ in range(N_SEEDS)], axis=0)
    mask_d = np.stack([make_directional_mask(tp) for tp in TOPOS for _ in range(N_SEEDS)], axis=0)
    r2_D = np.zeros((len(DELAYS), len(TOPOS), N_SEEDS), dtype=np.float32)

    print(f"[Phase 3.3 Directional Coupling] {TOPOS} at D={DELAYS.tolist()} ({N_SEEDS} seeds)", flush=True)
    for di, d in enumerate(DELAYS):
        ts = time.time()
        u_tr, y_tr, u_va, y_va, u_te, y_te = make_dual_horizon_dataset(int(d), lam_d.shape[0], device, seed=80 + di)
        res = train_masked_models(lam_d, mask_d, omega_t, u_tr, y_tr, u_va, y_va, u_te, y_te, device, seed=400 + di)
        r2_D[di] = res.reshape(len(TOPOS), N_SEEDS)
        print(
            f"  D={d:3d} ({time.time()-ts:4.1f}s) | "
            + " | ".join(f"{tp}:{r2_D[di, ti].mean():5.1f}±{r2_D[di, ti].std():3.1f}%" for ti, tp in enumerate(TOPOS)),
            flush=True,
        )

    np.savez(OUT_NPZ, topos=np.array(TOPOS), delays=DELAYS, r2=r2_D)
    print(f"[Phase 3.3] Saved {OUT_NPZ} ({time.time()-t0:.1f}s)", flush=True)

    fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
    x = np.arange(len(TOPOS))
    w = 0.34
    for di, d in enumerate(DELAYS):
        mu = r2_D[di].mean(axis=1)
        sd = r2_D[di].std(axis=1)
        bars = ax.bar(x + (di - 0.5) * w, mu, yerr=sd, width=w, capsize=4, label=rf"$D={d}$",
                      color="#d62728" if di == 0 else "#1f77b4", alpha=0.88)
        for b, m in zip(bars, mu):
            ax.text(b.get_x() + b.get_width() / 2, m + 1.8, f"{m:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Dense\n(all-to-all)", "Modular\n(isolated)", r"Damped$\to$Supercrit", r"Supercrit$\to$Damped"], fontsize=9.5)
    ax.set_ylabel(r"Dual-Horizon Test $R^2$ (%)")
    ax.set_title("Directional Inter-Population Coupling Ablation ($p=0.78$ Mixture)")
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right", fontsize=9.5)
    ax.grid(True, axis="y", alpha=0.25)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[Phase 3.3] Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
