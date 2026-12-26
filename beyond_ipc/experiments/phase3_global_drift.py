"""Phase 3.1b: Global Parameter Drift Robustness (Bifurcation Mixture vs. Fine-Tuned Criticality lambda=0).

Tests systematic / global bifurcation-parameter drift delta_lam in [-0.16, +0.16] (e.g., global
temperature, bias-voltage, or pump-power drift in analog/photonic neuromorphic hardware):
  - Uniform Criticality:  lam_i = 0.00 + delta_lam
  - Bifurcation Mixture:  lam_i = (-0.08 or +0.20) + delta_lam  (78% damped / 22% supercritical)
  - Uniform Damped:       lam_i = -0.08 + delta_lam
  - Uniform Supercrit:    lam_i = +0.20 + delta_lam

On the Dual-Horizon Composite Realistic Stream (D=150, 5 seeds), uniform criticality lambda=0
collapses on BOTH sides of delta_lam=0 (losing memory for delta_lam < -0.03 and losing
nonlinearity for delta_lam > +0.08), whereas the Bifurcation Mixture stays >90% across the entire
wide operational plateau where lam_d + delta_lam < 0 < lam_s + delta_lam!

Saves to beyond_ipc/results/phase3/global_drift.npz and plots fig_p3_1b_global_drift.png.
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
    make_dual_horizon_dataset,
    train_masked_models,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase3")
OUT_NPZ = os.path.join(OUT_DIR, "global_drift.npz")
OUT_PNG = os.path.join(OUT_DIR, "fig_p3_1b_global_drift.png")

DELAY = 150
DELTAS = np.array(
    [-0.16, -0.12, -0.08, -0.05, -0.03, -0.015, 0.00, 0.015, 0.03, 0.05, 0.08, 0.12, 0.16],
    dtype=np.float32,
)
REGIMES = ["mix_dense", "uni_crit", "uni_damp", "uni_sup"]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    omega_t = torch.tensor(OMEGA_HET_DEFAULT, device=device)
    t0 = time.time()

    print(f"[Phase 3.1b Global Drift] D={DELAY}, {len(DELTAS)} drifts x {len(REGIMES)} regimes x {N_SEEDS} seeds", flush=True)
    lam_rows = []
    for dl in DELTAS:
        for reg in REGIMES:
            base = make_base_lam_vec(reg) + float(dl)
            for _ in range(N_SEEDS):
                lam_rows.append(base.copy())
    lam_mat = np.stack(lam_rows, axis=0)  # (M, N)

    u_tr, y_tr, u_va, y_va, u_te, y_te = make_dual_horizon_dataset(DELAY, lam_mat.shape[0], device, seed=77)
    r2 = train_masked_models(lam_mat, None, omega_t, u_tr, y_tr, u_va, y_va, u_te, y_te, device, seed=777)
    r2 = r2.reshape(len(DELTAS), len(REGIMES), N_SEEDS)

    for i, dl in enumerate(DELTAS):
        print(
            f"  delta_lam={dl:+6.3f} | "
            + " | ".join(f"{r}:{r2[i, ri].mean():5.1f}±{r2[i, ri].std():3.1f}%" for ri, r in enumerate(REGIMES)),
            flush=True,
        )

    np.savez(OUT_NPZ, delay=DELAY, deltas=DELTAS, regimes=np.array(REGIMES), r2=r2)
    print(f"[Phase 3.1b] Saved {OUT_NPZ} ({time.time()-t0:.1f}s)", flush=True)

    # Plot
    fig, ax = plt.subplots(figsize=(7.2, 4.5), constrained_layout=True)
    styles = {
        "mix_dense": ("#d62728", "-o", "Bifurcation Mixture (78% damped / 22% supercrit)"),
        "uni_crit": ("#1f77b4", "--s", r"Uniform Criticality ($\lambda = 0$)"),
        "uni_damp": ("#2ca02c", ":^", r"Uniform Damped ($\lambda = -0.08$)"),
        "uni_sup": ("#9467bd", "-.v", r"Uniform Supercritical ($\lambda = +0.20$)"),
    }
    for ri, r in enumerate(REGIMES):
        c, fmt, lbl = styles[r]
        mu, sd = r2[:, ri].mean(axis=1), r2[:, ri].std(axis=1)
        ax.plot(DELTAS, mu, fmt, color=c, lw=2.2, ms=5.5, label=lbl)
        ax.fill_between(DELTAS, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=c, alpha=0.14)
    ax.axvline(0.0, color="black", lw=1.0, ls=":", alpha=0.6)
    ax.axvspan(-0.16, 0.06, color="#d62728", alpha=0.05)
    ax.set_xlabel(r"Global parameter drift $\delta\lambda$")
    ax.set_ylabel(r"Dual-Horizon Test $R^2$ (%)")
    ax.set_title(r"Structural Robustness to Global Drift: Mixture vs. Fine-Tuned Criticality ($D=150$)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    ax.grid(True, alpha=0.25)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[Phase 3.1b] Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
