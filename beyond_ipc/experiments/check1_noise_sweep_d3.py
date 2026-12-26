"""Check 1: Noise-sweep mechanism test for the 1/d fading bound (sigma_bg = 0.20 vs 0.05).

Re-runs the exact Phase 1.3 slice (16 delays D in [10, 300] x 40 lambdas in [-0.60, +0.50] x 2 seeds)
for d1_lin (P_1), d2_bilin (sqrt(3)*ab), d2_leg (P_2), and d3_leg (P_3) at sigma_bg = 0.20 (4x higher
than Phase 1.3's sigma_bg = 0.05), all 4 tasks batched into one GPU pass (~8-10 min on H200).

Diagnostic test:
  - If Delta c_80(d) = c_80(d; 0.05) - c_80(d; 0.20) scales as (1/d) * ln(4) = (1.39, 0.69, 0.46),
    then the degree-d signal genuinely decays as exp(d * lam * D) against d-independent linear noise.
  - If Delta c_80(d) is constant ~ ln(4) = 1.39 across all d, then the decay rate is exp(lam * D)
    and the d-dependence enters through initial amplitude attenuation.

Saves to beyond_ipc/results/phase1/check1_noise_sweep_d3.npz and prints exact comparison table.
"""
import math
import os
import sys
import time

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
from beyond_ipc.experiments.phase1_cubic_d3 import (
    DELAYS,
    LAMS,
    N_SEEDS,
    OUT_NPZ as BASE_NPZ,
    SHARED_TASKS,
    extract_cliff,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase1")
OUT_NPZ = os.path.join(OUT_DIR, "check1_noise_sweep_d3.npz")
SIGMA_HIGH = 0.20
SIGMA_LOW = 0.05


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Check 1 Noise Sweep] sigma_bg={SIGMA_HIGH} vs {SIGMA_LOW} (4x), {len(DELAYS)} delays x {len(LAMS)} lams x {N_SEEDS} seeds", flush=True)

    omega = torch.tensor(OMEGA_HET_DEFAULT, device=device)
    lam_one = np.repeat(LAMS, N_SEEDS)
    M_one = len(lam_one)
    n_l, n_d = len(LAMS), len(DELAYS)
    lam_shared = np.tile(lam_one, len(SHARED_TASKS))

    grids_hi = {k: np.full((n_l, n_d), np.nan, dtype=np.float32) for k in SHARED_TASKS}
    t0 = time.time()

    for j, d in enumerate(DELAYS):
        td = time.time()
        y_trs, y_vas, y_tes = [], [], []
        for tk in SHARED_TASKS:
            u_tr, y_tr, u_va, y_va, u_te, y_te = make_cue_dataset(
                int(d), tk, M_one, device, noise_std=SIGMA_HIGH, seed=0,
            )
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
            grids_hi[tk][:, j] = r2[ti * M_one : (ti + 1) * M_one].reshape(n_l, N_SEEDS).mean(axis=1)
        if (j + 1) % 4 == 0 or j == 0 or j == n_d - 1:
            print(
                f"  D={d:3d} ({j+1:2d}/{n_d}, {time.time()-td:4.1f}s) "
                + " | ".join(f"{tk}:{grids_hi[tk][:, j].max():5.1f}%" for tk in SHARED_TASKS),
                flush=True,
            )

    save_dict = {
        "delays": np.array(DELAYS, dtype=np.int32),
        "lams": LAMS,
        "sigma_high": SIGMA_HIGH,
        "sigma_low": SIGMA_LOW,
    }
    for tk in SHARED_TASKS:
        save_dict[f"grid_hi__{tk}"] = grids_hi[tk]
    np.savez(OUT_NPZ, **save_dict)

    # Compare directly against baseline sigma_bg = 0.05
    base = np.load(BASE_NPZ)
    ds_arr = np.array(DELAYS, dtype=np.float32)
    ln4 = math.log(SIGMA_HIGH / SIGMA_LOW)  # 1.3863
    print(f"\n=== Check 1 Comparison (sigma_bg: {SIGMA_LOW} -> {SIGMA_HIGH}, ln(4) = {ln4:.3f}) ===", flush=True)
    print("  Task      | c80(0.05) | c80(0.20) | Delta_c80 | c50(0.05) | c50(0.20) | Delta_c50 | Pred (1/d)*ln4", flush=True)
    deg_map = {"d1_lin": 1, "d2_bilin": 2, "d2_leg": 2, "d3_leg": 3}
    for tk in SHARED_TASKS:
        _, c50_lo, _ = extract_cliff(base[f"grid__{tk}"], ds_arr, LAMS, frac=0.50)
        _, c80_lo, _ = extract_cliff(base[f"grid__{tk}"], ds_arr, LAMS, frac=0.80)
        _, c50_hi, _ = extract_cliff(grids_hi[tk], ds_arr, LAMS, frac=0.50)
        _, c80_hi, _ = extract_cliff(grids_hi[tk], ds_arr, LAMS, frac=0.80)
        d_val = deg_map[tk]
        print(
            f"  {tk:9s} |   {c80_lo:6.2f}  |   {c80_hi:6.2f}  |   {c80_lo-c80_hi:+6.2f}  |   {c50_lo:6.2f}  |   {c50_hi:6.2f}  |   {c50_lo-c50_hi:+6.2f}  |     {ln4/d_val:6.2f}",
            flush=True,
        )
    print(f"[Check 1] Saved {OUT_NPZ} (total {(time.time()-t0)/60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
