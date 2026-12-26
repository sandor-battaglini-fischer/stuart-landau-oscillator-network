"""Check 2: Reconcile Fig. 4(a) vs Fig. 4(b) modular gap under the EXACT Fig. 24 protocol (10 seeds + p-values).

Runs the directional inter-population coupling ablation (dense, modular, damp_to_sup, sup_to_damp)
at p = 0.78 (39 damped, 11 supercrit) using the EXACT legacy Fig. 24 task & training protocol:
  - 60 pre-cue U[-1,1] distractors (replaced, not added) -> cue a (10 steps) -> D-step wait (sigma=0.20)
    -> cue c (10 steps) -> 8-step gap -> cue d (10 steps) -> 2-step readout
  - epochs = 25, batch_size = 128, lr = 1e-2, 10 seeds at D = 150 and D = 300
  - Reports mean +- std and paired t-test / Wilcoxon p-values comparing dense, sup_to_damp, damp_to_sup vs modular.

Saves to beyond_ipc/results/phase3/directional_reconciled.npz.
"""
import math
import os
import sys
import time

import numpy as np
import torch
from scipy import stats

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from beyond_ipc.common.slon_gpu import N_NODES_DEFAULT, OMEGA_HET_DEFAULT
from beyond_ipc.experiments.phase3_mixture_robustness import (
    LAM_DAMP,
    LAM_SUP,
    N_DAMP,
    train_masked_models,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase3")
OUT_NPZ = os.path.join(OUT_DIR, "directional_reconciled.npz")

TOPOS = ["dense", "modular", "damp_to_sup", "sup_to_damp"]
DELAYS = np.array([150, 300], dtype=np.int32)
N_SEEDS = 10
L_PRE = 60
CUE_LEN = 10
GAP_CD = 8
SIGMA_BG = 0.20


def make_fig24_lam_and_mask(kind: str):
    """Exact Fig. 24 node assignment (n_damp=39 evenly spaced across omega_het) + directional mask.
    Recall (xr @ w_rr)[dst] = sum_src xr[src] * w_rr[src, dst], so mask[src, dst] gates src -> dst.
    """
    N = N_NODES_DEFAULT
    is_damp = np.zeros(N, dtype=bool)
    damp_idx = np.round(np.linspace(0, N - 1, N_DAMP)).astype(int)
    is_damp[damp_idx] = True
    is_sup = ~is_damp

    lam_vec = np.where(is_damp, LAM_DAMP, LAM_SUP).astype(np.float32)
    mask = np.zeros((N, N), dtype=np.float32)
    if kind == "dense":
        mask[:, :] = 1.0
    elif kind == "modular":
        mask[np.ix_(is_damp, is_damp)] = 1.0
        mask[np.ix_(is_sup, is_sup)] = 1.0
    elif kind == "damp_to_sup":
        mask[np.ix_(is_damp, is_damp)] = 1.0
        mask[np.ix_(is_sup, is_sup)] = 1.0
        mask[np.ix_(is_damp, is_sup)] = 1.0
    elif kind == "sup_to_damp":
        mask[np.ix_(is_damp, is_damp)] = 1.0
        mask[np.ix_(is_sup, is_sup)] = 1.0
        mask[np.ix_(is_sup, is_damp)] = 1.0
    else:
        raise ValueError(kind)
    return lam_vec, mask


def make_fig24_dataset(delay: int, M: int, device: torch.device,
                       n_train: int = 1600, n_val: int = 400, n_test: int = 600, seed: int = 400):
    """Exact legacy Fig. 24 dual-horizon dataset (gap_cd=8, cue_len=10)."""
    rng = np.random.RandomState(seed + delay)
    N_tot = n_train + n_val + n_test
    T = L_PRE + CUE_LEN + delay + CUE_LEN + GAP_CD + CUE_LEN + 2
    u = rng.normal(0.0, SIGMA_BG, size=(N_tot, T)).astype(np.float32)
    u[:, :L_PRE] = rng.uniform(-1.0, 1.0, size=(N_tot, L_PRE)).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    c = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)
    d_cue = rng.uniform(-1.0, 1.0, size=(N_tot,)).astype(np.float32)

    t_a = L_PRE
    t_c = L_PRE + CUE_LEN + delay
    t_d = t_c + CUE_LEN + GAP_CD
    u[:, t_a : t_a + CUE_LEN] += a[:, None]
    u[:, t_c : t_c + CUE_LEN] += c[:, None]
    u[:, t_d : t_d + CUE_LEN] += d_cue[:, None]

    y_long = (a - a.mean()) / max(float(a.std()), 1e-6)
    cd = c * d_cue
    y_short = (cd - cd.mean()) / max(float(cd.std()), 1e-6)
    target = ((y_long + y_short) / math.sqrt(2.0)).astype(np.float32)

    y = np.broadcast_to(target[None, :], (M, N_tot)).copy()
    u_t = torch.from_numpy(u.T[:, :, None]).to(device)
    y_t = torch.from_numpy(y).to(device)
    i1 = n_train
    i2 = n_train + n_val
    return (
        u_t[:, :i1], y_t[:, :i1],
        u_t[:, i1:i2], y_t[:, i1:i2],
        u_t[:, i2:], y_t[:, i2:],
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    omega_t = torch.tensor(OMEGA_HET_DEFAULT, device=device)
    t0 = time.time()

    lams, masks = [], []
    for tp in TOPOS:
        lv, mk = make_fig24_lam_and_mask(tp)
        for _ in range(N_SEEDS):
            lams.append(lv)
            masks.append(mk)
    lam_mat = np.stack(lams, axis=0)
    mask_mat = np.stack(masks, axis=0)

    r2 = np.zeros((len(DELAYS), len(TOPOS), N_SEEDS), dtype=np.float32)
    print(f"[Check 2 Reconciled Directional Ablation] EXACT Fig. 24 protocol (gap_cd=8, epochs=25, {N_SEEDS} seeds)", flush=True)

    for di, d in enumerate(DELAYS):
        ts = time.time()
        u_tr, y_tr, u_va, y_va, u_te, y_te = make_fig24_dataset(int(d), lam_mat.shape[0], device, seed=700)
        res = train_masked_models(
            lam_mat, mask_mat, omega_t, u_tr, y_tr, u_va, y_va, u_te, y_te,
            device, epochs=25, batch_size=128, lr=1e-2, seed=42 + int(d),
        )
        r2[di] = res.reshape(len(TOPOS), N_SEEDS)
        print(f"\n  D={d:3d} ({time.time()-ts:5.1f}s):", flush=True)
        mod_vals = r2[di, 1]
        for ti, tp in enumerate(TOPOS):
            vals = r2[di, ti]
            if ti != 1:
                _, p_t = stats.ttest_rel(vals, mod_vals)
                _, p_w = stats.wilcoxon(vals, mod_vals)
                diff = vals.mean() - mod_vals.mean()
                print(f"    {tp:12s}: {vals.mean():5.2f} ± {vals.std():4.2f}%  (vs modular: {diff:+5.2f} pp, t-test p={p_t:.2e}, Wilcoxon p={p_w:.2e})", flush=True)
            else:
                print(f"    {tp:12s}: {vals.mean():5.2f} ± {vals.std():4.2f}%  (baseline)", flush=True)

    np.savez(OUT_NPZ, topos=np.array(TOPOS), delays=DELAYS, n_seeds=N_SEEDS, r2=r2)
    print(f"\n[Check 2] Saved {OUT_NPZ} (total {(time.time()-t0)/60:.2f} min)", flush=True)


if __name__ == "__main__":
    main()
