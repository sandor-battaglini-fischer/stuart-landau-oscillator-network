"""Compute linear, nonlinear (deg. 2-3), phase-only, amplitude-only capacities
and mean memory lag for the SINGLE reset-to-zero experiment (untrained N=50 SL
network, z(0)=0, T=200, M=4000 episodes, 3 seeds, rk4_h1).

Saves results to results/prx_revision2/reset_capacity_results.json.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch
from scipy.stats import chi2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from utils.model_factory import build_oscillator

OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision2")
OUT_JSON = os.path.join(OUT_DIR, "reset_capacity_results.json")

LAMBDAS_13 = [
    -0.50, -0.40, -0.30, -0.20, -0.10, -0.05,
    0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50,
]
SEEDS = [0, 1, 2]

M_EPISODES = 4000
T_LEN = 200
N_NODES = 50
OMEGA = 2.0 * math.pi / 28.0
ALPHA = 0.04
GAMMA_REAL = -0.10
GAMMA_IMAG = 0.0


def build_reset_legendre_targets(u: np.ndarray):
    """Build normalized, mean-zero orthonormal Legendre target matrices for
    degrees 1, 2, 3 from u of shape (T_LEN, M_EPISODES) ~ Uniform[-1, 1].

    Column tau-1 corresponds to lag tau (i.e. u[T_LEN - tau, :]).
    """
    # Lagged arrays: ul[tau] has shape (M_EPISODES,) for tau = 1..T_LEN
    ul = u[::-1, :].astype(np.float64)  # (T_LEN, M): index 0 is tau=1
    p1 = ul
    p2 = 0.5 * (3.0 * ul * ul - 1.0)
    p3 = 0.5 * (5.0 * ul * ul * ul - 3.0 * ul)

    def normalize_cols(cols):
        Y = np.stack(cols, axis=1)  # (M, K)
        Y = Y - Y.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(Y, axis=0, keepdims=True)
        return Y / np.maximum(norms, 1e-15)

    # Degree 1: all lags 1..T_LEN (200 targets)
    Y1 = normalize_cols([p1[t] for t in range(T_LEN)])

    # Degree 2: P2(tau=1..T_LEN) + P1(t1)*P1(t2) (1 <= t1 < t2 <= 30, matching SM IPC)
    # Plus check long-lag pairs separately in diagnostics if needed
    c2 = [p2[t] for t in range(T_LEN)]
    for t1 in range(30):
        for t2 in range(t1 + 1, 30):
            c2.append(p1[t1] * p1[t2])
    Y2 = normalize_cols(c2)

    # Degree 3: P3(tau=1..T_LEN) + P2(t1)*P1(t2) (t1!=t2<=20) + P1*P1*P1 (<=15)
    # (Matches SM IPC basis, extended on self-terms to full T_LEN=200)
    c3 = [p3[t] for t in range(T_LEN)]
    for t1 in range(20):
        for t2 in range(20):
            if t1 != t2:
                c3.append(p2[t1] * p1[t2])
    for t1 in range(15):
        for t2 in range(t1 + 1, 15):
            for t3 in range(t2 + 1, 15):
                c3.append(p1[t1] * p1[t2] * p1[t3])
    Y3 = normalize_cols(c3)

    return Y1, Y2, Y3


def compute_capacity_svd(features: np.ndarray, Y: np.ndarray, p_val: float = 1e-4):
    """Thresholded per-target R^2 using thin SVD of centered features (M, D)."""
    m_ep = features.shape[0]
    fc = features - features.mean(axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(fc, full_matrices=False)
    if s.size == 0 or s[0] < 1e-14:
        return np.zeros(Y.shape[1], dtype=np.float64), 0
    keep = s > (1e-10 * s[0])
    U_eff = U[:, keep]
    rank = int(U_eff.shape[1])
    eps = float(chi2.ppf(1.0 - p_val, df=rank) / m_ep)
    proj = U_eff.T @ Y
    caps = np.sum(proj * proj, axis=0)
    return np.where(caps >= eps, caps, 0.0), rank


@torch.no_grad()
def evaluate_one(model, u_tensor: torch.Tensor, Y1, Y2, Y3):
    model.eval()
    zr_list, zi_list = [], []
    for start in range(0, M_EPISODES, 500):
        chunk = u_tensor[:, start : start + 500, :]
        ret = model(chunk, random_init=None, record=True)
        zr_list.append(ret["rec_z_real"][:, -1, :].numpy().astype(np.float64))
        zi_list.append(ret["rec_z_imag"][:, -1, :].numpy().astype(np.float64))
    zr = np.concatenate(zr_list, axis=0)
    zi = np.concatenate(zi_list, axis=0)
    if not (np.isfinite(zr).all() and np.isfinite(zi).all()):
        return None

    amp = np.sqrt(zr * zr + zi * zi)
    safe_amp = np.maximum(amp, 1e-12)
    cos_th = zr / safe_amp
    sin_th = zi / safe_amp

    feat_full = np.concatenate([zr, zi], axis=1)
    feat_phase = np.concatenate([cos_th, sin_th], axis=1)
    feat_amp = amp

    # Full state: linear (deg 1) + nonlinear (deg 2, deg 3)
    c1_vec, rank = compute_capacity_svd(feat_full, Y1)
    c2_vec, _ = compute_capacity_svd(feat_full, Y2)
    c3_vec, _ = compute_capacity_svd(feat_full, Y3)

    # Phase-only and Amplitude-only (linear deg 1, plus deg 2-3 for completeness)
    cp1_vec, _ = compute_capacity_svd(feat_phase, Y1)
    ca1_vec, _ = compute_capacity_svd(feat_amp, Y1)

    c1 = float(c1_vec.sum())
    c2 = float(c2_vec.sum())
    c3 = float(c3_vec.sum())
    c_nl = c2 + c3
    c_tot = c1 + c_nl

    lags = np.arange(1, T_LEN + 1, dtype=np.float64)
    mean_lag = float(np.sum(lags * c1_vec) / (c1 + 1e-12)) if c1 > 0 else 0.0

    return dict(
        c1=c1,
        c2=c2,
        c3=c3,
        c_nl=c_nl,
        c_tot=c_tot,
        c_phase=float(cp1_vec.sum()),
        c_amp=float(ca1_vec.sum()),
        mean_lag=mean_lag,
        rank=rank,
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.perf_counter()
    results = []

    for seed in SEEDS:
        rng = np.random.default_rng(3030 + seed)
        u = rng.uniform(-1.0, 1.0, size=(T_LEN, M_EPISODES))
        u_tensor = torch.from_numpy(u.astype(np.float32)).unsqueeze(-1)
        Y1, Y2, Y3 = build_reset_legendre_targets(u)

        for lam in LAMBDAS_13:
            torch.manual_seed(1000 + seed)
            model = build_oscillator(
                "sl", 1, N_NODES, 10, 1.0, ALPHA, OMEGA, 0.01,
                lambda_param=lam, gamma_real=GAMMA_REAL, gamma_imag=GAMMA_IMAG,
                use_tanh=True, integrator="rk4", substeps=1,
            )
            m = evaluate_one(model, u_tensor, Y1, Y2, Y3)
            if m is not None:
                results.append({"lam": lam, "seed": seed, **m})
        print(f"[seed {seed}] done in {time.perf_counter() - t0:.1f}s", flush=True)

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved {len(results)} records -> {OUT_JSON} ({time.perf_counter() - t0:.1f}s)\n")
    print(f"{'lam':>6s} | {'C_tot':>6s} | {'C_lin':>6s} | {'C_nl':>6s} (C2/C3)      | {'Phase':>6s} | {'Amp':>6s} | {'Lag':>6s}")
    print("-" * 78)
    for lam in LAMBDAS_13:
        rs = [r for r in results if abs(r["lam"] - lam) < 1e-9]
        def avg(k): return float(np.mean([r[k] for r in rs]))
        print(
            f"{lam:+6.2f} | {avg('c_tot'):6.2f} | {avg('c1'):6.2f} | "
            f"{avg('c_nl'):6.2f} ({avg('c2'):5.2f}/{avg('c3'):5.2f}) | "
            f"{avg('c_phase'):6.2f} | {avg('c_amp'):6.2f} | {avg('mean_lag'):6.1f}"
        )


if __name__ == "__main__":
    main()
