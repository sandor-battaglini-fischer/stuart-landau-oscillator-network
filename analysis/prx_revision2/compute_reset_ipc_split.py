"""Compute linear, nonlinear (deg. 2-3), phase-only, amplitude-only capacities
and mean memory lag for the SINGLE reset-to-zero experiment (untrained N=50 SL
network, z(0)=0, T=200, 3 seeds, rk4_h1) using THREE INDEPENDENT episode
datasets:
  - M_train = 24000 episodes to fit ridge-regularized linear readouts
  - M_val   =  6000 episodes to select per-target ridge alpha and gate (R^2_val > 0)
  - M_test  =  6000 held-out episodes to evaluate out-of-sample R^2

Uses an extended orthonormal Legendre basis (deg-2 cross-terms up to lag 60,
deg-3 cross-terms up to lags 30 / 25) uniformly across all lambda so longer-lag
nonlinear interactions near the bifurcation are not truncated.

Saves results to results/prx_revision2/reset_capacity_results_split.json.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from utils.model_factory import build_oscillator

OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision2")
OUT_JSON = os.path.join(OUT_DIR, "reset_capacity_results_split.json")

LAMBDAS_13 = [
    -0.50, -0.40, -0.30, -0.20, -0.10, -0.05,
    0.00, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50,
]
SEEDS = [0, 1, 2]

M_TRAIN = 24000
M_VAL = 6000
M_TEST = 6000
T_LEN = 200
N_NODES = 50
OMEGA = 2.0 * math.pi / 28.0
ALPHA = 0.04
GAMMA_REAL = -0.10
GAMMA_IMAG = 0.0

RIDGE_ALPHAS = [0.0, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e5]


def build_reset_legendre_targets(u: np.ndarray):
    """Build raw Legendre polynomial target matrices for degrees 1, 2, 3
    from u of shape (T_LEN, M_EPISODES) ~ Uniform[-1, 1].

    Column tau-1 corresponds to lag tau (i.e. u[T_LEN - tau, :]).
    Targets are NOT normalized using test statistics; centering is done
    strictly using training-set means inside fit_eval_capacity.
    """
    ul = u[::-1, :].astype(np.float64)  # (T_LEN, M): index 0 is tau=1
    p1 = ul
    p2 = 0.5 * (3.0 * ul * ul - 1.0)
    p3 = 0.5 * (5.0 * ul * ul * ul - 3.0 * ul)

    # Degree 1: all lags 1..T_LEN (200 targets)
    Y1 = np.stack([p1[t] for t in range(T_LEN)], axis=1)

    # Degree 2: P2(tau=1..T_LEN) + P1(t1)*P1(t2) (1 <= t1 < t2 <= 60) -> 1970 targets
    c2 = [p2[t] for t in range(T_LEN)]
    for t1 in range(60):
        for t2 in range(t1 + 1, 60):
            c2.append(p1[t1] * p1[t2])
    Y2 = np.stack(c2, axis=1)

    # Degree 3: P3(tau=1..T_LEN) + P2(t1)*P1(t2) (t1!=t2<=30) + P1*P1*P1 (<=25) -> 3370 targets
    c3 = [p3[t] for t in range(T_LEN)]
    for t1 in range(30):
        for t2 in range(30):
            if t1 != t2:
                c3.append(p2[t1] * p1[t2])
    for t1 in range(25):
        for t2 in range(t1 + 1, 25):
            for t3 in range(t2 + 1, 25):
                c3.append(p1[t1] * p1[t2] * p1[t3])
    Y3 = np.stack(c3, axis=1)

    return Y1, Y2, Y3


def fit_eval_capacity(
    feat_tr: np.ndarray,
    Y_tr: np.ndarray,
    feat_va: np.ndarray,
    Y_va: np.ndarray,
    feat_te: np.ndarray,
    Y_te: np.ndarray,
):
    """Fit ridge-regularized linear readouts on (feat_tr, Y_tr), select per-target
    ridge penalty exclusively on independent (feat_va, Y_va) with a validation
    generalization gate (R^2_val > 0, else constant predictor -> R^2_test = 0),
    and evaluate out-of-sample R^2 on independent (feat_te, Y_te).
    """
    x_mean = feat_tr.mean(axis=0, keepdims=True)
    y_mean = Y_tr.mean(axis=0, keepdims=True)
    Xc_tr = feat_tr - x_mean
    Yc_tr = Y_tr - y_mean
    Xc_va = feat_va - x_mean
    Xc_te = feat_te - x_mean

    # Scale features by training RMS so ridge grid is scale-invariant across full/phase/amp
    scale = float(np.sqrt(np.mean(Xc_tr ** 2))) + 1e-12
    Xc_tr_s = Xc_tr / scale
    Xc_va_s = Xc_va / scale
    Xc_te_s = Xc_te / scale

    U, s, Vt = np.linalg.svd(Xc_tr_s, full_matrices=False)
    if s.size == 0 or s[0] < 1e-14:
        return np.zeros(Y_te.shape[1], dtype=np.float64), 0

    keep = s > (1e-10 * s[0])
    U = U[:, keep]
    s = s[keep]
    Vt = Vt[keep, :]
    rank = int(s.size)

    UtY = U.T @ Yc_tr        # (rank, K)
    XV_va = Xc_va_s @ Vt.T   # (M_val, rank)
    XV_te = Xc_te_s @ Vt.T   # (M_test, rank)

    ss_tot_va = np.sum((Y_va - Y_va.mean(axis=0, keepdims=True)) ** 2, axis=0)
    ss_tot_te = np.sum((Y_te - Y_te.mean(axis=0, keepdims=True)) ** 2, axis=0)

    K = Y_tr.shape[1]
    best_r2_va = np.full(K, -np.inf, dtype=np.float64)
    best_idx = np.zeros(K, dtype=np.int64)
    r2_te_all = np.empty((len(RIDGE_ALPHAS), K), dtype=np.float64)

    for i, a in enumerate(RIDGE_ALPHAS):
        filt = s / (s * s + a)
        Yp_va = (XV_va * filt[None, :]) @ UtY + y_mean
        ss_res_va = np.sum((Y_va - Yp_va) ** 2, axis=0)
        r2_va = np.where(ss_tot_va > 1e-18, 1.0 - ss_res_va / np.maximum(ss_tot_va, 1e-18), 0.0)
        better = r2_va > best_r2_va
        best_r2_va = np.where(better, r2_va, best_r2_va)
        best_idx = np.where(better, i, best_idx)

        Yp_te = (XV_te * filt[None, :]) @ UtY + y_mean
        ss_res_te = np.sum((Y_te - Yp_te) ** 2, axis=0)
        r2_te_all[i] = np.where(ss_tot_te > 1e-18, 1.0 - ss_res_te / np.maximum(ss_tot_te, 1e-18), 0.0)

    chosen_r2_te = r2_te_all[best_idx, np.arange(K)]
    caps = np.where(best_r2_va > 0.0, np.clip(chosen_r2_te, 0.0, 1.0), 0.0)
    return caps, rank


@torch.no_grad()
def extract_features(model, u_tensor: torch.Tensor, device: torch.device, chunk_size: int = 2000):
    """Run all episodes in u_tensor (T, M, 1) from z(0)=0 and return
    (feat_full, feat_phase, feat_amp) at t=T, or None if non-finite.
    """
    model.eval()
    m_ep = u_tensor.shape[1]
    zr_list, zi_list = [], []
    for start in range(0, m_ep, chunk_size):
        chunk = u_tensor[:, start : start + chunk_size, :].to(device)
        ret = model(chunk, random_init=None, record=True)
        zr_list.append(ret["rec_z_real"][:, -1, :].cpu().numpy().astype(np.float64))
        zi_list.append(ret["rec_z_imag"][:, -1, :].cpu().numpy().astype(np.float64))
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
    return feat_full, feat_phase, feat_amp


@torch.no_grad()
def evaluate_one(
    model,
    u_tr_tensor: torch.Tensor,
    Y_tr: tuple,
    u_va_tensor: torch.Tensor,
    Y_va: tuple,
    u_te_tensor: torch.Tensor,
    Y_te: tuple,
    device: torch.device,
):
    feats_tr = extract_features(model, u_tr_tensor, device)
    feats_va = extract_features(model, u_va_tensor, device)
    feats_te = extract_features(model, u_te_tensor, device)
    if feats_tr is None or feats_va is None or feats_te is None:
        return None

    full_tr, phase_tr, amp_tr = feats_tr
    full_va, phase_va, amp_va = feats_va
    full_te, phase_te, amp_te = feats_te
    Y1_tr, Y2_tr, Y3_tr = Y_tr
    Y1_va, Y2_va, Y3_va = Y_va
    Y1_te, Y2_te, Y3_te = Y_te

    c1_vec, rank = fit_eval_capacity(full_tr, Y1_tr, full_va, Y1_va, full_te, Y1_te)
    c2_vec, _ = fit_eval_capacity(full_tr, Y2_tr, full_va, Y2_va, full_te, Y2_te)
    c3_vec, _ = fit_eval_capacity(full_tr, Y3_tr, full_va, Y3_va, full_te, Y3_te)

    cp1_vec, _ = fit_eval_capacity(phase_tr, Y1_tr, phase_va, Y1_va, phase_te, Y1_te)
    ca1_vec, _ = fit_eval_capacity(amp_tr, Y1_tr, amp_va, Y1_va, amp_te, Y1_te)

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
        m_train=M_TRAIN,
        m_val=M_VAL,
        m_test=M_TEST,
    )


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Running independent train/val/test per-target ridge reset IPC on {device} "
        f"(M_train={M_TRAIN}, M_val={M_VAL}, M_test={M_TEST})",
        flush=True,
    )
    t0 = time.perf_counter()
    results = []

    for seed in SEEDS:
        u_tr = np.random.default_rng(3030 + seed).uniform(-1.0, 1.0, size=(T_LEN, M_TRAIN))
        u_va = np.random.default_rng(13030 + seed).uniform(-1.0, 1.0, size=(T_LEN, M_VAL))
        u_te = np.random.default_rng(23030 + seed).uniform(-1.0, 1.0, size=(T_LEN, M_TEST))

        u_tr_tensor = torch.from_numpy(u_tr.astype(np.float32)).unsqueeze(-1)
        u_va_tensor = torch.from_numpy(u_va.astype(np.float32)).unsqueeze(-1)
        u_te_tensor = torch.from_numpy(u_te.astype(np.float32)).unsqueeze(-1)

        Y_tr = build_reset_legendre_targets(u_tr)
        Y_va = build_reset_legendre_targets(u_va)
        Y_te = build_reset_legendre_targets(u_te)

        for lam in LAMBDAS_13:
            torch.manual_seed(1000 + seed)
            model = build_oscillator(
                "sl", 1, N_NODES, 10, 1.0, ALPHA, OMEGA, 0.01,
                lambda_param=lam, gamma_real=GAMMA_REAL, gamma_imag=GAMMA_IMAG,
                use_tanh=True, integrator="rk4", substeps=1,
            ).to(device)
            m = evaluate_one(model, u_tr_tensor, Y_tr, u_va_tensor, Y_va, u_te_tensor, Y_te, device)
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
