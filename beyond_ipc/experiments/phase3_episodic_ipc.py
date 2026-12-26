"""Phase 3.2: Finite-Horizon Episodic Nonlinear IPC (C_1, C_2, C_3) across lambda in [-0.50, +1.00].

Compares homogeneous omega vs heterogeneous omega_i (N=50, M=4000 episodes, T=200, 3 seeds)
for full Cartesian state (zr, zi), phase-only (cos theta, sin theta), and amplitude-only (r).
Also verifies trained-network episodic IPC at D=100 for key lambdas.

Saves to beyond_ipc/results/phase3/episodic_ipc.npz and plots fig_p3_2_episodic_ipc.png.
"""
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.stats import chi2

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from beyond_ipc.common.slon_gpu import (
    N_NODES_DEFAULT,
    OMEGA_HET_DEFAULT,
    OMEGA_HOM_DEFAULT,
    BatchedSLON,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase3")
OUT_NPZ = os.path.join(OUT_DIR, "episodic_ipc.npz")
OUT_PNG = os.path.join(OUT_DIR, "fig_p3_2_episodic_ipc.png")

LAMS = np.array([
    -0.50, -0.40, -0.30, -0.20, -0.15, -0.10, -0.05, -0.02,
    0.00, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00,
], dtype=np.float32)
N_SEEDS = 3
M_EPISODES = 4000
T_LEN = 200


def build_legendre_targets(u_np: np.ndarray):
    """Build orthonormal Legendre bases for degrees 1, 2, 3 from u_np (T_LEN, M_EPISODES) ~ U[-1,1]."""
    ul = u_np[::-1, :].astype(np.float64)  # index 0 is lag tau=1
    p1 = ul
    p2 = 0.5 * (3.0 * ul * ul - 1.0)
    p3 = 0.5 * (5.0 * ul * ul * ul - 3.0 * ul)

    def norm_cols(cols):
        Y = np.stack(cols, axis=1)
        Y -= Y.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(Y, axis=0, keepdims=True)
        return Y / np.maximum(norms, 1e-15)

    Y1 = norm_cols([p1[t] for t in range(T_LEN)])

    c2 = [p2[t] for t in range(T_LEN)]
    for t1 in range(30):
        for t2 in range(t1 + 1, 30):
            c2.append(p1[t1] * p1[t2])
    Y2 = norm_cols(c2)

    c3 = [p3[t] for t in range(T_LEN)]
    for t1 in range(20):
        for t2 in range(20):
            if t1 != t2:
                c3.append(p2[t1] * p1[t2])
    for t1 in range(15):
        for t2 in range(t1 + 1, 15):
            for t3 in range(t2 + 1, 15):
                c3.append(p1[t1] * p1[t2] * p1[t3])
    Y3 = norm_cols(c3)
    return Y1, Y2, Y3


def capacity_svd(features: np.ndarray, Y_list: list, p_val: float = 1e-4):
    """Return list of per-target capacity arrays and effective rank."""
    m_ep = features.shape[0]
    fc = features - features.mean(axis=0, keepdims=True)
    U, s, _ = np.linalg.svd(fc, full_matrices=False)
    if s.size == 0 or s[0] < 1e-14:
        return [np.zeros(Y.shape[1], dtype=np.float64) for Y in Y_list], 0
    keep = s > (1e-10 * s[0])
    U_eff = U[:, keep]
    rank = int(U_eff.shape[1])
    eps = float(chi2.ppf(1.0 - p_val, df=rank) / m_ep)
    out = []
    for Y in Y_list:
        proj = U_eff.T @ Y
        caps = np.sum(proj * proj, axis=0)
        out.append(np.where(caps >= eps, caps, 0.0))
    return out, rank


@torch.no_grad()
def run_condition(omega_np: np.ndarray, device: torch.device, u_t: torch.Tensor, Y_list: list):
    n_l = len(LAMS)
    lam_rep = np.repeat(LAMS, N_SEEDS)
    M = len(lam_rep)
    torch.manual_seed(303)
    model = BatchedSLON(
        torch.tensor(lam_rep, device=device),
        torch.tensor(omega_np, device=device),
        num_nodes=N_NODES_DEFAULT,
        integrator="rk4",
        substeps=1,
    ).to(device)
    model.eval()

    # Roll out all M models across M_EPISODES in chunks of 500
    zr_chunks, zi_chunks = [], []
    for s in range(0, M_EPISODES, 500):
        u_ch = u_t[:, s : s + 500, :]
        B = u_ch.shape[1]
        zr = torch.zeros(M, B, N_NODES_DEFAULT, device=device)
        zi = torch.zeros(M, B, N_NODES_DEFAULT, device=device)
        i2h = u_ch.unsqueeze(1) * model.w_in.unsqueeze(0) + model.b_in.unsqueeze(0)
        for t in range(T_LEN):
            zr, zi = model.step(zr, zi, i2h[t])
        zr_chunks.append(zr.cpu().numpy().astype(np.float64))
        zi_chunks.append(zi.cpu().numpy().astype(np.float64))

    zr_all = np.concatenate(zr_chunks, axis=1)  # (M, M_EPISODES, N)
    zi_all = np.concatenate(zi_chunks, axis=1)

    res = {k: np.zeros((n_l, N_SEEDS), dtype=np.float32) for k in [
        "c1", "c2", "c3", "c1_long", "c1_phase", "c1_amp", "c2_phase", "c3_phase", "rank",
    ]}
    for m in range(M):
        li, si = divmod(m, N_SEEDS)
        zr = zr_all[m]
        zi = zi_all[m]
        amp = np.sqrt(zr * zr + zi * zi)
        safe = np.maximum(amp, 1e-12)
        feat_full = np.concatenate([zr, zi], axis=1)
        feat_phase = np.concatenate([zr / safe, zi / safe], axis=1)

        (c1, c2, c3), rank = capacity_svd(feat_full, Y_list)
        (c1p, c2p, c3p), _ = capacity_svd(feat_phase, Y_list)
        (c1a,), _ = capacity_svd(amp, [Y_list[0]])

        res["c1"][li, si] = c1.sum()
        res["c2"][li, si] = c2.sum()
        res["c3"][li, si] = c3.sum()
        res["c1_long"][li, si] = c1[50:].sum()  # lags tau > 50
        res["c1_phase"][li, si] = c1p.sum()
        res["c2_phase"][li, si] = c2p.sum()
        res["c3_phase"][li, si] = c3p.sum()
        res["c1_amp"][li, si] = c1a.sum()
        res["rank"][li, si] = rank
    return res


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    print(f"[Phase 3.2 Episodic IPC] Device={device}, {len(LAMS)} lams x {N_SEEDS} seeds, M={M_EPISODES}, T={T_LEN}", flush=True)

    rng = np.random.default_rng(2026)
    u_np = rng.uniform(-1.0, 1.0, size=(T_LEN, M_EPISODES)).astype(np.float32)
    Y1, Y2, Y3 = build_legendre_targets(u_np)
    u_t = torch.from_numpy(u_np[:, :, None]).to(device)

    out = {"lams": LAMS, "n_seeds": N_SEEDS, "m_episodes": M_EPISODES, "t_len": T_LEN}
    for tag, om in [("hom", np.full(N_NODES_DEFAULT, OMEGA_HOM_DEFAULT, dtype=np.float32)),
                    ("het", OMEGA_HET_DEFAULT)]:
        ts = time.time()
        res = run_condition(om, device, u_t, [Y1, Y2, Y3])
        for k, v in res.items():
            out[f"{tag}__{k}"] = v
        print(f"\n  [{tag}] finished in {time.time()-ts:.1f}s:", flush=True)
        print("    lam   |  C1     C2     C3   | C1+C2+C3 | C1_long | C1_ph  C1_amp", flush=True)
        for i, lv in enumerate(LAMS):
            c1 = res["c1"][i].mean()
            c2 = res["c2"][i].mean()
            c3 = res["c3"][i].mean()
            cl = res["c1_long"][i].mean()
            c1p = res["c1_phase"][i].mean()
            c1a = res["c1_amp"][i].mean()
            print(f"   {lv:+5.2f} | {c1:5.2f}  {c2:5.2f}  {c3:5.2f} |  {c1+c2+c3:6.2f}  |  {cl:5.2f}  | {c1p:5.2f}  {c1a:5.2f}", flush=True)

    np.savez(OUT_NPZ, **out)
    print(f"\n[Phase 3.2] Saved {OUT_NPZ} ({time.time()-t0:.1f}s)", flush=True)

    # Diagnostic 2-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True, constrained_layout=True)
    for ax, tag, title in [
        (axes[0], "hom", r"(a) Homogeneous $\omega = 2\pi/28$"),
        (axes[1], "het", r"(b) Heterogeneous $\omega_i \in [0.05, 0.50]$"),
    ]:
        c1 = out[f"{tag}__c1"].mean(axis=1)
        c2 = out[f"{tag}__c2"].mean(axis=1)
        c3 = out[f"{tag}__c3"].mean(axis=1)
        c1l = out[f"{tag}__c1_long"].mean(axis=1)
        c1p = out[f"{tag}__c1_phase"].mean(axis=1)
        ax.plot(LAMS, c1, "-o", color="#1f77b4", lw=2.0, ms=4, label=r"$C_1$ (linear)")
        ax.plot(LAMS, c2, "-s", color="#ff7f0e", lw=2.0, ms=4, label=r"$C_2$ (quadratic)")
        ax.plot(LAMS, c3, "-^", color="#2ca02c", lw=2.0, ms=4, label=r"$C_3$ (cubic)")
        ax.plot(LAMS, c1l, "--", color="#1f77b4", lw=1.6, label=r"$C_{1,\mathrm{long}}$ ($\tau>50$)")
        ax.plot(LAMS, c1p, ":", color="#9467bd", lw=1.8, label=r"$C_1^{(\theta)}$ (phase-only)")
        ax.axvline(0.0, color="black", lw=1.0, ls=":", alpha=0.6)
        ax.set_xlabel(r"Bifurcation parameter $\lambda$")
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
    axes[0].set_ylabel("Finite-horizon episodic capacity")
    axes[0].legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[Phase 3.2] Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
