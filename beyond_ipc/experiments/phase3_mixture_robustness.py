"""Phase 3.1 & 3.3: Resolving the 'Uniform lambda=0 vs Bifurcation Mixture' Vulnerability
+ Directional Coupling Ablation.

Uses the exact Dual-Horizon Composite Realistic Stream from Fig. 24:
  L_pre pre-cue U[-1,1] distractors (amplitude A_pre) -> cue a (lag D)
  -> D-step noisy wait (sigma_bg) -> recent cues c, d (8-step separation).
  Target: y = [norm(a) + norm(sqrt(3)*c*d)] / sqrt(2)

Compares 4 network regimes (N=50, OMEGA_HET, 5 seeds):
  - mix_dense  : p = 0.78 (39 damped lam=-0.08 + 11 supercritical lam=+0.20), dense W_rec
  - uni_crit   : Uniform criticality lam = 0.00
  - uni_damp   : Uniform damped lam = -0.08
  - uni_sup    : Uniform supercritical lam = +0.20

Four experiments:
  Exp A (Detuning robustness): per-node lam_i ~ N(lam_bar_i, sigma_lam^2) for sigma_lam in [0, 0.15] at D=150
  Exp B (Distractor & shock stress): (L_pre, A_pre, sigma_bg) stress ladder at D=150
  Exp C (Ultra-long horizons): D in [150, 300, 600, 1000, 1500, 2500]
  Exp D (Phase 3.3 Directional coupling ablation): dense vs modular vs damp->sup vs sup->damp at D=150, 300

Saves incrementally to beyond_ipc/results/phase3/mixture_robustness.npz and plots fig_p3_1_3_mixture.png.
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
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from beyond_ipc.common.slon_gpu import (
    ALPHA_DEFAULT,
    GAMMA_REAL_DEFAULT,
    N_NODES_DEFAULT,
    OMEGA_HET_DEFAULT,
    _step_rk4,
)

OUT_DIR = os.path.join(PROJECT_ROOT, "beyond_ipc", "results", "phase3")
OUT_NPZ = os.path.join(OUT_DIR, "mixture_robustness.npz")
OUT_PNG = os.path.join(OUT_DIR, "fig_p3_1_3_mixture.png")

LAM_DAMP = -0.08
LAM_SUP = +0.20
P_MIX = 0.78  # 39 damped, 11 supercritical
N_DAMP = int(round(P_MIX * N_NODES_DEFAULT))  # 39
N_SEEDS = 5


class MaskedBatchedSLON(nn.Module):
    """Batched SLON supporting per-model, per-node lambda (M, N) and arbitrary recurrent mask (M, N, N)."""

    def __init__(self, lam_mat: torch.Tensor, omega_vec: torch.Tensor, rec_mask: torch.Tensor = None):
        super().__init__()
        M, N = lam_mat.shape
        self.M = M
        self.N = N
        self.gain_rec = 1.0 / math.sqrt(N)
        self.register_buffer("lam", lam_mat.view(M, 1, N).float())
        self.register_buffer("omega", omega_vec.view(1, 1, N).float())
        self.register_buffer("gamma_real", torch.tensor(GAMMA_REAL_DEFAULT).view(1, 1, 1))
        self.register_buffer("gamma_imag", torch.tensor(0.0).view(1, 1, 1))
        if rec_mask is not None:
            self.register_buffer("rec_mask", rec_mask.float())
        else:
            self.rec_mask = None

        b_in_bound = 1.0
        b_rec_bound = 1.0 / math.sqrt(2 * N)
        self.w_in = nn.Parameter(torch.empty(M, 1, N).uniform_(-b_in_bound, b_in_bound))
        self.b_in = nn.Parameter(torch.empty(M, 1, N).uniform_(-b_in_bound, b_in_bound))
        self.w_rr = nn.Parameter(torch.empty(M, N, N).uniform_(-b_rec_bound, b_rec_bound))
        self.w_ir = nn.Parameter(torch.empty(M, N, N).uniform_(-b_rec_bound, b_rec_bound))
        self.b_rec = nn.Parameter(torch.empty(M, 1, N).uniform_(-b_rec_bound, b_rec_bound))
        self.w_out_r = nn.Parameter(torch.empty(M, N, 1).uniform_(-b_rec_bound, b_rec_bound))
        self.w_out_i = nn.Parameter(torch.empty(M, N, 1).uniform_(-b_rec_bound, b_rec_bound))
        self.b_out = nn.Parameter(torch.empty(M, 1, 1).uniform_(-b_rec_bound, b_rec_bound))

    def _run_chunk(self, zr, zi, i2h_chunk, w_rr, w_ir, b_rec):
        for k in range(i2h_chunk.shape[0]):
            zr, zi = _step_rk4(
                zr, zi, i2h_chunk[k], w_rr, w_ir, b_rec,
                self.lam, self.omega, self.gamma_real, self.gamma_imag,
                ALPHA_DEFAULT, self.gain_rec, 1,
            )
        return zr, zi

    def forward(self, u_seq: torch.Tensor, ckpt_chunk: int = 0) -> torch.Tensor:
        T, B, _ = u_seq.shape
        zr = torch.zeros(self.M, B, self.N, device=u_seq.device, dtype=u_seq.dtype)
        zi = torch.zeros(self.M, B, self.N, device=u_seq.device, dtype=u_seq.dtype)
        i2h = u_seq.unsqueeze(1) * self.w_in.unsqueeze(0) + self.b_in.unsqueeze(0)
        w_rr = self.w_rr * self.rec_mask if self.rec_mask is not None else self.w_rr
        w_ir = self.w_ir * self.rec_mask if self.rec_mask is not None else self.w_ir
        if ckpt_chunk > 0 and self.training:
            for t0 in range(0, T, ckpt_chunk):
                zr, zi = checkpoint(
                    self._run_chunk, zr, zi, i2h[t0 : t0 + ckpt_chunk], w_rr, w_ir, self.b_rec,
                    use_reentrant=False,
                )
        else:
            for t in range(T):
                zr, zi = _step_rk4(
                    zr, zi, i2h[t], w_rr, w_ir, self.b_rec,
                    self.lam, self.omega, self.gamma_real, self.gamma_imag,
                    ALPHA_DEFAULT, self.gain_rec, 1,
                )
        out = torch.bmm(zr, self.w_out_r) + torch.bmm(zi, self.w_out_i) + self.b_out
        return out.squeeze(-1)


def make_dual_horizon_dataset(
    delay: int,
    M: int,
    device: torch.device,
    l_pre: int = 60,
    a_pre: float = 1.0,
    sigma_bg: float = 0.20,
    n_train: int = 1600,
    n_val: int = 400,
    n_test: int = 600,
    seed: int = 0,
):
    """Dual-horizon composite realistic stream matching Fig. 24."""
    rng = np.random.default_rng(70000 + 13 * delay + seed)
    cue_len = 10
    n_tot = n_train + n_val + n_test
    # Timeline: [0:l_pre] distractors -> [l_pre:l_pre+10] cue a -> wait D -> cues c, d -> readout
    t_a_end = l_pre + cue_len
    T = t_a_end + delay + 2
    u = rng.normal(0.0, sigma_bg, size=(n_tot, T, 1)).astype(np.float32)
    u[:, :l_pre, 0] += rng.uniform(-a_pre, a_pre, size=(n_tot, l_pre)).astype(np.float32)

    a = rng.uniform(-1.0, 1.0, size=(n_tot,)).astype(np.float32)
    c = rng.uniform(-1.0, 1.0, size=(n_tot,)).astype(np.float32)
    d = rng.uniform(-1.0, 1.0, size=(n_tot,)).astype(np.float32)

    u[:, l_pre : l_pre + cue_len, 0] += a[:, None]
    u[:, T - 22 : T - 14, 0] += c[:, None]
    u[:, T - 10 : T - 2, 0] += d[:, None]

    # Normalized target: 50% long-horizon memory (a) + 50% short-horizon nonlinear (sqrt(3)*c*d)
    a_n = a * math.sqrt(3.0)          # unit variance
    cd_n = c * d * 3.0                # unit variance
    y_single = ((a_n + cd_n) / math.sqrt(2.0)).astype(np.float32)

    y_all = np.broadcast_to(y_single[None, :], (M, n_tot)).copy()
    u_t = torch.from_numpy(u).permute(1, 0, 2).contiguous().to(device)
    y_t = torch.from_numpy(y_all).to(device)
    i1 = n_train
    i2 = n_train + n_val
    return (
        u_t[:, :i1], y_t[:, :i1],
        u_t[:, i1:i2], y_t[:, i1:i2],
        u_t[:, i2:], y_t[:, i2:],
    )


def train_masked_models(lam_mat: np.ndarray, rec_mask: np.ndarray, omega_t: torch.Tensor,
                        u_tr, y_tr, u_va, y_va, u_te, y_te, device: torch.device,
                        epochs: int = 30, batch_size: int = 128, lr: float = 1e-2, seed: int = 42):
    M = lam_mat.shape[0]
    T = u_tr.shape[0]
    ckpt_chunk = 100 if T > 250 else 0
    torch.manual_seed(seed)
    mask_t = torch.tensor(rec_mask, device=device) if rec_mask is not None else None
    model = MaskedBatchedSLON(torch.tensor(lam_mat, device=device), omega_t, rec_mask=mask_t).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    va_ss_tot = ((y_va - y_va.mean(dim=1, keepdim=True)) ** 2).sum(dim=1).clamp(min=1e-12)
    te_ss_tot = ((y_te - y_te.mean(dim=1, keepdim=True)) ** 2).sum(dim=1).clamp(min=1e-12)
    best_val = torch.full((M,), -1e9, device=device)
    best_test = torch.zeros((M,), device=device)

    n_train = u_tr.shape[1]
    for ep in range(epochs):
        cur_lr = lr * max(0.0, 1.0 - ep / float(epochs))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        model.train()
        perm = torch.randperm(n_train, device=device)
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model(u_tr[:, idx], ckpt_chunk=ckpt_chunk)
            per_m = ((pred - y_tr[:, idx]) ** 2).mean(dim=1)
            safe = torch.where(torch.isfinite(per_m), per_m, torch.zeros_like(per_m))
            loss = safe.sum()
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
            va_r2 = torch.where(vp_ok, 100.0 * (1.0 - ((vp - y_va) ** 2).sum(dim=1) / va_ss_tot),
                                torch.full((M,), -1e9, device=device))
            tp = model(u_te, ckpt_chunk=0)
            tp_ok = torch.isfinite(tp).all(dim=1)
            te_r2 = torch.where(tp_ok, (100.0 * (1.0 - ((tp - y_te) ** 2).sum(dim=1) / te_ss_tot)).clamp(0.0, 100.0),
                                torch.zeros((M,), device=device))
            imp = va_r2 > best_val
            best_val = torch.where(imp, va_r2, best_val)
            best_test = torch.where(imp, te_r2, best_test)
    return best_test.cpu().numpy()


def make_base_lam_vec(regime: str) -> np.ndarray:
    v = np.zeros(N_NODES_DEFAULT, dtype=np.float32)
    if regime == "mix_dense":
        # Interleaved evenly across omega_het so both pools span the frequency spectrum
        sup_idx = np.round(np.linspace(0, N_NODES_DEFAULT - 1, N_NODES_DEFAULT - N_DAMP)).astype(int)
        v[:] = LAM_DAMP
        v[sup_idx] = LAM_SUP
    elif regime == "uni_crit":
        v[:] = 0.0
    elif regime == "uni_damp":
        v[:] = LAM_DAMP
    elif regime == "uni_sup":
        v[:] = LAM_SUP
    return v


def make_directional_mask(kind: str) -> np.ndarray:
    """Recall torch.bmm(xr, w_rr) has (xr @ w_rr)[j] = sum_k xr[k] * w_rr[k, j], so w[src, dst] connects src -> dst."""
    N = N_NODES_DEFAULT
    sup_idx = set(np.round(np.linspace(0, N - 1, N - N_DAMP)).astype(int).tolist())
    is_sup = np.array([i in sup_idx for i in range(N)], dtype=bool)
    is_damp = ~is_sup
    mask = np.zeros((N, N), dtype=np.float32)
    if kind == "dense":
        mask[:, :] = 1.0
    elif kind == "modular":
        mask[np.ix_(is_damp, is_damp)] = 1.0
        mask[np.ix_(is_sup, is_sup)] = 1.0
    elif kind == "damp_to_sup":
        mask[np.ix_(is_damp, is_damp)] = 1.0
        mask[np.ix_(is_sup, is_sup)] = 1.0
        mask[np.ix_(is_damp, is_sup)] = 1.0  # src=damp -> dst=sup
    elif kind == "sup_to_damp":
        mask[np.ix_(is_damp, is_damp)] = 1.0
        mask[np.ix_(is_sup, is_sup)] = 1.0
        mask[np.ix_(is_sup, is_damp)] = 1.0  # src=sup -> dst=damp
    else:
        raise ValueError(kind)
    return mask


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    omega_t = torch.tensor(OMEGA_HET_DEFAULT, device=device)
    t0 = time.time()
    out = {}

    regimes = ["mix_dense", "uni_crit", "uni_damp", "uni_sup"]
    out["regimes"] = np.array(regimes)

    # === Exp A: Parameter Detuning / Heterogeneity sigma_lam at D=150 ===
    sigma_lams = np.array([0.00, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15], dtype=np.float32)
    out["expA_sigma_lams"] = sigma_lams
    print(f"[Exp A: Detuning Robustness] D=150, {len(sigma_lams)} sigma_lams x {len(regimes)} regimes x {N_SEEDS} seeds", flush=True)
    rng = np.random.default_rng(101)
    lam_rows = []
    for sl in sigma_lams:
        for reg in regimes:
            base = make_base_lam_vec(reg)
            for _ in range(N_SEEDS):
                lam_rows.append(base + rng.normal(0.0, float(sl), size=N_NODES_DEFAULT).astype(np.float32))
    lam_mat = np.stack(lam_rows, axis=0)  # (M, N)
    u_tr, y_tr, u_va, y_va, u_te, y_te = make_dual_horizon_dataset(150, lam_mat.shape[0], device, seed=1)
    r2_A = train_masked_models(lam_mat, None, omega_t, u_tr, y_tr, u_va, y_va, u_te, y_te, device, seed=101)
    r2_A = r2_A.reshape(len(sigma_lams), len(regimes), N_SEEDS)
    out["expA_r2"] = r2_A
    for i, sl in enumerate(sigma_lams):
        print(
            f"  sigma_lam={sl:.2f} | "
            + " | ".join(f"{r}:{r2_A[i, ri].mean():5.1f}±{r2_A[i, ri].std():3.1f}%" for ri, r in enumerate(regimes)),
            flush=True,
        )
    np.savez(OUT_NPZ, **out)

    # === Exp B: Stronger Pre-Cue Distractors & Amplitude Shocks at D=150 ===
    stress_cfgs = [
        ("baseline", 60, 1.0, 0.20),
        ("L120_A2", 120, 2.0, 0.25),
        ("L180_A3", 180, 3.0, 0.30),
        ("L240_A4", 240, 4.0, 0.40),
        ("L240_A6", 240, 6.0, 0.50),
    ]
    out["expB_labels"] = np.array([c[0] for c in stress_cfgs])
    r2_B = np.zeros((len(stress_cfgs), len(regimes), N_SEEDS), dtype=np.float32)
    print(f"\n[Exp B: Distractor & Shock Stress] D=150, {len(stress_cfgs)} levels", flush=True)
    lam_base = np.stack([make_base_lam_vec(reg) for reg in regimes for _ in range(N_SEEDS)], axis=0)
    for ci, (lbl, lp, ap, sbg) in enumerate(stress_cfgs):
        u_tr, y_tr, u_va, y_va, u_te, y_te = make_dual_horizon_dataset(
            150, lam_base.shape[0], device, l_pre=lp, a_pre=ap, sigma_bg=sbg, seed=20 + ci,
        )
        res = train_masked_models(lam_base, None, omega_t, u_tr, y_tr, u_va, y_va, u_te, y_te, device, seed=200 + ci)
        r2_B[ci] = res.reshape(len(regimes), N_SEEDS)
        print(
            f"  {lbl:10s} | "
            + " | ".join(f"{r}:{r2_B[ci, ri].mean():5.1f}%" for ri, r in enumerate(regimes)),
            flush=True,
        )
    out["expB_r2"] = r2_B
    np.savez(OUT_NPZ, **out)

    # === Exp C: Ultra-Long Horizons D in [150, 300, 600, 1000, 1500, 2500] ===
    long_delays = np.array([150, 300, 600, 1000, 1500, 2500], dtype=np.int32)
    out["expC_delays"] = long_delays
    r2_C = np.zeros((len(long_delays), len(regimes), N_SEEDS), dtype=np.float32)
    print(f"\n[Exp C: Ultra-Long Horizons] delays={long_delays.tolist()}", flush=True)
    for di, d in enumerate(long_delays):
        ts = time.time()
        u_tr, y_tr, u_va, y_va, u_te, y_te = make_dual_horizon_dataset(
            int(d), lam_base.shape[0], device, l_pre=60, a_pre=1.0, sigma_bg=0.20, seed=50 + di,
        )
        res = train_masked_models(lam_base, None, omega_t, u_tr, y_tr, u_va, y_va, u_te, y_te, device, seed=300 + di)
        r2_C[di] = res.reshape(len(regimes), N_SEEDS)
        print(
            f"  D={d:4d} ({time.time()-ts:4.1f}s) | "
            + " | ".join(f"{r}:{r2_C[di, ri].mean():5.1f}%" for ri, r in enumerate(regimes)),
            flush=True,
        )
        out["expC_r2"] = r2_C
        np.savez(OUT_NPZ, **out)

    # === Exp D (Phase 3.3): Directional Coupling Ablation ===
    topos = ["dense", "modular", "damp_to_sup", "sup_to_damp"]
    topo_delays = np.array([150, 300], dtype=np.int32)
    out["expD_topos"] = np.array(topos)
    out["expD_delays"] = topo_delays
    r2_D = np.zeros((len(topo_delays), len(topos), N_SEEDS), dtype=np.float32)
    print(f"\n[Exp D (Phase 3.3): Directional Coupling Ablation] {topos} at D={topo_delays.tolist()}", flush=True)
    lam_d = np.stack([make_base_lam_vec("mix_dense") for _ in topos for _ in range(N_SEEDS)], axis=0)
    mask_d = np.stack([make_directional_mask(tp) for tp in topos for _ in range(N_SEEDS)], axis=0)
    for di, d in enumerate(topo_delays):
        u_tr, y_tr, u_va, y_va, u_te, y_te = make_dual_horizon_dataset(int(d), lam_d.shape[0], device, seed=80 + di)
        res = train_masked_models(lam_d, mask_d, omega_t, u_tr, y_tr, u_va, y_va, u_te, y_te, device, seed=400 + di)
        r2_D[di] = res.reshape(len(topos), N_SEEDS)
        print(
            f"  D={d:3d} | "
            + " | ".join(f"{tp}:{r2_D[di, ti].mean():5.1f}±{r2_D[di, ti].std():3.1f}%" for ti, tp in enumerate(topos)),
            flush=True,
        )
    out["expD_r2"] = r2_D
    np.savez(OUT_NPZ, **out)
    print(f"\n[Phase 3.1/3.3] Saved {OUT_NPZ} (total {(time.time()-t0)/60:.2f} min)", flush=True)

    # 2x2 Summary Figure
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6), constrained_layout=True)
    reg_styles = {
        "mix_dense": ("#d62728", "-o", "Bifurcation Mixture (78%/22%)"),
        "uni_crit": ("#1f77b4", "--s", r"Uniform Critical ($\lambda=0$)"),
        "uni_damp": ("#2ca02c", ":^", r"Uniform Damped ($\lambda=-0.08$)"),
        "uni_sup": ("#9467bd", "-.v", r"Uniform Supercrit ($\lambda=+0.20$)"),
    }

    # (a) Detuning robustness
    ax = axes[0, 0]
    for ri, r in enumerate(regimes):
        c, fmt, lbl = reg_styles[r]
        mu, sd = r2_A[:, ri].mean(axis=1), r2_A[:, ri].std(axis=1)
        ax.plot(sigma_lams, mu, fmt, color=c, lw=2.0, ms=5, label=lbl)
        ax.fill_between(sigma_lams, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=c, alpha=0.14)
    ax.set_xlabel(r"Parameter detuning std $\sigma_\lambda$")
    ax.set_ylabel(r"Dual-Horizon Test $R^2$ (%)")
    ax.set_title(r"(a) Structural Robustness to Detuning ($D=150$)")
    ax.set_ylim(0, 102)
    ax.legend(loc="lower left", fontsize=8.0, framealpha=0.9)
    ax.grid(True, alpha=0.25)

    # (b) Distractor/shock stress
    ax = axes[0, 1]
    x_b = np.arange(len(stress_cfgs))
    for ri, r in enumerate(regimes):
        c, fmt, lbl = reg_styles[r]
        mu, sd = r2_B[:, ri].mean(axis=1), r2_B[:, ri].std(axis=1)
        ax.plot(x_b, mu, fmt, color=c, lw=2.0, ms=5, label=lbl)
        ax.fill_between(x_b, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=c, alpha=0.14)
    ax.set_xticks(x_b)
    ax.set_xticklabels([c[0] for c in stress_cfgs], rotation=15, fontsize=8.5)
    ax.set_ylabel(r"Dual-Horizon Test $R^2$ (%)")
    ax.set_title(r"(b) Pre-Cue Distractor & Amplitude Shock Stress ($D=150$)")
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.25)

    # (c) Ultra-long horizons
    ax = axes[1, 0]
    for ri, r in enumerate(regimes):
        c, fmt, lbl = reg_styles[r]
        mu, sd = r2_C[:, ri].mean(axis=1), r2_C[:, ri].std(axis=1)
        ax.plot(long_delays, mu, fmt, color=c, lw=2.0, ms=5, label=lbl)
        ax.fill_between(long_delays, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=c, alpha=0.14)
    ax.set_xscale("log")
    ax.set_xlabel(r"Long-horizon delay $D$ (steps)")
    ax.set_ylabel(r"Dual-Horizon Test $R^2$ (%)")
    ax.set_title(r"(c) Ultra-Long Horizon Crossover ($D = 150 \to 2500$)")
    ax.set_ylim(0, 102)
    ax.grid(True, alpha=0.25)

    # (d) Directional coupling ablation
    ax = axes[1, 1]
    x_d = np.arange(len(topos))
    w = 0.34
    for di, d in enumerate(topo_delays):
        mu = r2_D[di].mean(axis=1)
        sd = r2_D[di].std(axis=1)
        ax.bar(x_d + (di - 0.5) * w, mu, yerr=sd, width=w, capsize=4, label=rf"$D={d}$",
               color="#d62728" if di == 0 else "#1f77b4", alpha=0.85)
    ax.set_xticks(x_d)
    ax.set_xticklabels(["Dense\n(all-to-all)", "Modular\n(isolated)", r"Damp$\to$Sup", r"Sup$\to$Damp"], fontsize=9.0)
    ax.set_ylabel(r"Dual-Horizon Test $R^2$ (%)")
    ax.set_title("(d) Directional Inter-Population Coupling Ablation")
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right", fontsize=9.0)
    ax.grid(True, axis="y", alpha=0.25)

    fig.savefig(OUT_PNG, dpi=180)
    plt.close(fig)
    print(f"[Phase 3.1/3.3] Saved {OUT_PNG}", flush=True)


if __name__ == "__main__":
    main()
