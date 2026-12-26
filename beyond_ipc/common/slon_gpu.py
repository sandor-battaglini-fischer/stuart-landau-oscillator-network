"""Shared batched GPU Stuart-Landau Oscillator Network (SLON) harness for beyond_ipc.

Supports:
  - Per-model or per-node lambda, omega, gamma_real, gamma_imag
  - Multiple integrators:
      * 'rk4'         : Classical RK4 with arbitrary substeps (h = 1 / substeps)
      * 'lie_trotter' : Exact Stuart-Landau autonomous flow + Euler forcing step
      * 'strang'      : Symmetric Strang splitting (SL(h/2) o force(h) o SL(h/2))
  - NaN-isolated batched GPU BPTT training with optional state-dict return
"""
import math
import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

N_NODES_DEFAULT = 50
ALPHA_DEFAULT = 0.04
GAMMA_REAL_DEFAULT = -0.10
GAMMA_IMAG_DEFAULT = 0.0
OMEGA_HOM_DEFAULT = 2.0 * math.pi / 28.0
OMEGA_HET_DEFAULT = np.linspace(0.05, 0.50, N_NODES_DEFAULT, dtype=np.float32)


def unique_log_delays(d_min: int, d_max: int, n_target: int) -> list:
    """Return n_target strictly increasing integer delays roughly log-spaced in [d_min, d_max]."""
    ideals = np.geomspace(d_min, d_max, n_target)
    chosen = []
    used = set()
    for target in ideals:
        best_d = None
        best_err = float("inf")
        for d in range(d_min, d_max + 1):
            if d in used:
                continue
            err = abs(math.log(d) - math.log(target))
            if err < best_err:
                best_err = err
                best_d = d
        used.add(best_d)
        chosen.append(best_d)
    return sorted(chosen)


def _exact_sl_flow(zr, zi, dt: float, lam, omega, gamma_real, gamma_imag):
    """Exact autonomous flow of dz/dt = (lam + i*omega)*z + (gamma_r + i*gamma_i)*|z|^2*z.

    Overflow-free for all real lam (positive, zero, or negative) assuming gamma_real < 0.
    """
    r2 = zr * zr + zi * zi
    two_lam_dt = 2.0 * lam * dt
    abs_gr = -gamma_real  # positive

    # Branch-free stable evaluation:
    # For lam >= 0: r(dt)/r0 = 1 / sqrt(exp(-2*lam*dt) + 2*|gr|*r0^2 * (1 - exp(-2*lam*dt))/(2*lam))
    # For lam <  0: r(dt)/r0 = exp(lam*dt) / sqrt(1 + 2*|gr|*r0^2 * (exp(2*lam*dt) - 1)/(2*lam))
    # Both use phi1(x) = (exp(x) - 1)/x with x <= 0 so exp(x) never overflows!
    pos_mask = lam >= 0.0
    neg_two_lam_dt = torch.where(pos_mask, -two_lam_dt, two_lam_dt)  # always <= 0
    # expm1(x)/x smoothly equals 1 at x=0; clamp small |x| to avoid 0/0
    small = neg_two_lam_dt.abs() < 1e-5
    safe_x = torch.where(small, torch.ones_like(neg_two_lam_dt), neg_two_lam_dt)
    phi1 = torch.where(
        small,
        1.0 + 0.5 * neg_two_lam_dt + (1.0 / 6.0) * neg_two_lam_dt * neg_two_lam_dt,
        torch.expm1(safe_x) / safe_x,
    )
    # s_pos = (1 - exp(-2*lam*dt)) / (2*lam) = dt * phi1(-2*lam*dt)
    # s_neg = (exp(2*lam*dt) - 1) / (2*lam)  = dt * phi1(2*lam*dt)
    s_factor = dt * phi1  # positive for all lam

    exp_neg = torch.exp(neg_two_lam_dt)  # in (0, 1]
    denom_pos = exp_neg + 2.0 * abs_gr * r2 * s_factor
    denom_neg = 1.0 + 2.0 * abs_gr * r2 * s_factor

    scale_pos = torch.rsqrt(denom_pos.clamp(min=1e-30))
    scale_neg = torch.exp(torch.where(pos_mask, torch.zeros_like(lam), lam * dt)) * torch.rsqrt(
        denom_neg.clamp(min=1e-30)
    )
    scale = torch.where(pos_mask, scale_pos, scale_neg)

    # Phase shift: dtheta = omega * dt + (gamma_i / (2 * gamma_r)) * ln(r(dt)^2 / (r0^2 * exp(2*lam*dt)))
    # Note: r(dt)^2 / (r0^2 * exp(2*lam*dt)) = 1 / (1 + 2*|gr|*r0^2 * s_neg) for lam < 0
    # and = exp(-2*lam*dt) / denom_pos for lam >= 0.
    dtheta = omega * dt
    if isinstance(gamma_imag, torch.Tensor):
        has_shear = bool((gamma_imag != 0.0).any().item())
    else:
        has_shear = float(gamma_imag) != 0.0
    if has_shear:
        # log(r(dt)^2 / (r0^2 * exp(2*lam*dt))) = -log(1 + 2*|gr|*r2*s_neg) for lam<0
        # For lam >= 0: log(exp(-2*lam*dt) / denom_pos) = -2*lam*dt - log(denom_pos)
        log_ratio_pos = -two_lam_dt - torch.log(denom_pos.clamp(min=1e-30))
        log_ratio_neg = -torch.log(denom_neg.clamp(min=1e-30))
        log_ratio = torch.where(pos_mask, log_ratio_pos, log_ratio_neg)
        dtheta = dtheta + (gamma_imag / (2.0 * gamma_real)) * log_ratio

    cos_t = torch.cos(dtheta)
    sin_t = torch.sin(dtheta)
    zr_rot = zr * cos_t - zi * sin_t
    zi_rot = zr * sin_t + zi * cos_t
    return zr_rot * scale, zi_rot * scale


def _step_rk4_eager(zr, zi, i2h_t, w_rr, w_ir, b_rec, lam, omega, gamma_real, gamma_imag,
                    alpha: float, gain_rec: float, substeps: int):
    h = 1.0 / float(substeps)
    half_h = 0.5 * h
    sixth_h = h / 6.0

    def rhs(xr, xi):
        rec = torch.bmm(xr, w_rr) + torch.bmm(xi, w_ir) + b_rec
        f = alpha * torch.tanh(i2h_t + gain_rec * rec)
        r2 = xr * xr + xi * xi
        dr = lam * xr - omega * xi + f + (gamma_real * xr - gamma_imag * xi) * r2
        di = lam * xi + omega * xr + (gamma_real * xi + gamma_imag * xr) * r2
        return dr, di

    for _ in range(substeps):
        k1r, k1i = rhs(zr, zi)
        k2r, k2i = rhs(zr + half_h * k1r, zi + half_h * k1i)
        k3r, k3i = rhs(zr + half_h * k2r, zi + half_h * k2i)
        k4r, k4i = rhs(zr + h * k3r, zi + h * k3i)
        zr = zr + sixth_h * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
        zi = zi + sixth_h * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)
    return zr, zi


try:
    _step_rk4 = torch.compile(_step_rk4_eager, dynamic=True)
except Exception:
    _step_rk4 = _step_rk4_eager


def _step_lie_trotter(zr, zi, i2h_t, w_rr, w_ir, b_rec, lam, omega, gamma_real, gamma_imag,
                      alpha: float, gain_rec: float, substeps: int):
    h = 1.0 / float(substeps)
    for _ in range(substeps):
        rec = torch.bmm(zr, w_rr) + torch.bmm(zi, w_ir) + b_rec
        f = alpha * torch.tanh(i2h_t + gain_rec * rec)
        zr = zr + h * f
        zr, zi = _exact_sl_flow(zr, zi, h, lam, omega, gamma_real, gamma_imag)
    return zr, zi


def _step_strang(zr, zi, i2h_t, w_rr, w_ir, b_rec, lam, omega, gamma_real, gamma_imag,
                 alpha: float, gain_rec: float, substeps: int):
    h = 1.0 / float(substeps)
    half_h = 0.5 * h
    for _ in range(substeps):
        zr, zi = _exact_sl_flow(zr, zi, half_h, lam, omega, gamma_real, gamma_imag)
        rec = torch.bmm(zr, w_rr) + torch.bmm(zi, w_ir) + b_rec
        f = alpha * torch.tanh(i2h_t + gain_rec * rec)
        zr = zr + h * f
        zr, zi = _exact_sl_flow(zr, zi, half_h, lam, omega, gamma_real, gamma_imag)
    return zr, zi


class BatchedSLON(nn.Module):
    """M independent N-node SLONs with flexible integrators and per-node parameters."""

    def __init__(
        self,
        lam: torch.Tensor,
        omega: torch.Tensor,
        num_nodes: int = N_NODES_DEFAULT,
        alpha: float = ALPHA_DEFAULT,
        gamma_real: float = GAMMA_REAL_DEFAULT,
        gamma_imag: float = GAMMA_IMAG_DEFAULT,
        integrator: str = "rk4",
        substeps: int = 1,
    ):
        super().__init__()
        assert integrator in ("rk4", "lie_trotter", "strang"), f"Unknown integrator: {integrator}"
        self.integrator = integrator
        self.substeps = int(substeps)
        self.N = int(num_nodes)
        self.alpha = float(alpha)
        self.gain_rec = 1.0 / math.sqrt(self.N)

        # lam: (M,) or (M, N) -> buffer (M, 1, 1) or (M, 1, N)
        lam_t = torch.as_tensor(lam, dtype=torch.float32)
        if lam_t.ndim == 1:
            self.M = lam_t.shape[0]
            lam_buf = lam_t.view(self.M, 1, 1)
        elif lam_t.ndim == 2:
            self.M = lam_t.shape[0]
            assert lam_t.shape[1] == self.N
            lam_buf = lam_t.view(self.M, 1, self.N)
        else:
            raise ValueError(f"lam must be 1D or 2D, got shape {tuple(lam_t.shape)}")
        self.register_buffer("lam", lam_buf)

        # omega: scalar, (N,), or (M, N)
        om_t = torch.as_tensor(omega, dtype=torch.float32)
        if om_t.ndim == 0:
            om_buf = om_t.view(1, 1, 1)
        elif om_t.ndim == 1:
            assert om_t.shape[0] == self.N
            om_buf = om_t.view(1, 1, self.N)
        elif om_t.ndim == 2:
            assert om_t.shape == (self.M, self.N)
            om_buf = om_t.view(self.M, 1, self.N)
        else:
            raise ValueError(f"omega must be 0D, 1D, or 2D, got shape {tuple(om_t.shape)}")
        self.register_buffer("omega", om_buf)

        gr_t = torch.as_tensor(gamma_real, dtype=torch.float32)
        gi_t = torch.as_tensor(gamma_imag, dtype=torch.float32)
        self.register_buffer("gamma_real", gr_t.view(1, 1, 1) if gr_t.ndim == 0 else gr_t.view(self.M, 1, -1))
        self.register_buffer("gamma_imag", gi_t.view(1, 1, 1) if gi_t.ndim == 0 else gi_t.view(self.M, 1, -1))

        # Exact Kaiming-uniform init matching nn.Linear(1, N), nn.Linear(2N, N), nn.Linear(2N, 1)
        b_in_bound = 1.0
        b_rec_bound = 1.0 / math.sqrt(2 * self.N)
        self.w_in = nn.Parameter(torch.empty(self.M, 1, self.N).uniform_(-b_in_bound, b_in_bound))
        self.b_in = nn.Parameter(torch.empty(self.M, 1, self.N).uniform_(-b_in_bound, b_in_bound))
        self.w_rr = nn.Parameter(torch.empty(self.M, self.N, self.N).uniform_(-b_rec_bound, b_rec_bound))
        self.w_ir = nn.Parameter(torch.empty(self.M, self.N, self.N).uniform_(-b_rec_bound, b_rec_bound))
        self.b_rec = nn.Parameter(torch.empty(self.M, 1, self.N).uniform_(-b_rec_bound, b_rec_bound))
        self.w_out_r = nn.Parameter(torch.empty(self.M, self.N, 1).uniform_(-b_rec_bound, b_rec_bound))
        self.w_out_i = nn.Parameter(torch.empty(self.M, self.N, 1).uniform_(-b_rec_bound, b_rec_bound))
        self.b_out = nn.Parameter(torch.empty(self.M, 1, 1).uniform_(-b_rec_bound, b_rec_bound))

    def step(self, zr, zi, i2h_t):
        if self.integrator == "rk4":
            return _step_rk4(
                zr, zi, i2h_t, self.w_rr, self.w_ir, self.b_rec,
                self.lam, self.omega, self.gamma_real, self.gamma_imag,
                self.alpha, self.gain_rec, self.substeps,
            )
        elif self.integrator == "lie_trotter":
            return _step_lie_trotter(
                zr, zi, i2h_t, self.w_rr, self.w_ir, self.b_rec,
                self.lam, self.omega, self.gamma_real, self.gamma_imag,
                self.alpha, self.gain_rec, self.substeps,
            )
        else:
            return _step_strang(
                zr, zi, i2h_t, self.w_rr, self.w_ir, self.b_rec,
                self.lam, self.omega, self.gamma_real, self.gamma_imag,
                self.alpha, self.gain_rec, self.substeps,
            )

    def _run_chunk(self, zr, zi, i2h_chunk, w_rr, w_ir, b_rec):
        for k in range(i2h_chunk.shape[0]):
            zr, zi = self.step(zr, zi, i2h_chunk[k])
        return zr, zi

    def forward(self, u_seq: torch.Tensor, ckpt_chunk: int = 0) -> torch.Tensor:
        """u_seq: (T, B, 1) -> returns predictions (M, B)."""
        T, B, _ = u_seq.shape
        zr = torch.zeros(self.M, B, self.N, device=u_seq.device, dtype=u_seq.dtype)
        zi = torch.zeros(self.M, B, self.N, device=u_seq.device, dtype=u_seq.dtype)
        i2h = u_seq.unsqueeze(1) * self.w_in.unsqueeze(0) + self.b_in.unsqueeze(0)
        if ckpt_chunk > 0 and self.training:
            for t0 in range(0, T, ckpt_chunk):
                zr, zi = checkpoint(
                    self._run_chunk, zr, zi, i2h[t0 : t0 + ckpt_chunk],
                    self.w_rr, self.w_ir, self.b_rec,
                    use_reentrant=False,
                )
        else:
            for t in range(T):
                zr, zi = self.step(zr, zi, i2h[t])
        out = torch.bmm(zr, self.w_out_r) + torch.bmm(zi, self.w_out_i) + self.b_out
        return out.squeeze(-1)


def make_cue_dataset(
    delay: int,
    task: str,
    M: int,
    device: torch.device,
    n_train: int = 1600,
    n_val: int = 400,
    n_test: int = 400,
    noise_std: float = 0.05,
    seed: int = 0,
):
    """Generate (u_tr, y_tr, u_va, y_va, u_te, y_te) for canonical delayed cue tasks.

    Supported tasks:
      - 'd1_lin'       : y = a (cue a at T-delay-10:T-delay, cue b at T-12:T-2)
      - 'd2_bilin'     : y = sqrt(3) * a * b (exact Fig. 20b task)
      - 'd2_leg'       : y = P_2(a) = 0.5*(3a^2 - 1), normalized to unit std
      - 'd3_leg'       : y = P_3(a) = 0.5*(5a^3 - 3a), normalized to unit std
      - 'd3_tri_early' : y = a * b * c (3 adjacent 5-step pulses at lag D), normalized
      - 'd3_tri_late'  : y = a * b * c (a at lag D, b at T-22:T-14, c at T-12:T-4), normalized
    """
    rng = np.random.default_rng(12000 + 37 * delay + seed)
    T = max(50, delay + 25)
    n_tot = n_train + n_val + n_test
    u = rng.normal(0.0, noise_std, size=(n_tot, T, 1)).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, size=(n_tot,)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(n_tot,)).astype(np.float32)
    c = rng.uniform(-1.0, 1.0, size=(n_tot,)).astype(np.float32)

    if task in ("d1_lin", "d2_bilin", "d2_leg", "d3_leg"):
        t1_end = T - delay
        t1_start = max(0, t1_end - 10)
        u[:, t1_start:t1_end, 0] += a[:, None]
        u[:, T - 12 : T - 2, 0] += b[:, None]
        if task == "d1_lin":
            y_single = a
        elif task == "d2_bilin":
            y_single = math.sqrt(3.0) * a * b
        elif task == "d2_leg":
            raw = 0.5 * (3.0 * a * a - 1.0)
            y_single = (raw - raw.mean()) / max(float(raw.std()), 1e-6)
        else:  # d3_leg
            raw = 0.5 * (5.0 * a * a * a - 3.0 * a)
            y_single = (raw - raw.mean()) / max(float(raw.std()), 1e-6)
    elif task == "d3_tri_early":
        # Three consecutive 5-step pulses ending at T - delay (so all 3 cues decay over lag D)
        T = max(60, delay + 30)
        u = rng.normal(0.0, noise_std, size=(n_tot, T, 1)).astype(np.float32)
        t_end = T - delay
        u[:, max(0, t_end - 15) : max(0, t_end - 10), 0] += a[:, None]
        u[:, max(0, t_end - 10) : max(0, t_end - 5), 0] += b[:, None]
        u[:, max(0, t_end - 5) : t_end, 0] += c[:, None]
        raw = a * b * c
        y_single = (raw - raw.mean()) / max(float(raw.std()), 1e-6)
    elif task == "d3_tri_late":
        t1_end = T - delay
        t1_start = max(0, t1_end - 10)
        u[:, t1_start:t1_end, 0] += a[:, None]
        u[:, T - 22 : T - 14, 0] += b[:, None]
        u[:, T - 12 : T - 4, 0] += c[:, None]
        raw = a * b * c
        y_single = (raw - raw.mean()) / max(float(raw.std()), 1e-6)
    else:
        raise ValueError(f"Unknown task: {task}")

    y_all = np.broadcast_to(y_single.astype(np.float32)[None, :], (M, n_tot)).copy()
    u_t = torch.from_numpy(u).permute(1, 0, 2).contiguous().to(device)
    y_t = torch.from_numpy(y_all).to(device)
    i1 = n_train
    i2 = n_train + n_val
    return (
        u_t[:, :i1], y_t[:, :i1],
        u_t[:, i1:i2], y_t[:, i1:i2],
        u_t[:, i2:], y_t[:, i2:],
    )


def train_batched_slon(
    model: BatchedSLON,
    u_tr, y_tr, u_va, y_va, u_te, y_te,
    epochs: int = 25,
    batch_size: int = 128,
    lr: float = 1e-2,
    ckpt_chunk: int = 0,
    return_best_state: bool = False,
):
    """NaN-isolated batched GPU BPTT training; returns best_test R^2 (%) and optionally best state."""
    device = u_tr.device
    M = model.M
    n_train = u_tr.shape[1]
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)

    va_ss_tot = ((y_va - y_va.mean(dim=1, keepdim=True)) ** 2).sum(dim=1).clamp(min=1e-12)
    te_ss_tot = ((y_te - y_te.mean(dim=1, keepdim=True)) ** 2).sum(dim=1).clamp(min=1e-12)
    best_val = torch.full((M,), -1e9, device=device)
    best_test = torch.zeros((M,), device=device)
    diverged = torch.zeros((M,), dtype=torch.bool, device=device)

    best_params = None
    if return_best_state:
        best_params = {k: v.detach().clone() for k, v in model.named_parameters()}

    for ep in range(epochs):
        cur_lr = lr * max(0.0, 1.0 - ep / float(epochs))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        model.train()
        perm = torch.randperm(n_train, device=device)
        for s in range(0, n_train, batch_size):
            idx = perm[s : s + batch_size]
            ub = u_tr[:, idx]
            yb = y_tr[:, idx]
            optimizer.zero_grad(set_to_none=True)
            pred = model(ub, ckpt_chunk=ckpt_chunk)
            per_m_loss = ((pred - yb) ** 2).mean(dim=1)
            finite = torch.isfinite(per_m_loss)
            diverged = diverged | (~finite)
            safe_loss = torch.where(finite, per_m_loss, torch.zeros_like(per_m_loss))
            loss = safe_loss.sum()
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
            va_ss_res = ((vp - y_va) ** 2).sum(dim=1)
            va_r2 = torch.where(vp_ok, 100.0 * (1.0 - va_ss_res / va_ss_tot), torch.full_like(va_ss_res, -1e9))

            tp = model(u_te, ckpt_chunk=0)
            tp_ok = torch.isfinite(tp).all(dim=1)
            te_ss_res = ((tp - y_te) ** 2).sum(dim=1)
            te_r2 = torch.where(
                tp_ok,
                (100.0 * (1.0 - te_ss_res / te_ss_tot)).clamp(min=0.0, max=100.0),
                torch.zeros_like(te_ss_res),
            )

            improved = va_r2 > best_val
            if improved.any():
                best_val = torch.where(improved, va_r2, best_val)
                best_test = torch.where(improved, te_r2, best_test)
                if return_best_state:
                    for k, v in model.named_parameters():
                        mask = improved.view(M, *([1] * (v.ndim - 1)))
                        best_params[k] = torch.where(mask, v.detach(), best_params[k])

    if return_best_state:
        with torch.no_grad():
            for k, v in model.named_parameters():
                v.copy_(best_params[k])

    return best_test.detach().cpu().numpy(), diverged.detach().cpu().numpy()
