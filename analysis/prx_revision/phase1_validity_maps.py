"""Phase 1.1: Isolated-node validity maps for euler_h1, euler_h025, rk4_h1 vs RK4 (h=0.01, T=2000)."""
import argparse
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from analysis.prx_revision._plot_style import PALETTE, paper_rc, pct_str, save_prx_figure

OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase1_integrator_benchmark")
FIG_PNG = os.path.join(PROJECT_ROOT, "results", "prx_revision", "figures_png", "01_integrator_validity_maps.png")

OMEGA_IMDB = 2.0 * math.pi / 175.0
OMEGA_MG = 0.15
OMEGA_SMNIST = 2.0 * math.pi / 28.0

LAMBDAS = np.round(np.arange(-0.5, 0.501, 0.05), 6)
OMEGAS = np.array(
    sorted(set(np.round(np.arange(0.02, 0.361, 0.02), 6).tolist() + [OMEGA_IMDB, OMEGA_MG, OMEGA_SMNIST])),
    dtype=np.float64,
)
GAMMA_REAL = -0.1
GAMMA_IMAGS = (0.0, 0.1)

CANDIDATES = [
    ("euler_h1", "euler", 1.0, 1),
    ("euler_h025", "euler", 0.25, 4),
    ("rk4_h1", "rk4", 1.0, 1),
]


def rhs(z, mu, gamma):
    return mu * z + gamma * (z.real * z.real + z.imag * z.imag) * z


def step_batch(z, mu, gamma, method, h, substeps):
    if method == "euler":
        for _ in range(substeps):
            z = z + h * rhs(z, mu, gamma)
            z = np.where(np.abs(z) > 1e6, np.nan + 1j * np.nan, z)
    else:
        half_h = 0.5 * h
        sixth_h = h / 6.0
        for _ in range(substeps):
            k1 = rhs(z, mu, gamma)
            k2 = rhs(z + half_h * k1, mu, gamma)
            k3 = rhs(z + half_h * k2, mu, gamma)
            k4 = rhs(z + h * k3, mu, gamma)
            z = z + sixth_h * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            z = np.where(np.abs(z) > 1e6, np.nan + 1j * np.nan, z)
    return z


def integrate_linear(mu, gamma, method, h, substeps):
    z0 = np.full_like(mu, 1e-6 + 0j, dtype=np.complex128)
    z1 = step_batch(z0, mu, gamma, method, h, substeps)
    z = z1
    for _ in range(4):
        z = step_batch(z, mu, gamma, method, h, substeps)
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.log(np.abs(z) / 1e-6) / 5.0
        rot = np.angle(z1 / z0)
    return rate, rot


def integrate_nonlinear(mu, gamma, method, h, substeps, t_end=2000):
    z = np.full_like(mu, 1e-4 + 0j, dtype=np.complex128)
    for _ in range(t_end):
        z = step_batch(z, mu, gamma, method, h, substeps)
    return np.abs(z)


def evaluate_grid(gamma_imag):
    lam_grid, om_grid = np.meshgrid(LAMBDAS, OMEGAS, indexing="ij")
    mu = lam_grid + 1j * om_grid
    gamma = np.full_like(mu, GAMMA_REAL + 1j * gamma_imag, dtype=np.complex128)

    t0 = time.perf_counter()
    # Gold-standard reference: RK4 at h=0.01, T=2000 (substeps=100 per unit time)
    r_ref = integrate_nonlinear(mu, gamma, "rk4", 0.01, 100, t_end=2000)
    t_ref = time.perf_counter() - t0
    print(f"[gamma_imag={gamma_imag}] RK4 h=0.01 reference done in {t_ref:.1f}s")

    out = {"gamma_imag": gamma_imag, "r_ref": r_ref.tolist(), "integrators": {}}
    for name, method, h, substeps in CANDIDATES:
        t1 = time.perf_counter()
        rate, rot = integrate_linear(mu, gamma, method, h, substeps)
        r_T = integrate_nonlinear(mu, gamma, method, h, substeps, t_end=2000)
        dt = time.perf_counter() - t1

        rate_err = np.abs(rate - lam_grid)
        rate_tol = np.where(np.abs(lam_grid) >= 0.1, 0.05 * np.abs(lam_grid), 0.005)
        rate_ok = np.isfinite(rate_err) & (rate_err < rate_tol)

        rot_rel_err = np.abs(rot - om_grid) / om_grid
        rot_ok = np.isfinite(rot_rel_err) & (rot_rel_err < 0.02)

        radius_err = np.where(lam_grid > 0, np.abs(r_T - r_ref), r_T)
        radius_ok = np.isfinite(r_T) & np.where(lam_grid > 0, np.abs(r_T - r_ref) < 0.02, r_T < 0.05)

        passed = rate_ok & rot_ok & radius_ok

        # Normalized max error across the 3 criteria (< 1.0 means PASS)
        norm_rate = rate_err / rate_tol
        norm_rot = rot_rel_err / 0.02
        norm_rad = np.where(lam_grid > 0, np.abs(r_T - r_ref) / 0.02, r_T / 0.05)
        max_norm_err = np.maximum(np.maximum(norm_rate, norm_rot), norm_rad)
        max_norm_err = np.where(np.isfinite(max_norm_err), max_norm_err, 1e3)

        pass_pct = 100.0 * float(np.mean(passed))
        print(f"  {name:10s}: PASS {int(passed.sum())}/{passed.size} ({pass_pct:.1f}%) in {dt:.2f}s")

        # Per-task omega slices
        task_slices = {}
        for tname, om_val in (("IMDb", OMEGA_IMDB), ("MG", OMEGA_MG), ("sMNIST", OMEGA_SMNIST)):
            j = int(np.argmin(np.abs(OMEGAS - om_val)))
            p_slice = passed[:, j]
            pass_lams = [float(LAMBDAS[i]) for i in range(len(LAMBDAS)) if p_slice[i]]
            fail_lams = [float(LAMBDAS[i]) for i in range(len(LAMBDAS)) if not p_slice[i]]
            task_slices[tname] = {
                "omega": float(OMEGAS[j]),
                "pass_count": int(p_slice.sum()),
                "total": int(len(LAMBDAS)),
                "pass_lambdas": pass_lams,
                "fail_lambdas": fail_lams,
                "lambda_zero_r_T": float(r_T[int(np.argmin(np.abs(LAMBDAS))), j]),
                "lambda_neg005_pass": bool(p_slice[int(np.argmin(np.abs(LAMBDAS + 0.05)))]),
                "lambda_0_pass": bool(p_slice[int(np.argmin(np.abs(LAMBDAS)))]),
                "lambda_pos005_pass": bool(p_slice[int(np.argmin(np.abs(LAMBDAS - 0.05)))]),
                "lambda_pos010_pass": bool(p_slice[int(np.argmin(np.abs(LAMBDAS - 0.10)))]),
            }

        out["integrators"][name] = {
            "pass_count": int(passed.sum()),
            "total": int(passed.size),
            "pass_pct": pass_pct,
            "passed": passed.astype(int).tolist(),
            "rate_ok": rate_ok.astype(int).tolist(),
            "rot_ok": rot_ok.astype(int).tolist(),
            "radius_ok": radius_ok.astype(int).tolist(),
            "rate_err": np.where(np.isfinite(rate_err), rate_err, -1.0).tolist(),
            "rot_rel_err": np.where(np.isfinite(rot_rel_err), rot_rel_err, -1.0).tolist(),
            "r_T": np.where(np.isfinite(r_T), r_T, -1.0).tolist(),
            "max_norm_err": np.clip(max_norm_err, 0.0, 1e3).tolist(),
            "task_slices": task_slices,
        }
    return out


def plot_validity_maps(res_gi0, out_png):
    rc = paper_rc(**{
        "font.size": 22,
        "axes.titlesize": 23,
        "axes.labelsize": 25,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "figure.titlesize": 25,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
    })
    pct = pct_str()
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.4), sharey=True, constrained_layout=True)
        titles = {
            "euler_h1": r"(a) Euler ($h=1.0$)",
            "euler_h025": r"(b) Euler ($h=0.25$)",
            "rk4_h1": r"(c) RK4 ($h=1.0$)",
        }
        L, W = np.meshgrid(LAMBDAS, OMEGAS, indexing="ij")

        for ax, (name, _, _, _) in zip(axes, CANDIDATES):
            data = res_gi0["integrators"][name]
            passed = np.array(data["passed"], dtype=float)
            err = np.array(data["max_norm_err"], dtype=float)
            log_err = np.log10(np.clip(err, 1e-4, 1e2))

            im = ax.pcolormesh(L, W, log_err, shading="nearest", cmap="RdYlGn_r", vmin=-2.0, vmax=1.5)
            ax.contour(L, W, err, levels=[1.0], colors=["black"], linewidths=2.4)
            ax.contour(L, W, err, levels=[0.1, 0.5, 5.0], colors=["white"], linewidths=0.9, linestyles="--", alpha=0.8)

            fail_mask = passed < 0.5
            if fail_mask.any():
                ax.scatter(L[fail_mask], W[fail_mask], s=14, c="black", marker="x", alpha=0.5, linewidths=0.8)

            for label, om_val, ls in (
                (r"$\omega_{\mathrm{IMDb}}$", OMEGA_IMDB, ":"),
                (r"$\omega_{\mathrm{MG}}$", OMEGA_MG, "-."),
                (r"$\omega_{\mathrm{sMNIST}}$", OMEGA_SMNIST, "--"),
            ):
                ax.axhline(om_val, color=PALETTE["blue"], linestyle=ls, linewidth=1.8)
                if ax is axes[-1]:
                    ax.text(0.54, om_val, label, va="center", ha="left", fontsize=19, color=PALETTE["blue"])

            ax.axvline(0.0, color="white", linestyle=":", linewidth=1.4, alpha=0.85)
            ax.set_title(titles[name], loc="left", pad=10)
            ax.set_xlabel(r"$\lambda$")
            ax.set_xticks([-0.4, 0.0, 0.4])
            ax.set_xlim(-0.525, 0.525)
            ax.set_ylim(0.01, 0.37)

        axes[0].set_ylabel(r"$\omega$")
        cbar = fig.colorbar(im, ax=axes, shrink=0.92, pad=0.11)
        cbar.set_label(r"$\log_{10}(\max\ \mathrm{norm.\ error})$", fontsize=22)
        cbar.ax.tick_params(labelsize=20)
        fig.suptitle(r"Isolated Node Validity Maps ($\gamma_{\mathrm{real}}=-0.1,\ \gamma_{\mathrm{imag}}=0$, ref: RK4 $h=0.01$)")
        save_prx_figure(fig, out_png, FIG_PNG)
    print(f"Saved {out_png} & {FIG_PNG}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    json_path = os.path.join(OUT_DIR, "validity_maps.json")
    if args.plot_only and os.path.isfile(json_path):
        with open(json_path) as f:
            all_res = json.load(f)
    else:
        all_res = {
            "lambdas": LAMBDAS.tolist(),
            "omegas": OMEGAS.tolist(),
            "gamma_real": GAMMA_REAL,
            "by_gamma_imag": {},
        }
        for gi in GAMMA_IMAGS:
            all_res["by_gamma_imag"][str(gi)] = evaluate_grid(gi)
        with open(json_path, "w") as f:
            json.dump(all_res, f, indent=2)
        print(f"Saved {json_path}")

    plot_validity_maps(all_res["by_gamma_imag"]["0.0"], os.path.join(OUT_DIR, "integrator_validity_maps.png"))


if __name__ == "__main__":
    main()
