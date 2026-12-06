"""Phase 4 unified training runner for final paper-consistent rk4_h1 reruns.

Reuses phase2_train_runner.run_one so every run writes:
  results/prx_revision/phase4_paper_figures/<exp_dir>/<run_id>/{config.json, metrics.csv, checkpoint_best.pt, run_summary.json}
with automatic blow-up guard (NaN loss or |z|.max() > 1e3 -> status="diverged") and skip-if-complete.
"""
import argparse
import math
import os
import sys

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision.phase2_train_runner import run_one
from utils.device import resolve_device

P4_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase4_paper_figures")
OMEGA_SMNIST = 2.0 * math.pi / 28.0
GRID_LAM = [round(-0.5 + 0.1 * i, 2) for i in range(11)]       # [-0.5, -0.4, ..., +0.5]
GRID_GREAL = [round(-0.10 + 0.02 * i, 2) for i in range(11)]   # [-0.10, -0.08, ..., +0.10]


def _tag(val):
    return f"{val:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")


def get_phase4_specs(exp_name):
    specs = []

    if exp_name == "t1_table1_smnist_n128_lam0":
        out_base = os.path.join(P4_ROOT, "table1_smnist_n128_lam0")
        for seed in (0, 1, 2):
            rid = f"smnist_N128_lampos0p00_rk4_h1_s{seed}"
            specs.append(dict(
                run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
                dynamics="sl", use_tanh=True, num_hidden=128, lam=0.0, omega=OMEGA_SMNIST,
                alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
                epochs=40, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
            ))
        return specs

    if exp_name == "t1_fig4d_mg_map":
        out_base = os.path.join(P4_ROOT, "fig4d_mg_h25_map")
        for lam in GRID_LAM:
            for gr in GRID_GREAL:
                rid = f"mg_h25_lam{_tag(lam)}_gr{_tag(gr)}_s0"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(out_base, rid), task="mg_h25",
                    dynamics="sl", use_tanh=True, num_hidden=50, input_length=50, horizon=25, strict_windows=True,
                    lam=lam, omega=0.15, alpha=0.04, gamma_real=gr, gamma_imag=0.0, lr=1e-2, batch_size=64,
                    epochs=25, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=0,
                ))
        return specs

    if exp_name == "t1_fig4b_smnist_map":
        out_base = os.path.join(P4_ROOT, "fig4b_smnist_map")
        for lam in GRID_LAM:
            for gr in GRID_GREAL:
                rid = f"smnist_lam{_tag(lam)}_gr{_tag(gr)}_s0"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
                    dynamics="sl", use_tanh=True, num_hidden=50, lam=lam, omega=OMEGA_SMNIST,
                    alpha=0.04, gamma_real=gr, gamma_imag=0.0, lr=1e-2, batch_size=64,
                    epochs=25, patience=5, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=0,
                ))
        return specs

    if exp_name == "t1_fig6d_mg_ablation":
        out_base = os.path.join(P4_ROOT, "fig6d_mg_h25_ablation")
        variants = [
            ("SL", "sl", True), ("SL_no_tanh", "sl", False),
            ("LO", "lo", True), ("LO_no_tanh", "lo", False),
            ("DHO", "dho", True), ("DHO_no_tanh", "dho", False),
        ]
        for vname, dyn, ut in variants:
            for seed in (0, 1, 2, 3, 4):
                rid = f"mg_h25_{vname}_rk4_h1_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(out_base, rid), task="mg_h25",
                    variant=vname, dynamics=dyn, use_tanh=ut, num_hidden=50, input_length=50, horizon=25,
                    strict_windows=True, lam=-0.05, omega=0.15, alpha=0.04, gamma_real=-0.10, gamma_imag=0.0,
                    lr=1e-2, batch_size=64, epochs=50, patience=10,
                    integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                ))
        return specs

    if exp_name == "t2_fig5d_mg_scaling":
        out_base = os.path.join(P4_ROOT, "fig5d_mg_h25_scaling")
        for N in (1, 2, 4, 9, 50, 128):
            for seed in (0, 1, 2, 3, 4):
                rid = f"mg_h25_N{N:03d}_lamneg0p05_rk4_h1_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(out_base, rid), task="mg_h25",
                    dynamics="sl", use_tanh=True, num_hidden=N, input_length=50, horizon=25, strict_windows=True,
                    lam=-0.05, omega=0.15, alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
                    epochs=50, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                ))
        return specs

    if exp_name == "t2_fig5b_smnist_scaling":
        out_base = os.path.join(P4_ROOT, "fig5b_smnist_scaling")
        for N in (1, 2, 4, 9, 16, 25, 50, 128):
            ep = 40 if N == 128 else 20
            pat = 10 if N == 128 else 5
            for seed in (0, 1, 2):
                rid = f"smnist_N{N:03d}_lampos0p00_rk4_h1_s{seed}"
                specs.append(dict(
                    run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
                    dynamics="sl", use_tanh=True, num_hidden=N, lam=0.0, omega=OMEGA_SMNIST,
                    alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
                    epochs=ep, patience=pat, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                ))
        return specs

    if exp_name == "t2_fig7b_smnist_n16_ckpt":
        out_base = os.path.join(P4_ROOT, "fig7b_smnist_n16_ckpt")
        rid = "smnist_N016_lampos0p00_rk4_h1_s0"
        specs.append(dict(
            run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
            dynamics="sl", use_tanh=True, num_hidden=16, lam=0.0, omega=OMEGA_SMNIST,
            alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, lr=1e-2, batch_size=64,
            epochs=25, patience=8, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=0,
        ))
        return specs

    raise ValueError(f"Unknown Phase 4 experiment: {exp_name}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True, choices=[
        "t1_table1_smnist_n128_lam0",
        "t1_fig4d_mg_map",
        "t1_fig4b_smnist_map",
        "t1_fig6d_mg_ablation",
        "t2_fig5d_mg_scaling",
        "t2_fig5b_smnist_scaling",
        "t2_fig7b_smnist_n16_ckpt",
    ])
    p.add_argument("--task-idx", type=int, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = p.parse_args()

    if "TORCH_NUM_THREADS" in os.environ:
        torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
    specs = get_phase4_specs(args.exp)
    if args.task_idx < 0 or args.task_idx >= len(specs):
        raise ValueError(f"task-idx {args.task_idx} out of range [0, {len(specs) - 1}]")
    run_one(specs[args.task_idx], resolve_device(args.device))


if __name__ == "__main__":
    main()
