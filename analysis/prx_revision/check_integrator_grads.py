"""Phase 0.3: Verify autograd gradients against central finite differences for
euler_h1, euler_h025 (K=4), and rk4_h1 on T=10, N=8 in float64.
"""
import json
import os
import sys

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from utils.model_factory import build_oscillator

CONFIGS = [
    ("euler_h1", "euler", 1.0, 1),
    ("euler_h025", "euler", 0.25, 4),
    ("rk4_h1", "rk4", 1.0, 1),
]


def check_one(dynamics, name, integrator, h, substeps, eps=1e-6):
    torch.manual_seed(42)
    T, B, N_in, N, N_out = 10, 2, 3, 8, 2
    x = torch.randn(T, B, N_in, dtype=torch.float64)
    target = torch.randn(B, N_out, dtype=torch.float64)

    model = build_oscillator(
        dynamics, N_in, N, N_out, h, alpha=0.05, omega=0.224, gamma=0.01,
        lambda_param=-0.05, gamma_real=-0.1, gamma_imag=0.1, use_tanh=True,
        integrator=integrator, substeps=substeps,
    ).double()

    out = model(x)["output"]
    loss = ((out - target) ** 2).mean()
    loss.backward()

    max_abs_err = 0.0
    max_rel_err = 0.0
    for pname, p in model.named_parameters():
        ag = p.grad.detach().clone().reshape(-1)
        flat = p.data.reshape(-1)
        num = torch.zeros_like(ag)
        with torch.no_grad():
            for i in range(flat.numel()):
                orig = flat[i].item()
                flat[i] = orig + eps
                lp = ((model(x)["output"] - target) ** 2).mean().item()
                flat[i] = orig - eps
                lm = ((model(x)["output"] - target) ** 2).mean().item()
                flat[i] = orig
                num[i] = (lp - lm) / (2.0 * eps)
        abs_err = (ag - num).abs().max().item()
        denom = torch.maximum(ag.abs(), num.abs()).clamp(min=1e-8)
        rel_err = ((ag - num).abs() / denom).max().item()
        max_abs_err = max(max_abs_err, abs_err)
        max_rel_err = max(max_rel_err, rel_err)

    passed = max_abs_err < 1e-7
    return {
        "dynamics": dynamics,
        "config": name,
        "integrator": integrator,
        "h": h,
        "substeps": substeps,
        "max_abs_err": max_abs_err,
        "max_rel_err": max_rel_err,
        "passed": passed,
    }


def main():
    torch.set_num_threads(1)
    results = []
    all_ok = True
    for dynamics in ("sl", "lo", "dho"):
        for name, integrator, h, substeps in CONFIGS:
            res = check_one(dynamics, name, integrator, h, substeps)
            results.append(res)
            status = "PASS" if res["passed"] else "FAIL"
            print(f"[{status}] {dynamics:3s} {name:10s} max_abs={res['max_abs_err']:.2e} max_rel={res['max_rel_err']:.2e}")
            all_ok = all_ok and res["passed"]

    out_path = os.path.join(PROJECT_ROOT, "results", "prx_revision", "audit", "grad_check.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
