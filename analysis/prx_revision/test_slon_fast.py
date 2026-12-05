"""Thorough verification + speedup benchmark for pure C++ ctypes SLON kernel vs eager Python."""
import os
import sys
import time

import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.slon_fast import SLONFastCPUFn, is_available
from models.stuart_landau import SLON


def run_fast(m, x):
    B = x.size(1)
    i2h_all = m.i2h(x)
    zr0 = torch.zeros(B, m.num_nodes, device=x.device, dtype=x.dtype)
    zi0 = torch.zeros(B, m.num_nodes, device=x.device, dtype=x.dtype)
    zr, zi = SLONFastCPUFn.apply(
        i2h_all, zr0, zi0, m.h2h.weight, m.h2h.bias,
        m.lambda_param, m.omega_param, m.gamma_real, m.gamma_imag,
        m.gain_rec, m.alpha, m.h, m.use_tanh, m.linear_dynamics,
        m.integrator == "rk4", m.substeps,
    )
    return m.h2o(torch.cat([zr, zi], dim=1))


def main():
    torch.set_num_threads(1)
    assert is_available(), "libslon_fast.so not found!"
    all_ok = True

    # 1. Exhaustive float64 equivalence across integrators, linear/nonlinear, tanh/no-tanh
    for integ, h, K in [("euler", 1.0, 1), ("euler", 0.25, 4), ("rk4", 1.0, 1), ("rk4", 0.25, 4)]:
        for lin in (False, True):
            for ut in (True, False):
                torch.manual_seed(7)
                m1 = SLON(3, 10, 4, h, 0.04, 0.224, 0.01, -0.05, -0.1, 0.1, ut, lin, integ, K).double()
                m2 = SLON(3, 10, 4, h, 0.04, 0.224, 0.01, -0.05, -0.1, 0.1, ut, lin, integ, K).double()
                m2.load_state_dict(m1.state_dict())
                x = torch.randn(12, 5, 3, dtype=torch.float64)
                y = torch.randn(5, 4, dtype=torch.float64)

                o1 = m1(x)["output"]
                ((o1 - y) ** 2).mean().backward()

                o2 = run_fast(m2, x)
                ((o2 - y) ** 2).mean().backward()

                odiff = (o1 - o2).abs().max().item()
                gdiff = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(m1.parameters(), m2.parameters()))
                ok = odiff < 1e-12 and gdiff < 1e-12
                all_ok = all_ok and ok
                print(f"[{'PASS' if ok else 'FAIL'}] {integ:5s} h={h:<4g} K={K} lin={int(lin)} tanh={int(ut)} | "
                      f"out_diff={odiff:.2e} grad_diff={gdiff:.2e}", flush=True)

    if not all_ok:
        sys.exit(1)

    # 2. float32 equivalence on full T=784 sMNIST batch
    torch.manual_seed(11)
    m1 = SLON(1, 50, 10, 1.0, 0.04, 0.224, 0.01, -0.05, -0.1, 0.0, True, False, "rk4", 1)
    m2 = SLON(1, 50, 10, 1.0, 0.04, 0.224, 0.01, -0.05, -0.1, 0.0, True, False, "rk4", 1)
    m2.load_state_dict(m1.state_dict())
    x = torch.randn(784, 64, 1)
    y = torch.randint(0, 10, (64,))
    lf = torch.nn.CrossEntropyLoss()
    lf(m1(x)["output"], y).backward()
    lf(run_fast(m2, x), y).backward()
    gdiff32 = max((p1.grad - p2.grad).abs().max().item() for p1, p2 in zip(m1.parameters(), m2.parameters()))
    print(f"[F32 T=784 rk4_h1] max_grad_diff={gdiff32:.2e}", flush=True)
    assert gdiff32 < 1e-5, f"f32 grad mismatch: {gdiff32}"

    # 3. Speed benchmark on sMNIST (T=784, B=64, N=50 and N=128)
    for N in (50, 128):
        x = torch.randn(784, 64, 1)
        y = torch.randint(0, 10, (64,))
        loss_fn = torch.nn.CrossEntropyLoss()
        for name, integ, h, K in [("euler_h1", "euler", 1.0, 1), ("rk4_h1", "rk4", 1.0, 1)]:
            m = SLON(1, N, 10, h, 0.04, 0.224, 0.01, -0.05, -0.1, 0.0, True, False, integ, K)
            loss_fn(m(x)["output"], y).backward()
            t0 = time.perf_counter()
            for _ in range(3):
                m.zero_grad()
                loss_fn(m(x)["output"], y).backward()
            t_py = (time.perf_counter() - t0) / 3.0

            loss_fn(run_fast(m, x), y).backward()
            t0 = time.perf_counter()
            for _ in range(10):
                m.zero_grad()
                loss_fn(run_fast(m, x), y).backward()
            t_cpp = (time.perf_counter() - t0) / 10.0
            print(f"[SPEED N={N:3d} {name:8s}] python={t_py*1000:6.1f}ms ({t_py*922:5.0f}s/ep) | "
                  f"cpp={t_cpp*1000:6.1f}ms ({t_cpp*922:5.0f}s/ep) | speedup={t_py/t_cpp:5.2f}x", flush=True)


if __name__ == "__main__":
    main()
