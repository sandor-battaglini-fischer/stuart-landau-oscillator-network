"""Single uncoupled SL node without input: Euler at step h vs an RK4 reference, at the same physical time."""
import argparse
import json
import os

import numpy as np

LAMBDAS = (-0.1, -0.05, 0.0, 0.1)
OMEGAS = (0.036, 0.15, 0.224)
HS = (1.0, 0.5, 0.25, 0.1, 0.01)


def field(z, lam, om, gr, gi):
    return (lam + 1j * om) * z + (gr + 1j * gi) * np.abs(z) ** 2 * z


def integrate(z0, lam, om, gr, gi, h, t_end, method, n_record):
    """Returns z at n_record+1 equally spaced physical times in [0, t_end]."""
    n_steps = int(round(t_end / h))
    stride = n_steps // n_record
    out = [z0.copy()]
    z = z0.copy()
    for k in range(1, n_steps + 1):
        if method == 'euler':
            z = z + h * field(z, lam, om, gr, gi)
        else:
            k1 = field(z, lam, om, gr, gi)
            k2 = field(z + 0.5 * h * k1, lam, om, gr, gi)
            k3 = field(z + 0.5 * h * k2, lam, om, gr, gi)
            k4 = field(z + h * k3, lam, om, gr, gi)
            z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if k % stride == 0:
            out.append(z.copy())
    return np.array(out)


def measure(traj, t_end, lin_window):
    """Decay rate and rotation per unit time from the small-amplitude (linear) start, final radius at t_end."""
    times = np.linspace(0, t_end, len(traj))
    sel = times <= lin_window
    r = np.abs(traj[sel])
    phase = np.unwrap(np.angle(traj[sel]), axis=0)
    rate = np.polyfit(times[sel], np.log(r), 1)[0]
    rot = np.polyfit(times[sel], phase, 1)[0]
    return rate, rot, np.abs(traj[-1]), np.abs(traj[-len(traj) // 10:]).std(axis=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--gamma-real', type=float, default=-0.1)
    p.add_argument('--gamma-imag', type=float, nargs='+', default=[0.0, 0.1])
    p.add_argument('--t-end', type=float, default=5000.0)
    p.add_argument('--lin-window', type=float, default=50.0, help='fit window for rate/rotation (r0 = 1e-4)')
    p.add_argument('--ref-h', type=float, default=0.005)
    p.add_argument('--out', type=str, required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    lam, om, gi = np.meshgrid(LAMBDAS, OMEGAS, args.gamma_imag, indexing='ij')
    lam, om, gi = lam.ravel(), om.ravel(), gi.ravel()
    gr = args.gamma_real
    n_record = 5000

    rows = []
    for method, h in [('rk4', args.ref_h)] + [('euler', h) for h in HS]:
        # small start for the linear rate/rotation, large start to check the attractor from above
        small = integrate(np.full(lam.shape, 1e-4 + 0j), lam, om, gr, gi, h, args.t_end, method, n_record)
        large = integrate(np.full(lam.shape, 2.0 + 0j), lam, om, gr, gi, h, args.t_end, method, n_record)
        rate, rot, r_small, wobble = measure(small, args.t_end, args.lin_window)
        r_large = np.abs(large[-1])
        mult = 1 + h * (lam + 1j * om)
        for i in range(len(lam)):
            rows.append({
                'method': method, 'h': h, 'lambda': lam[i], 'omega': om[i], 'gamma_real': gr, 'gamma_imag': gi[i],
                'rate': rate[i], 'rot': rot[i], 'r_final_from_small': r_small[i], 'r_final_from_large': r_large[i],
                'r_wobble': wobble[i],
                'rate_linear_exact': np.log(np.abs(mult[i])) / h, 'rot_linear_exact': np.angle(mult[i]) / h,
            })
        print(f'{method} h={h} done', flush=True)

    with open(os.path.join(args.out, 'node_convergence.json'), 'w') as f:
        json.dump(rows, f, indent=1, default=float)
    write_table(rows, args, os.path.join(args.out, 'node_convergence.md'))


def write_table(rows, args, path):
    ref = {(r['lambda'], r['omega'], r['gamma_imag']): r for r in rows if r['method'] == 'rk4'}
    r_ode = lambda lam: np.sqrt(-lam / args.gamma_real) if lam > 0 else 0.0
    lines = [
        f'# Isolated SL node, no input (gamma_real = {args.gamma_real}, T = {args.t_end})',
        '',
        'rate / rot: linear decay rate and rotation per unit time (= per input sample), fitted for t <= '
        f'{args.lin_window} from |z0| = 1e-4. r_T: |z| at T from |z0| = 1e-4 / from |z0| = 2. '
        f'Reference: RK4 at h = {args.ref_h}; ODE limit-cycle radius sqrt(-lambda/gamma_real) for lambda > 0, '
        'algebraic decay to 0 for lambda = 0.',
        '',
    ]
    for gi in args.gamma_imag:
        lines += [f'## gamma_imag = {gi}', '',
                  '| lambda | omega | h | rate | rot | r_T (small / large) | rate err | rot err |',
                  '|---|---|---|---|---|---|---|---|']
        for r in rows:
            if r['gamma_imag'] != gi:
                continue
            k = ref[(r['lambda'], r['omega'], gi)]
            tag = 'RK4 ref' if r['method'] == 'rk4' else f"{r['h']:g}"
            lines.append(
                f"| {r['lambda']:g} | {r['omega']:g} | {tag} | {r['rate']:+.4f} | {r['rot']:.4f} | "
                f"{r['r_final_from_small']:.3f} / {r['r_final_from_large']:.3f} | "
                f"{r['rate'] - k['rate']:+.4f} | {r['rot'] - k['rot']:+.4f} |")
        lines.append('')
    lines.append(f"ODE limit-cycle radius for lambda = 0.1: {r_ode(0.1):.3f}")
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()
