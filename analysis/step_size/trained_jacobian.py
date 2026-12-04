"""How close is a trained h = 1 SLON to its ODE? Jacobian of the vector field along test trajectories,
linearisation about z = 0, and frozen-weight evaluation with K Euler substeps per input sample.

    python analysis/step_size/trained_jacobian.py --runs smnist:<run_dir> imdb:<run_dir> --out <dir>
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from utils.model_factory import build_oscillator

SUBSTEPS = (1, 2, 4, 10, 20)


def read_header(run_dir):
    params, bars = {}, 0
    with open(os.path.join(run_dir, 'log.txt')) as f:
        for line in f:
            if line.startswith('====='):
                bars += 1
                if bars == 3:
                    break
                continue
            if bars == 2 and ': ' in line:
                key, value = line.rstrip('\n').split(': ', 1)
                params.setdefault(key, value)
    return params


def num(params, *keys, default=None):
    for k in keys:
        if k in params and params[k] not in ('None', ''):
            return float(params[k])
    return default


def load_task(task, run_dir):
    """Returns (core SLON, encode(batch) -> (T, B, n_in) inputs, targets, metric(outputs, targets), info)."""
    p = read_header(run_dir)
    state = torch.load(os.path.join(run_dir, 'best_model.pt'), map_location='cpu')
    dynamics = p.get('dynamics', 'sl')
    assert dynamics in ('sl', 'lo'), f'only sl/lo supported, got {dynamics}'
    common = dict(h=num(p, 'h'), alpha=num(p, 'alpha'), omega=num(p, 'omega'), gamma=num(p, 'gamma', default=0.01))
    sl_kw = dict(lambda_param=num(p, 'lambda_param', 'lambda'), gamma_real=num(p, 'gamma_real'),
                 gamma_imag=num(p, 'gamma_imag'), use_tanh=p.get('use_tanh', 'True') == 'True' and p.get('no_tanh') != 'True')
    seed = int(num(p, 'seed', default=1))

    if task == 'imdb':
        from training.train_imdb import SLONWithEmbedding, collate_batch, load_imdb_data
        max_len, min_freq = int(num(p, 'max_len')), int(num(p, 'min_freq', default=2))
        vocab, train_data, test_data = load_imdb_data(os.path.join(PROJECT_ROOT, 'data', 'imdb_cache'), min_freq, max_len)
        gen = torch.Generator().manual_seed(seed)
        torch.randperm(len(train_data), generator=gen)
        test_data = [test_data[i] for i in torch.randperm(len(test_data), generator=gen).tolist()]
        vocab_size, embed_dim = state['embedding.weight'].shape
        model = SLONWithEmbedding(vocab_size, embed_dim, int(num(p, 'num_hidden')), 2, common['h'], common['alpha'],
                                  common['omega'], common['gamma'], vocab.word2idx['<pad>'], dynamics=dynamics, **sl_kw)
        model.load_state_dict(state)
        model.eval()
        loader = torch.utils.data.DataLoader(test_data, batch_size=1000, shuffle=False, collate_fn=collate_batch)

        def encode(ids):
            return (model.embedding(ids) / math.sqrt(embed_dim) * 3.0).permute(1, 0, 2)

        metric = lambda out, y: 100.0 * (out.argmax(1) == y).float().mean().item()
        return model.slon, loader, encode, metric, p

    if task == 'smnist':
        import torchvision
        test_set = torchvision.datasets.MNIST(root=os.path.join(PROJECT_ROOT, 'data'), train=False,
                                              transform=torchvision.transforms.ToTensor(), download=False)
        loader = torch.utils.data.DataLoader(test_set, batch_size=1000, shuffle=False)
        torch.manual_seed(seed)
        perm = torch.randperm(784) if p.get('shuffle') == 'True' else None
        n_in, n_out = 1, 10

        def encode(images):
            seq = images.reshape(-1, 1, 784).permute(2, 0, 1)
            return seq[perm] if perm is not None else seq

        metric = lambda out, y: 100.0 * (out.argmax(1) == y).float().mean().item()
    elif task == 'mackey_glass':
        from training.train_mackey_glass import build_dataloaders
        _, _, test_loader, _, _, _ = build_dataloaders(
            series_length=int(num(p, 'series_length')), input_length=int(num(p, 'input_length')),
            horizon=int(num(p, 'horizon')), batch_size=1000, val_fraction=num(p, 'val_fraction'),
            test_fraction=num(p, 'test_fraction'), tau=num(p, 'mg_tau'), delta_t=num(p, 'mg_delta_t'),
            beta=num(p, 'mg_beta'), gamma_mg=num(p, 'mg_gamma'), n=num(p, 'mg_n'), x0=num(p, 'mg_x0'), seed=seed,
            remove_top_n_freqs=int(num(p, 'remove_top_n_freqs', default=0)))
        loader = ((x, y) for x, y, _, _ in test_loader)
        loader = list(loader)
        n_in, n_out = 1, 1
        encode = lambda x: x.permute(1, 0, 2)

        def metric(out, y):
            out, y = out.reshape(-1).numpy(), y.reshape(-1).numpy()
            return 100.0 * float(1 - np.sum((y - out) ** 2) / np.sum((y - y.mean()) ** 2))
    else:
        raise ValueError(task)

    core = build_oscillator(dynamics, n_in, int(num(p, 'num_hidden')), n_out, **common, **sl_kw)
    core.load_state_dict(state)
    core.eval()
    return core, loader, encode, metric, p


@torch.no_grad()
def run_substeps(core, inputs, k, record=False):
    """K Euler substeps of h_train / K per input sample, input held constant, recurrence recomputed each substep."""
    h_train = core.h
    core.h = h_train / k
    b = inputs.size(1)
    x = torch.zeros(b, core.num_nodes)
    y = torch.zeros(b, core.num_nodes)
    states = []
    try:
        for t in range(inputs.size(0)):
            if record:
                states.append(torch.cat([x, y], 1))
            for _ in range(k):
                x, y = core.dynamics_step(x, y, inputs[t])
    finally:
        core.h = h_train
    s = torch.cat([x, y], 1)
    return core.h2o(s), s, (torch.stack(states) if record else None)


def make_field(core):
    n = core.num_nodes
    lam, om = core.lambda_param, core.omega_param
    gr, gi = core.gamma_real, core.gamma_imag
    wi, bi, wh, bh = core.i2h.weight, core.i2h.bias, core.h2h.weight, core.h2h.bias

    def field(s, u):
        x, y = s[:n], s[n:]
        pre = F.linear(u, wi, bi) + core.gain_rec * F.linear(s, wh, bh)
        force = core.alpha * (torch.tanh(pre) if core.use_tanh else pre)
        if core.linear_dynamics:
            r2 = torch.zeros_like(x)
        else:
            r2 = x * x + y * y
        dx = lam * x - om * y + (gr * x - gi * y) * r2 + force
        dy = om * x + lam * y + (gi * x + gr * y) * r2
        return torch.cat([dx, dy])

    return field


def jac_eigs(core, field, s, u, chunk=2048):
    jac = torch.func.vmap(torch.func.jacrev(field, argnums=0))
    out = []
    with torch.no_grad():
        for i in range(0, len(s), chunk):
            out.append(torch.linalg.eigvals(jac(s[i:i + chunk], u[i:i + chunk]).double()))
    return torch.cat(out).numpy()


def pct(a):
    a = np.asarray(a)
    return {'median': float(np.median(a)), 'p95': float(np.percentile(a, 95)), 'max': float(a.max())}


def mode_summary(mu, h):
    """Slowest ODE mode and slowest Euler mode of eigenvalues mu (continuous time)."""
    m = 1 + h * mu
    i_ode, i_eul = np.argmax(mu.real), np.argmax(np.abs(m))
    ode_rate, eul_rate = mu.real[i_ode], np.log(np.abs(m[i_eul])) / h
    return {
        'ode_slowest_re': float(ode_rate), 'ode_slowest_im': float(mu.imag[i_ode]),
        'ode_memory_time': float(-1 / ode_rate) if ode_rate < 0 else float('inf'),
        'euler_slowest_rate': float(eul_rate), 'euler_slowest_rot': float(np.angle(m[i_eul]) / h),
        'euler_memory_time': float(-1 / eul_rate) if eul_rate < 0 else float('inf'),
        'n_ode_unstable': int((mu.real > 0).sum()), 'n_euler_unstable': int((np.abs(m) > 1).sum()),
        'n_flipped': int(((mu.real < 0) & (np.abs(m) > 1)).sum()),
    }


def analyse(task, run_dir, n_traj, max_points_per_seq):
    core, loader, encode, metric, params = load_task(task, run_dir)
    h = core.h
    field = make_field(core)
    first_x, _ = next(iter(loader))
    inputs = encode(first_x[:n_traj]).detach()
    res = {'task': task, 'run_dir': run_dir, 'h_train': h, 'num_hidden': core.num_nodes,
           'lambda': float(core.lambda_param[0]), 'omega': float(core.omega_param[0]),
           'gamma_real': float(core.gamma_real[0]), 'gamma_imag': float(core.gamma_imag[0]), 'alpha': core.alpha}

    # the field must reproduce the model's own Euler step
    s0 = torch.randn(4, 2 * core.num_nodes) * 0.3
    with torch.no_grad():
        xs, ys = core.dynamics_step(s0[:, :core.num_nodes], s0[:, core.num_nodes:], inputs[0, :4])
        step = s0 + h * torch.stack([field(s0[i], inputs[0, i]) for i in range(4)])
    assert torch.allclose(torch.cat([xs, ys], 1), step, atol=1e-5), 'field does not match dynamics_step'

    # 1. Jacobian along the trained (h = 1) test trajectories
    _, _, states = run_substeps(core, inputs, 1, record=True)
    t_len = states.size(0)
    stride = max(1, t_len // max_points_per_seq)
    idx = torch.arange(0, t_len, stride)
    s_pts = states[idx].reshape(-1, states.size(-1))
    u_pts = inputs[idx].reshape(-1, inputs.size(-1))
    mu = jac_eigs(core, field, s_pts, u_pts)
    m = 1 + h * mu
    res['traj'] = {
        'n_points': int(len(mu)), 'stride': int(stride),
        'h_max_abs_mu': pct(h * np.abs(mu).max(1)),
        'euler_vs_exp_err': pct(np.abs(m - np.exp(h * mu)).max(1)),
        'max_re_mu': pct(mu.real.max(1)),
        'max_log_abs_euler_mult_over_h': pct(np.log(np.abs(m)).max(1) / h),
        'frac_points_with_flipped_mode': float(((mu.real < 0) & (np.abs(m) > 1)).any(1).mean()),
        'frac_modes_flipped': float(((mu.real < 0) & (np.abs(m) > 1)).mean()),
        'state_radius': pct(torch.sqrt(states[..., :core.num_nodes] ** 2 + states[..., core.num_nodes:] ** 2).numpy().ravel()),
    }

    # 2. linearisation about z = 0 with zero input, and about the zero-input attractor of the h = 1 map
    u0 = torch.zeros(1, inputs.size(-1))
    mu0 = jac_eigs(core, field, torch.zeros(1, 2 * core.num_nodes), u0)[0]
    res['z0'] = mode_summary(mu0, h)
    res['z0']['h_max_abs_mu'] = float(h * np.abs(mu0).max())
    lin = core.lambda_param.numpy() + 1j * core.omega_param.numpy()
    res['uncoupled'] = mode_summary(lin, h)
    zero_seq = torch.zeros(3000, 1, inputs.size(-1))
    attractor = {}
    for k in (1, 20):
        _, s_end, rec = run_substeps(core, zero_seq, k, record=True)
        tail = rec[-200:, 0]
        r = torch.sqrt(tail[:, :core.num_nodes] ** 2 + tail[:, core.num_nodes:] ** 2)
        attractor[f'K{k}'] = {'mean_radius': float(r[-1].mean()), 'max_radius': float(r[-1].max()),
                              'radius_change_last200': float((r.max(0).values - r.min(0).values).max()),
                              'step_residual': float((rec[-1, 0] - rec[-2, 0]).norm() / (rec[-1, 0].norm() + 1e-12))}
        if k == 1:
            mu_a = jac_eigs(core, field, s_end, u0)[0]
            attractor['K1']['linearisation'] = mode_summary(mu_a, h)
    res['zero_input_attractor'] = attractor

    # 3. frozen-weight evaluation with K substeps, and divergence of states from the K = 20 trajectory
    metrics = {}
    for k in SUBSTEPS:
        outs, ys = [], []
        for xb, yb in loader:
            with torch.no_grad():
                outs.append(run_substeps(core, encode(xb), k)[0])
            ys.append(yb)
        metrics[f'K{k}'] = metric(torch.cat(outs), torch.cat(ys))
        print(f'  {task} K={k}: {metrics[f"K{k}"]:.3f}', flush=True)
    res['substep_metric'] = metrics
    _, _, ref = run_substeps(core, inputs, 20, record=True)
    for k in (1, 4, 10):
        _, _, rec = run_substeps(core, inputs, k, record=True)
        err = (rec - ref).norm(dim=-1) / (ref.norm(dim=-1) + 1e-8)
        res[f'state_rel_err_K{k}_vs_K20'] = {'final': float(err[-1].median()), 'max_over_time': float(err.median(1).values.max())}
    return res


def fmt_time(t):
    return 'inf' if not np.isfinite(t) else f'{t:.1f}'


def write_summary(results, path):
    lines = ['# Trained h = 1 networks vs their ODE', '',
             '## Jacobian along test trajectories (h = 1)', '',
             '| run | N | lambda | h max|mu| (med / p95 / max) | max_i |(1+h mu)-exp(h mu)| (med / p95) | '
             'flipped-mode points | max Re mu (med) | max log|1+h mu| (med) |', '|---|---|---|---|---|---|---|---|']
    for r in results:
        t = r['traj']
        lines.append(f"| {r['name']} | {r['num_hidden']} | {r['lambda']:g} | "
                     f"{t['h_max_abs_mu']['median']:.3f} / {t['h_max_abs_mu']['p95']:.3f} / {t['h_max_abs_mu']['max']:.3f} | "
                     f"{t['euler_vs_exp_err']['median']:.4f} / {t['euler_vs_exp_err']['p95']:.4f} | "
                     f"{100 * t['frac_points_with_flipped_mode']:.0f}% | {t['max_re_mu']['median']:+.4f} | "
                     f"{t['max_log_abs_euler_mult_over_h']['median']:+.4f} |")
    lines += ['', '## Linearisation about z = 0, zero input (memory time in input samples)', '',
              '| run | ODE slowest Re mu | ODE memory | Euler slowest log|m| | Euler memory | uncoupled ODE / Euler memory | '
              'unstable modes ODE / Euler | flipped |', '|---|---|---|---|---|---|---|---|']
    for r in results:
        z, u = r['z0'], r['uncoupled']
        lines.append(f"| {r['name']} | {z['ode_slowest_re']:+.4f} | {fmt_time(z['ode_memory_time'])} | "
                     f"{z['euler_slowest_rate']:+.4f} | {fmt_time(z['euler_memory_time'])} | "
                     f"{fmt_time(u['ode_memory_time'])} / {fmt_time(u['euler_memory_time'])} | "
                     f"{z['n_ode_unstable']} / {z['n_euler_unstable']} | {z['n_flipped']} |")
    lines += ['', '## Zero-input attractor (3000 samples) at h = 1 vs K = 20 substeps', '',
              '| run | mean radius h=1 | mean radius K=20 | residual h=1 | residual K=20 |', '|---|---|---|---|---|']
    for r in results:
        a = r['zero_input_attractor']
        lines.append(f"| {r['name']} | {a['K1']['mean_radius']:.3f} | {a['K20']['mean_radius']:.3f} | "
                     f"{a['K1']['step_residual']:.1e} | {a['K20']['step_residual']:.1e} |")
    lines += ['', '## Frozen-weight evaluation with K substeps (h = 1/K), test metric', '',
              '| run | ' + ' | '.join(f'K={k}' for k in SUBSTEPS) + ' | state rel. err K=1 vs K=20 (final / max) |',
              '|---|' + '---|' * (len(SUBSTEPS) + 1)]
    for r in results:
        e = r['state_rel_err_K1_vs_K20']
        lines.append(f"| {r['name']} | " + ' | '.join(f"{r['substep_metric'][f'K{k}']:.2f}" for k in SUBSTEPS)
                     + f" | {e['final']:.2f} / {e['max_over_time']:.2f} |")
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--runs', nargs='+', required=True, help='task:run_dir with task in smnist, imdb, mackey_glass')
    p.add_argument('--out', required=True)
    p.add_argument('--n-traj', type=int, default=256)
    p.add_argument('--max-points-per-seq', type=int, default=200)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    results = []
    for spec in args.runs:
        task, run_dir = spec.split(':', 1)
        name = f'{task}/{os.path.basename(os.path.normpath(run_dir))}'
        print(f'== {name}', flush=True)
        try:
            r = analyse(task, run_dir, args.n_traj, args.max_points_per_seq)
        except Exception as e:
            print(f'FAILED {name}: {e!r}', flush=True)
            continue
        r['name'] = name
        results.append(r)
        with open(os.path.join(args.out, name.replace('/', '__') + '.json'), 'w') as f:
            json.dump(r, f, indent=1, default=float)
        write_summary(results, os.path.join(args.out, 'summary.md'))


if __name__ == '__main__':
    main()
