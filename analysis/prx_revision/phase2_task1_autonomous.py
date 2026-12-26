"""Phase 2, Priority 1A: Autonomous Dynamics of Trained Networks (u(t) = 0, T_auto = 1000).

Evaluates both legacy euler_h1 checkpoints and new rk4_h1 checkpoints under:
  - trained integrator vs RK4 h=0.05 (K=20)
  - perturbation control (||delta z|| = 1e-3)
  - isolated-node control (W_rec = 0, b = 0)
  - bias-only control (W_rec = 0, keep b)
  - recurrence-only control (keep W_rec, b = 0)
"""
import argparse
import csv
import glob
import json
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import PALETTE, paper_rc, save_prx_figure
from training.train_imdb import SLONWithEmbedding, collate_batch, load_imdb_data
from training.train_mackey_glass import build_dataloaders as build_mg_loaders
from utils.model_factory import build_oscillator

OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision", "task1_autonomous")
FIG_PNG = os.path.join(PROJECT_ROOT, "results", "prx_revision", "figures_png", "03_autonomous_traces.png")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def parse_legacy_header(log_path):
    params, bars = {}, 0
    with open(log_path) as f:
        for line in f:
            if line.startswith("====="):
                bars += 1
                if bars == 3:
                    break
                continue
            if bars == 2 and ": " in line:
                k, v = line.rstrip("\n").split(": ", 1)
                params.setdefault(k.strip(), v.strip())
    return params


def get_test_sequences(task, n_seq=32, seed=1, max_len=175, input_length=50, horizon=25):
    if task == "imdb":
        vocab, train_data, test_data = load_imdb_data(os.path.join(DATA_DIR, "imdb_cache"), 2, max_len)
        gen = torch.Generator().manual_seed(seed)
        torch.randperm(len(train_data), generator=gen)
        idx = torch.randperm(len(test_data), generator=gen)[:n_seq].tolist()
        batch = [test_data[i] for i in idx]
        tokens, _ = collate_batch(batch)
        return tokens, vocab
    if task == "smnist":
        test_set = torchvision.datasets.MNIST(root=DATA_DIR, train=False,
                                              transform=torchvision.transforms.ToTensor(), download=False)
        imgs = torch.stack([test_set[i][0] for i in range(n_seq)], dim=0)
        seq = imgs.reshape(n_seq, 1, 784).permute(2, 0, 1)
        return seq, None
    if task == "mg_h25" or task == "mackey_glass":
        _, _, test_loader, _, _, _ = build_mg_loaders(
            series_length=20000, input_length=input_length, horizon=horizon, batch_size=n_seq,
            val_fraction=0.1, test_fraction=0.1, tau=17.0, delta_t=1.0, beta=0.2, gamma_mg=0.1,
            n=10.0, x0=1.2, seed=seed, remove_top_n_freqs=0, strict_windows=True,
        )
        inputs, _, _, _ = next(iter(test_loader))
        return inputs[:n_seq].permute(1, 0, 2), None
    raise ValueError(task)


def load_checkpoint_spec(spec):
    """Load model and return (slon_core, post_stimulus_zr, post_stimulus_zi, meta)."""
    task = spec["task"]
    ckpt_path = spec["ckpt_path"]
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    if spec["format"] == "prx":
        with open(spec["config_path"]) as f:
            cfg = json.load(f)
        lam = float(cfg["lam"])
        om = float(cfg["omega"])
        alpha = float(cfg["alpha"])
        gr = float(cfg["gamma_real"])
        gi = float(cfg["gamma_imag"])
        h = float(cfg["h"])
        integ = cfg["integrator"]
        K = int(cfg["K"])
        N = int(cfg["num_hidden"])
        seed = int(cfg.get("seed", 1))
        seq_len = int(cfg.get("seq_len", 50))
        horizon = int(cfg.get("horizon", 25))
    else:
        p = parse_legacy_header(spec["log_path"])
        lam = float(p.get("lambda_param", p.get("lambda", 0.0)))
        om = float(p["omega"])
        alpha = float(p["alpha"])
        gr = float(p["gamma_real"])
        gi = float(p["gamma_imag"])
        h = float(p.get("h", 1.0))
        integ = p.get("integrator", "euler")
        K = int(p.get("substeps", 1))
        N = int(p["num_hidden"])
        seed = int(p.get("seed", 1))
        seq_len = int(p.get("max_len", p.get("input_length", 100)))
        horizon = int(p.get("horizon", 25))

    seq, vocab = get_test_sequences(task, n_seq=32, seed=seed, max_len=seq_len, input_length=seq_len, horizon=horizon)

    if task == "imdb":
        vocab_size, embed_dim = state["embedding.weight"].shape
        model = SLONWithEmbedding(
            vocab_size, embed_dim, N, 2, h, alpha, om, 0.01, vocab.word2idx["<pad>"],
            dropout=0.0, lambda_param=lam, gamma_real=gr, gamma_imag=gi,
            dynamics="sl", use_tanh=True, integrator=integ, substeps=K,
        )
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            ret = model(seq, record=True)
        core = model.slon
    else:
        n_out = 10 if task == "smnist" else 1
        model = build_oscillator(
            "sl", 1, N, n_out, h, alpha, om, 0.01,
            lambda_param=lam, gamma_real=gr, gamma_imag=gi,
            use_tanh=True, integrator=integ, substeps=K,
        )
        model.load_state_dict(state)
        model.eval()
        with torch.no_grad():
            ret = model(seq, record=True)
        core = model

    zr0 = ret["rec_z_real"][:, -1, :].clone()
    zi0 = ret["rec_z_imag"][:, -1, :].clone()
    meta = dict(label=spec["label"], task=task, lam=lam, omega=om, N=N,
                trained_integrator=f"{integ}_h{h:g}_K{K}", integ=integ, h=h, K=K)
    return core, zr0, zi0, meta


@torch.no_grad()
def evolve_autonomous(core, zr0, zi0, T_auto=1000, integ="rk4", h=0.05, K=20,
                      zero_wrec=False, zero_bias=False):
    """Evolve u(t) = 0 for T_auto unit-time steps, recording state at every unit time."""
    B, N = zr0.shape
    zr = zr0.detach().cpu().numpy().astype(np.float32, copy=True)
    zi = zi0.detach().cpu().numpy().astype(np.float32, copy=True)

    # Effective constant bias from i2h(0) + gain_rec * h2h.bias
    b_i2h = core.i2h.bias.detach().cpu().numpy() if (core.i2h.bias is not None and not zero_bias) else np.zeros(N, dtype=np.float32)
    b_h2h = core.h2h.bias.detach().cpu().numpy() if (core.h2h.bias is not None and not zero_bias) else np.zeros(N, dtype=np.float32)
    w_h2h = np.zeros_like(core.h2h.weight.detach().cpu().numpy()) if zero_wrec else core.h2h.weight.detach().cpu().numpy()
    w_r_t = np.ascontiguousarray(w_h2h[:, :N].T, dtype=np.float32)
    w_i_t = np.ascontiguousarray(w_h2h[:, N:].T, dtype=np.float32)
    const_b = (b_i2h + core.gain_rec * b_h2h).astype(np.float32)

    lam = np.float32(core.lambda_param)
    om = np.float32(core.omega_param)
    gr = np.float32(core.gamma_real)
    gi = np.float32(core.gamma_imag)
    gain = np.float32(core.gain_rec)
    alpha = np.float32(core.alpha)
    use_tanh = core.use_tanh
    lin = core.linear_dynamics

    def rhs(xr, xi):
        pre = const_b + gain * (xr @ w_r_t + xi @ w_i_t)
        f = alpha * np.tanh(pre) if use_tanh else alpha * pre
        dr = lam * xr - om * xi + f
        di = lam * xi + om * xr
        if not lin:
            r2 = xr * xr + xi * xi
            dr = dr + (gr * xr - gi * xi) * r2
            di = di + (gr * xi + gi * xr) * r2
        return dr, di

    rec_r = np.zeros((B, T_auto, N), dtype=np.float32)
    rec_i = np.zeros((B, T_auto, N), dtype=np.float32)
    h32 = np.float32(h)
    half_h = np.float32(0.5 * h)
    sixth_h = np.float32(h / 6.0)

    for t in range(T_auto):
        if integ == "euler":
            for _ in range(K):
                dr, di = rhs(zr, zi)
                zr = zr + h32 * dr
                zi = zi + h32 * di
        else:
            for _ in range(K):
                k1r, k1i = rhs(zr, zi)
                k2r, k2i = rhs(zr + half_h * k1r, zi + half_h * k1i)
                k3r, k3i = rhs(zr + half_h * k2r, zi + half_h * k2i)
                k4r, k4i = rhs(zr + h32 * k3r, zi + h32 * k3i)
                zr = zr + sixth_h * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
                zi = zi + sixth_h * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)
        rec_r[:, t, :] = zr
        rec_i[:, t, :] = zi

    return rec_r, rec_i


def analyze_trajectory(rec_r, rec_i):
    z = rec_r + 1j * rec_i  # (B, T, N)
    tail = z[:, -200:, :]   # final 200 units
    abs_tail = np.abs(tail)
    mean_abs_z = float(np.mean(abs_tail))
    max_abs_z = float(np.max(abs_tail))

    # Temporal RMS (std over time of complex state, averaged over B, N)
    centered = tail - np.mean(tail, axis=1, keepdims=True)
    temporal_rms = float(np.mean(np.sqrt(np.mean(np.abs(centered) ** 2, axis=1))))

    # Step residual |z(t+1) - z(t)| over final 200 units
    step_res = float(np.mean(np.abs(np.diff(tail, axis=1))))

    # Dominant FFT frequency (angular omega = 2*pi*f) on real part of centered tail
    fft_vals = np.fft.rfft(centered.real, axis=1)
    power = np.mean(np.abs(fft_vals) ** 2, axis=(0, 2))  # avg power spectrum across B, N
    freqs = np.fft.rfftfreq(tail.shape[1], d=1.0)
    if len(power) > 1 and np.sum(power[1:]) > 1e-16:
        peak_idx = int(1 + np.argmax(power[1:]))
        dom_omega = float(2.0 * math.pi * freqs[peak_idx])
        # Check spectral concentration around peak (+/- 2 bins + 2nd/3rd harmonics)
        mask = np.zeros_like(power, dtype=bool)
        for mult in (1, 2, 3):
            c = mult * peak_idx
            if c < len(power):
                mask[max(1, c - 2):min(len(power), c + 3)] = True
        harmonic_frac = float(np.sum(power[mask]) / np.sum(power[1:]))
    else:
        dom_omega = 0.0
        harmonic_frac = 0.0

    if not np.isfinite(mean_abs_z) or max_abs_z > 1e3:
        regime = "diverged"
    elif temporal_rms < 1e-3 and step_res < 1e-3:
        regime = "fixed point"
    elif harmonic_frac >= 0.85:
        regime = "periodic"
    else:
        regime = "complex"

    return {
        "mean_abs_z": round(mean_abs_z, 5),
        "max_abs_z": round(max_abs_z, 5),
        "temporal_rms": round(temporal_rms, 5),
        "step_residual": round(step_res, 5),
        "dominant_omega": round(dom_omega, 5),
        "harmonic_power_frac": round(harmonic_frac, 4),
        "regime": regime,
    }


def collect_specs():
    specs = []
    # 1. Phase 1.2 coupled checkpoints (euler_h1 and rk4_h1)
    coupled_dir = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase1_integrator_benchmark", "coupled")
    for sub in sorted(os.listdir(coupled_dir)):
        if not (sub.endswith("_euler_h1") or sub.endswith("_rk4_h1")):
            continue
        d = os.path.join(coupled_dir, sub)
        ckpt = os.path.join(d, "checkpoint_best.pt")
        cfg = os.path.join(d, "config.json")
        if os.path.isfile(ckpt) and os.path.isfile(cfg):
            with open(cfg) as f:
                c = json.load(f)
            specs.append({
                "label": f"p1_{sub}",
                "task": c["task"],
                "format": "prx",
                "ckpt_path": ckpt,
                "config_path": cfg,
            })

    # 2. Legacy Dec 3 h=1 checkpoints in /scratch/$USER/slon_step_size/models/ (for extra lambdas like imdb 0, 0.1; mg 0.1)
    legacy_root = f"/scratch/{os.environ.get('USER', 'bsai010060')}/slon_step_size/models"
    if os.path.isdir(legacy_root):
        for name, task in (
            ("imdb_lam-0.05", "imdb"), ("imdb_lam0", "imdb"), ("imdb_lam0.1", "imdb"),
            ("mg_h25_lam0.1", "mg_h25"),
        ):
            d = os.path.join(legacy_root, name)
            ckpt = os.path.join(d, "best_model.pt")
            logp = os.path.join(d, "log.txt")
            if os.path.isfile(ckpt) and os.path.isfile(logp):
                specs.append({
                    "label": f"legacy_{name}",
                    "task": task,
                    "format": "legacy",
                    "ckpt_path": ckpt,
                    "log_path": logp,
                })
    return specs


MISMATCH_PANELS = [
    (
        "smnist_lamneg0p10",
        "smnist",
        os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase4_paper_figures", "fig4b_smnist_map", "smnist_lamneg0p10_grneg0p10_s0"),
        r"sMNIST ($\lambda=-0.10$)",
    ),
    (
        "smnist_lampos0p00",
        "smnist",
        os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase1_integrator_benchmark", "coupled", "smnist_lampos0p00_rk4_h1"),
        r"sMNIST ($\lambda=0.00$)",
    ),
    (
        "mg_h25_lamneg0p05",
        "mg_h25",
        os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase1_integrator_benchmark", "coupled", "mg_h25_lamneg0p05_rk4_h1"),
        r"MG $H=25$ ($\lambda=-0.05$)",
    ),
    (
        "imdb_lamneg0p08",
        "imdb",
        os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase1_integrator_benchmark", "coupled", "imdb_lamneg0p08_rk4_h1"),
        r"IMDb ($\lambda=-0.08$)",
    ),
]


def plot_autonomous_traces(traces_for_plot):
    from matplotlib.ticker import MaxNLocator

    rc = paper_rc(**{
        "font.size": 25,
        "axes.titlesize": 26,
        "axes.labelsize": 27,
        "xtick.labelsize": 22,
        "ytick.labelsize": 22,
        "legend.fontsize": 25,
        "figure.titlesize": 30,
    })
    cond_styles = [
        ("full", "Trained network", PALETTE["blue"], "-", 3.0, 0.95),
        ("isolated", r"Isolated node ($W_{\mathrm{rec}}=0,\ b=0$)", PALETTE["gray"], "--", 2.6, 0.85),
        ("rec_only", r"Recurrence only ($b=0$)", PALETTE["red"], ":", 2.8, 0.9),
    ]
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, len(MISMATCH_PANELS), figsize=(18.5, 11.0), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.14, h_pad=0.16, wspace=0.08, hspace=0.12)
        t_axis = np.arange(1000)
        legend_handles = []
        legend_labels = []
        for col, (key, _, _, title) in enumerate(MISMATCH_PANELS):
            ax_amp = axes[0, col]
            ax_pp = axes[1, col]
            for cname, clabel, color, ls, lw, alpha in cond_styles:
                if (key, cname) not in traces_for_plot:
                    continue
                xr, xi, amp = traces_for_plot[(key, cname)]
                h_line, = ax_amp.plot(t_axis, amp, color=color, linestyle=ls, lw=lw, alpha=alpha)
                if col == 0:
                    legend_handles.append(h_line)
                    legend_labels.append(clabel)
                ax_pp.plot(xr[-300:], xi[-300:], color=color, linestyle=ls, lw=2.2, alpha=alpha)
                marker = "o" if cname == "full" else ("x" if cname == "isolated" else "s")
                ax_pp.scatter([xr[-1]], [xi[-1]], color=color, s=90 if cname != "isolated" else 110,
                              marker=marker, zorder=5)

            top_letters = ["(a)", "(b)", "(c)", "(d)"]
            bot_letters = ["(e)", "(f)", "(g)", "(h)"]
            ax_amp.set_title(f"{top_letters[col]} {title}", loc="left", pad=10)
            ax_amp.set_xlabel(r"Time $t$")
            ax_amp.set_ylim(bottom=-0.01)
            ax_amp.set_xticks([0, 500, 1000])
            ax_amp.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if col == 0:
                ax_amp.set_ylabel(r"Mean $|z(t)|$")
                ax_pp.set_ylabel(r"$\mathrm{Im}(z_0)$")
            ax_amp.grid(alpha=0.3)
            ax_pp.set_title(f"{bot_letters[col]} {title}", loc="left", pad=10)
            ax_pp.set_xlabel(r"$\mathrm{Re}(z_0)$")
            ax_pp.xaxis.set_major_locator(MaxNLocator(nbins=3))
            ax_pp.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax_pp.set_aspect("equal", adjustable="datalim")
            ax_pp.grid(alpha=0.3)

        fig.legend(
            legend_handles, legend_labels,
            loc="lower center", bbox_to_anchor=(0.5, -0.09),
            ncol=3, frameon=True, framealpha=0.92, columnspacing=1.6,
        )
        fig.suptitle(r"Autonomous Dynamics ($u(t)=0$, RK4 $h=0.05$): Trained Network vs Isolated Node", y=1.04)
        save_prx_figure(fig, os.path.join(OUT_DIR, "autonomous_traces.png"), FIG_PNG)
    print(f"Saved autonomous_traces.png & {FIG_PNG}", flush=True)


def compute_mismatch_traces(cache_path):
    traces_for_plot = {}
    if os.path.isfile(cache_path):
        d = np.load(cache_path)
        for k in d.files:
            key, cname = k.split("__", 1)
            arr = d[k]
            traces_for_plot[(key, cname)] = (arr[0], arr[1], arr[2])
        return traces_for_plot

    save_dict = {}
    for key, task, rdir, _ in MISMATCH_PANELS:
        spec = {
            "label": key,
            "task": task,
            "format": "prx",
            "ckpt_path": os.path.join(rdir, "checkpoint_best.pt"),
            "config_path": os.path.join(rdir, "config.json"),
        }
        core, zr0, zi0, _ = load_checkpoint_spec(spec)
        # Pick the neuron with largest autonomous amplitude in the full network for a clear phase portrait
        rec_r_full, rec_i_full = evolve_autonomous(core, zr0, zi0, T_auto=1000, integ="rk4", h=0.05, K=20)
        node_idx = int(np.argmax(np.mean(np.sqrt(rec_r_full[0, -200:]**2 + rec_i_full[0, -200:]**2), axis=0)))
        for cname, zw, zb, precomp in (
            ("full", False, False, (rec_r_full, rec_i_full)),
            ("isolated", True, True, None),
            ("rec_only", False, True, None),
        ):
            if precomp is not None:
                rec_r, rec_i = precomp
            else:
                rec_r, rec_i = evolve_autonomous(core, zr0, zi0, T_auto=1000, integ="rk4", h=0.05, K=20,
                                                 zero_wrec=zw, zero_bias=zb)
            triple = (
                rec_r[0, :, node_idx],
                rec_i[0, :, node_idx],
                np.mean(np.sqrt(rec_r**2 + rec_i**2), axis=(0, 2)),
            )
            traces_for_plot[(key, cname)] = triple
            save_dict[f"{key}__{cname}"] = np.stack(triple, axis=0)
    np.savez_compressed(cache_path, **save_dict)
    return traces_for_plot


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plot-only", action="store_true", help="Only regenerate autonomous_traces plot (using cached or mismatch traces)")
    args = p.parse_args()

    torch.set_num_threads(1)
    os.makedirs(OUT_DIR, exist_ok=True)
    cache_path = os.path.join(OUT_DIR, "mismatch_traces_cache.npz")

    if args.plot_only:
        traces_for_plot = compute_mismatch_traces(cache_path)
        plot_autonomous_traces(traces_for_plot)
        return

    specs = collect_specs()
    print(f"Found {len(specs)} checkpoints for Priority 1A autonomous dynamics", flush=True)

    all_rows = []
    traces_for_plot = {}

    for spec in specs:
        core, zr0, zi0, meta = load_checkpoint_spec(spec)
        print(f"=== {meta['label']} ({meta['task']}, lam={meta['lam']:+.2f}, {meta['trained_integrator']}) ===", flush=True)

        conditions = [
            ("trained_int", meta["integ"], meta["h"], meta["K"], False, False, False),
            ("rk4_h005", "rk4", 0.05, 20, False, False, False),
            ("perturbed_rk4", "rk4", 0.05, 20, False, False, True),
            ("isolated_rk4", "rk4", 0.05, 20, True, True, False),
            ("bias_only_rk4", "rk4", 0.05, 20, True, False, False),
            ("rec_only_rk4", "rk4", 0.05, 20, False, True, False),
        ]

        ref_traj = None
        for cname, integ, h, K, zw, zb, pert in conditions:
            if pert:
                gen = torch.Generator().manual_seed(777)
                dr = torch.randn(zr0.shape, generator=gen)
                di = torch.randn(zi0.shape, generator=gen)
                norm = torch.sqrt((dr ** 2 + di ** 2).sum(dim=1, keepdim=True)).clamp(min=1e-12)
                zr_in = zr0 + 1e-3 * dr / norm
                zi_in = zi0 + 1e-3 * di / norm
            else:
                zr_in, zi_in = zr0, zi0

            rec_r, rec_i = evolve_autonomous(core, zr_in, zi_in, T_auto=1000, integ=integ, h=h, K=K,
                                             zero_wrec=zw, zero_bias=zb)
            stats = analyze_trajectory(rec_r, rec_i)
            pert_ratio = None
            if cname == "rk4_h005":
                ref_traj = (rec_r, rec_i)
            elif pert and ref_traj is not None:
                diff = np.sqrt((rec_r[:, -1, :] - ref_traj[0][:, -1, :]) ** 2 + (rec_i[:, -1, :] - ref_traj[1][:, -1, :]) ** 2)
                pert_ratio = float(np.mean(np.linalg.norm(diff, axis=-1)) / 1e-3)

            row = {**meta, "condition": cname, **stats, "pert_final_ratio": round(pert_ratio, 4) if pert_ratio is not None else None}
            all_rows.append(row)
            print(f"  {cname:14s}: |z|={stats['mean_abs_z']:.4f} rms={stats['temporal_rms']:.4f} "
                  f"res={stats['step_residual']:.4f} w_dom={stats['dominant_omega']:.4f} -> {stats['regime']}"
                  + (f" (pert_ratio={pert_ratio:.2e})" if pert_ratio is not None else ""), flush=True)

            if cname in ("trained_int", "rk4_h005") and meta["label"].startswith("p1_smnist_"):
                traces_for_plot[(meta["label"], cname)] = (rec_r[0, :, 0], rec_i[0, :, 0], np.mean(np.sqrt(rec_r**2 + rec_i**2), axis=(0, 2)))

    # Save JSON and CSV
    with open(os.path.join(OUT_DIR, "autonomous_summary.json"), "w") as f:
        json.dump(all_rows, f, indent=2)

    fieldnames = ["label", "task", "lam", "omega", "N", "trained_integrator", "condition",
                  "mean_abs_z", "max_abs_z", "temporal_rms", "step_residual", "dominant_omega",
                  "harmonic_power_frac", "regime", "pert_final_ratio"]
    with open(os.path.join(OUT_DIR, "autonomous_summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)

    # Markdown summary
    md = ["# Priority 1A — Autonomous Dynamics of Trained Networks ($u(t)=0, T_{\\mathrm{auto}}=1000$)\n"]
    md.append("| Checkpoint | Task | $\\lambda$ | Trained Int. | Condition | Mean $|z|$ | Temporal RMS | Step Res. | $\\omega_{\\mathrm{dom}}$ | Regime | Pert. Ratio |")
    md.append("| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for r in all_rows:
        pr = f"{r['pert_final_ratio']:.2e}" if r["pert_final_ratio"] is not None else "-"
        md.append(f"| `{r['label']}` | {r['task']} | `{r['lam']:+.2f}` | `{r['trained_integrator']}` | `{r['condition']}` | "
                  f"{r['mean_abs_z']:.4f} | {r['temporal_rms']:.4f} | {r['step_residual']:.4f} | {r['dominant_omega']:.4f} | **{r['regime']}** | {pr} |")
    with open(os.path.join(OUT_DIR, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    if traces_for_plot:
        np.savez_compressed(cache_path, **{f"{lbl}__{cn}": np.stack(v, axis=0) for (lbl, cn), v in traces_for_plot.items()})
    plot_autonomous_traces(traces_for_plot)
    print(f"Saved Priority 1A deliverables in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
