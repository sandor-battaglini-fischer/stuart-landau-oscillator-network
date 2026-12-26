"""Phase 2 Priority 1A: Autonomous dynamics of trained SL-RNN networks (no retraining).

Protocol (SIMULATION_RUNBOOK.md Priority 1A):
  1. Present 32 test sequences -> capture terminal state z(0).
  2. Set u(t) = 0 (keep W_rec, b, tanh) -> evolve T_auto = 1000 units at BOTH:
       - trained integrator (e.g. euler_h1 or rk4_h1)
       - continuous-time reference: RK4 at h = 0.05 (K = 20)
  3. Repeat for:
       - full (W_rec, b)
       - perturbed (||delta z|| = 1e-3 at start of autonomous evolution)
       - isolated (W_rec = 0, b = 0)
       - bias_only (W_rec = 0, keep b)
       - rec_only (b = 0, keep W_rec)
  4. Record mean |z|, temporal RMS (final 200 units), step residual, dominant FFT frequency,
     perturbation growth, and regime label ('fixed point' / 'periodic' / 'complex').
"""
import copy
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

from analysis.step_size.trained_jacobian import num as hdr_num, read_header
from training.train_imdb import SLONWithEmbedding, collate_batch, load_imdb_data
from training.train_mackey_glass import build_dataloaders as build_mg_loaders
from utils.model_factory import build_oscillator

OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision", "task1_autonomous")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def load_checkpoint_and_inputs(entry, n_seq=32):
    """Load either a legacy (log.txt + best_model.pt) or prx_revision (config.json + checkpoint_best.pt) run."""
    run_dir = entry["dir"]
    task = entry["task"]
    cfg_path = os.path.join(run_dir, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path) as f:
            c = json.load(f)
        state = torch.load(os.path.join(run_dir, "checkpoint_best.pt"), map_location="cpu", weights_only=True)
        num_hidden = int(c["num_hidden"])
        h = float(c["h"])
        integ = c.get("integrator", "euler")
        K = int(c.get("K", 1))
        alpha = float(c["alpha"])
        omega = float(c["omega"])
        lam = float(c["lam"])
        gr = float(c["gamma_real"])
        gi = float(c["gamma_imag"])
        seed = int(c.get("seed", 1))
        max_len = int(c.get("seq_len", 175))
        input_len = int(c.get("seq_len", 50))
        horizon = int(c.get("horizon", 25))
    else:
        p = read_header(run_dir)
        state = torch.load(os.path.join(run_dir, "best_model.pt"), map_location="cpu", weights_only=True)
        num_hidden = int(hdr_num(p, "num_hidden"))
        h = float(hdr_num(p, "h", default=1.0))
        integ = p.get("integrator", "euler")
        K = int(hdr_num(p, "substeps", default=1))
        alpha = float(hdr_num(p, "alpha"))
        omega = float(hdr_num(p, "omega"))
        lam = float(hdr_num(p, "lambda_param", "lambda"))
        gr = float(hdr_num(p, "gamma_real"))
        gi = float(hdr_num(p, "gamma_imag"))
        seed = int(hdr_num(p, "seed", default=1))
        max_len = int(hdr_num(p, "max_len", default=175))
        input_len = int(hdr_num(p, "input_length", default=100))
        horizon = int(hdr_num(p, "horizon", default=25))

    if task == "imdb":
        vocab, train_data, test_data = load_imdb_data(os.path.join(DATA_DIR, "imdb_cache"), 2, max_len)
        gen = torch.Generator().manual_seed(seed)
        torch.randperm(len(train_data), generator=gen)
        test_data = [test_data[i] for i in torch.randperm(len(test_data), generator=gen).tolist()]
        vocab_size, embed_dim = state["embedding.weight"].shape
        model = SLONWithEmbedding(
            vocab_size, embed_dim, num_hidden, 2, h, alpha, omega, 0.01, vocab.word2idx["<pad>"],
            lambda_param=lam, gamma_real=gr, gamma_imag=gi, dynamics="sl", use_tanh=True,
            integrator=integ, substeps=K,
        )
        model.load_state_dict(state)
        model.eval()
        loader = DataLoader(test_data[:n_seq], batch_size=n_seq, shuffle=False, collate_fn=collate_batch)
        token_ids, _ = next(iter(loader))
        with torch.no_grad():
            seq = (model.embedding(token_ids) / math.sqrt(embed_dim) * 3.0).permute(1, 0, 2)
        return model.slon, seq, dict(task=task, label=entry["label"], lam=lam, omega=omega, h=h, integrator=integ, K=K, num_hidden=num_hidden)

    if task == "smnist":
        test_set = torchvision.datasets.MNIST(root=DATA_DIR, train=False, transform=torchvision.transforms.ToTensor(), download=False)
        loader = DataLoader(test_set, batch_size=n_seq, shuffle=False)
        images, _ = next(iter(loader))
        seq = images.reshape(-1, 1, 784).permute(2, 0, 1)
        core = build_oscillator(
            "sl", 1, num_hidden, 10, h, alpha, omega, 0.01,
            lambda_param=lam, gamma_real=gr, gamma_imag=gi, use_tanh=True, integrator=integ, substeps=K,
        )
        core.load_state_dict(state)
        core.eval()
        return core, seq, dict(task=task, label=entry["label"], lam=lam, omega=omega, h=h, integrator=integ, K=K, num_hidden=num_hidden)

    if task.startswith("mg"):
        _, _, test_loader, _, _, _ = build_mg_loaders(
            series_length=20000, input_length=input_len, horizon=horizon, batch_size=n_seq,
            val_fraction=0.1, test_fraction=0.1, tau=17.0, delta_t=1.0, beta=0.2, gamma_mg=0.1,
            n=10.0, x0=1.2, seed=seed, remove_top_n_freqs=0, strict_windows=True,
        )
        inputs, _, _, _ = next(iter(test_loader))
        seq = inputs.permute(1, 0, 2)
        core = build_oscillator(
            "sl", 1, num_hidden, 1, h, alpha, omega, 0.01,
            lambda_param=lam, gamma_real=gr, gamma_imag=gi, use_tanh=True, integrator=integ, substeps=K,
        )
        core.load_state_dict(state)
        core.eval()
        return core, seq, dict(task=task, label=entry["label"], lam=lam, omega=omega, h=h, integrator=integ, K=K, num_hidden=num_hidden)

    raise ValueError(task)


@torch.no_grad()
def evolve_autonomous(core, z_r0, z_i0, T_auto, integrator, h, K, mode="full"):
    """Evolve autonomous SLON with u(t)=0 for T_auto unit-time steps."""
    m = copy.deepcopy(core)
    m.integrator = integrator
    m.h = h
    m.substeps = K
    if mode == "isolated":
        m.h2h.weight.zero_()
        m.h2h.bias.zero_()
        m.i2h.bias.zero_()
    elif mode == "bias_only":
        m.h2h.weight.zero_()
    elif mode == "rec_only":
        m.h2h.bias.zero_()
        m.i2h.bias.zero_()

    B, N = z_r0.shape
    u0 = torch.zeros(B, m.num_input, dtype=z_r0.dtype)
    zr, zi = z_r0.clone(), z_i0.clone()
    traj_r = torch.zeros(T_auto, B, N, dtype=z_r0.dtype)
    traj_i = torch.zeros(T_auto, B, N, dtype=z_r0.dtype)
    for t in range(T_auto):
        zr, zi = m.dynamics_step(zr, zi, u0)
        traj_r[t] = zr
        traj_i[t] = zi
        if not torch.isfinite(zr).all() or zr.abs().max() > 1e4:
            traj_r[t + 1:] = float("nan")
            traj_i[t + 1:] = float("nan")
            break
    return traj_r.numpy(), traj_i.numpy()


def analyze_trajectory(tr_r, tr_i, tail=200):
    """Compute summary metrics and regime label on the final `tail` unit-time steps."""
    if not np.isfinite(tr_r[-tail:]).all():
        return dict(mean_abs_z=float("nan"), temporal_rms=float("nan"), step_residual=float("nan"),
                    dom_freq_rad=float("nan"), spectral_purity=float("nan"), regime="diverged")
    zr = tr_r[-tail:]  # (tail, B, N)
    zi = tr_i[-tail:]
    z_abs = np.sqrt(zr * zr + zi * zi)
    mean_abs_z = float(np.mean(z_abs))

    # Temporal RMS around time mean per (seq, node)
    zr_c = zr - np.mean(zr, axis=0, keepdims=True)
    zi_c = zi - np.mean(zi, axis=0, keepdims=True)
    temporal_rms = float(np.sqrt(np.mean(zr_c * zr_c + zi_c * zi_c)))

    # Step residual ||z(t+1) - z(t)|| / sqrt(N)
    dr = np.diff(zr, axis=0)
    di = np.diff(zi, axis=0)
    step_res = float(np.mean(np.sqrt(np.mean(dr * dr + di * di, axis=-1))))

    # Dominant FFT frequency (rad/unit time) on complex z centered
    z_c = zr_c + 1j * zi_c
    fft_pow = np.mean(np.abs(np.fft.fft(z_c, axis=0)) ** 2, axis=(1, 2))
    freqs = 2.0 * np.pi * np.fft.fftfreq(tail, d=1.0)
    pos = freqs > 0
    pow_pos = fft_pow[pos]
    freqs_pos = freqs[pos]
    tot_pow = float(np.sum(pow_pos))
    if tot_pow > 1e-12:
        k_max = int(np.argmax(pow_pos))
        dom_freq = float(freqs_pos[k_max])
        # Concentration of power within +/-1 bin of peak + harmonics
        lo = max(0, k_max - 1)
        hi = min(len(pow_pos), k_max + 2)
        purity = float(np.sum(pow_pos[lo:hi]) / tot_pow)
    else:
        dom_freq, purity = 0.0, 1.0

    # Regime classification
    if temporal_rms < 1e-3 and step_res < 1e-3:
        regime = "fixed point"
    elif purity >= 0.70:
        regime = "periodic"
    else:
        regime = "complex"

    return dict(
        mean_abs_z=round(mean_abs_z, 5),
        temporal_rms=round(temporal_rms, 5),
        step_residual=round(step_res, 5),
        dom_freq_rad=round(dom_freq, 5),
        spectral_purity=round(purity, 4),
        regime=regime,
    )


def discover_checkpoints():
    entries = []
    # Existing h=1 checkpoints from /scratch/bsai010060/slon_step_size/models
    base_h1 = "/scratch/bsai010060/slon_step_size/models"
    for name, task in [
        ("imdb_lam-0.05", "imdb"), ("imdb_lam0", "imdb"), ("imdb_lam0.1", "imdb"),
        ("mg_h25_lam-0.05", "mg_h25"), ("mg_h25_lam0", "mg_h25"), ("mg_h25_lam0.1", "mg_h25"),
        ("smnist_lam-0.05", "smnist"), ("smnist_lam0", "smnist"), ("smnist_lam0.1", "smnist"),
    ]:
        d = os.path.join(base_h1, name)
        if os.path.isfile(os.path.join(d, "best_model.pt")):
            entries.append({"label": f"h1_{name}", "task": task, "dir": d})

    # Phase 1.2 rk4_h1 + euler_h1 (imdb lam=-0.08) checkpoints
    base_p1 = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase1_integrator_benchmark", "coupled")
    for name, task in [
        ("imdb_lamneg0p08_euler_h1", "imdb"),
        ("imdb_lamneg0p08_rk4_h1", "imdb"),
        ("mg_h25_lamneg0p05_rk4_h1", "mg_h25"),
        ("mg_h25_lampos0p00_rk4_h1", "mg_h25"),
        ("smnist_lamneg0p05_rk4_h1", "smnist"),
        ("smnist_lampos0p00_rk4_h1", "smnist"),
        ("smnist_lampos0p10_rk4_h1", "smnist"),
    ]:
        d = os.path.join(base_p1, name)
        if os.path.isfile(os.path.join(d, "checkpoint_best.pt")):
            entries.append({"label": name, "task": task, "dir": d})
    return entries


def plot_traces(plot_data, out_pdf):
    if not plot_data:
        return
    n = len(plot_data)
    fig, axes = plt.subplots(n, 2, figsize=(11.5, 2.5 * n), constrained_layout=True)
    if n == 1:
        axes = axes[None, :]
    for row_idx, item in enumerate(plot_data):
        ax_amp, ax_pp = axes[row_idx]
        t = np.arange(len(item["amp_trained"]))
        ax_amp.plot(t, item["amp_trained"], lw=1.1, label=f"trained ({item['trained_label']})")
        ax_amp.plot(t, item["amp_rk4ref"], lw=1.1, ls="--", label="RK4 h=0.05 ref")
        ax_amp.plot(t, item["amp_iso"], lw=0.9, ls=":", color="gray", label="isolated (W=0,b=0)")
        ax_amp.set_title(f"{item['title']} — mean |z(t)|", fontsize=9.5)
        ax_amp.set_xlabel("Autonomous time $t$")
        ax_amp.set_ylabel("Mean $|z|$")
        ax_amp.grid(alpha=0.25)
        if row_idx == 0:
            ax_amp.legend(fontsize=7.5)

        ax_pp.plot(item["pp_r"], item["pp_i"], lw=0.8, color="#1b9e77", label="RK4 h=0.05 (node 0, tail 200)")
        ax_pp.scatter([item["pp_r"][-1]], [item["pp_i"][-1]], s=20, color="red", zorder=5)
        ax_pp.set_title(f"Phase plane (tail 200): {item['regime_ref']}", fontsize=9.5)
        ax_pp.set_xlabel("Re $z_0$")
        ax_pp.set_ylabel("Im $z_0$")
        ax_pp.axis("equal")
        ax_pp.grid(alpha=0.25)

    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def main():
    torch.set_num_threads(1)
    os.makedirs(OUT_DIR, exist_ok=True)
    entries = discover_checkpoints()
    print(f"Found {len(entries)} checkpoints for Priority 1A autonomous dynamics.", flush=True)

    results = []
    plot_data = []
    T_auto = 1000

    for entry in entries:
        core, seq, meta = load_checkpoint_and_inputs(entry, n_seq=32)
        with torch.no_grad():
            ret = core(seq, record=True)
            z_r0 = ret["rec_z_real"][:, -1, :]  # (32, N)
            z_i0 = ret["rec_z_imag"][:, -1, :]

        # Perturbation ||delta z|| = 1e-3 per sequence
        gen = torch.Generator().manual_seed(123)
        dr = torch.randn(z_r0.shape, generator=gen)
        di = torch.randn(z_i0.shape, generator=gen)
        norm = torch.sqrt((dr * dr + di * di).sum(dim=1, keepdim=True)).clamp(min=1e-8)
        z_r0_p = z_r0 + 1e-3 * dr / norm
        z_i0_p = z_i0 + 1e-3 * di / norm

        row = dict(meta)
        # 1. Trained integrator
        tr_r, tr_i = evolve_autonomous(core, z_r0, z_i0, T_auto, meta["integrator"], meta["h"], meta["K"], mode="full")
        row["trained_full"] = analyze_trajectory(tr_r, tr_i)

        # 2. Continuous-time reference: RK4 h=0.05 (K=20)
        ref_r, ref_i = evolve_autonomous(core, z_r0, z_i0, T_auto, "rk4", 0.05, 20, mode="full")
        row["rk4_ref_full"] = analyze_trajectory(ref_r, ref_i)

        # 3. Perturbed at RK4 h=0.05
        ref_rp, ref_ip = evolve_autonomous(core, z_r0_p, z_i0_p, T_auto, "rk4", 0.05, 20, mode="full")
        if np.isfinite(ref_r[-1]).all() and np.isfinite(ref_rp[-1]).all():
            dz_end = np.sqrt(np.sum((ref_rp[-1] - ref_r[-1]) ** 2 + (ref_ip[-1] - ref_i[-1]) ** 2, axis=-1))
            row["perturb_ratio_end"] = round(float(np.mean(dz_end) / 1e-3), 4)
        else:
            row["perturb_ratio_end"] = None

        # 4. Controls at RK4 h=0.05: isolated, bias_only, rec_only
        iso_r, iso_i = evolve_autonomous(core, z_r0, z_i0, T_auto, "rk4", 0.05, 20, mode="isolated")
        bias_r, bias_i = evolve_autonomous(core, z_r0, z_i0, T_auto, "rk4", 0.05, 20, mode="bias_only")
        rec_r, rec_i = evolve_autonomous(core, z_r0, z_i0, T_auto, "rk4", 0.05, 20, mode="rec_only")
        row["rk4_ref_isolated"] = analyze_trajectory(iso_r, iso_i)
        row["rk4_ref_bias_only"] = analyze_trajectory(bias_r, bias_i)
        row["rk4_ref_rec_only"] = analyze_trajectory(rec_r, rec_i)

        results.append(row)
        print(f"[{meta['label']:28s}] trained={row['trained_full']['regime']:11s} (|z|={row['trained_full']['mean_abs_z']:.3f}, rms={row['trained_full']['temporal_rms']:.3f}) | "
              f"RK4-ref={row['rk4_ref_full']['regime']:11s} (|z|={row['rk4_ref_full']['mean_abs_z']:.3f}, rms={row['rk4_ref_full']['temporal_rms']:.3f}) | "
              f"iso={row['rk4_ref_isolated']['regime']} bias={row['rk4_ref_bias_only']['regime']} rec={row['rk4_ref_rec_only']['regime']}", flush=True)

        # Keep representative traces for the PDF (all rk4_h1 + smnist h=1)
        if "rk4_h1" in meta["label"] or meta["label"] in ("h1_smnist_lam-0.05", "h1_smnist_lam0", "h1_smnist_lam0.1"):
            plot_data.append({
                "title": f"{meta['label']} ($\\lambda={meta['lam']:+.2f}$)",
                "trained_label": f"{meta['integrator']} h={meta['h']}",
                "amp_trained": np.mean(np.sqrt(tr_r ** 2 + tr_i ** 2), axis=(1, 2)),
                "amp_rk4ref": np.mean(np.sqrt(ref_r ** 2 + ref_i ** 2), axis=(1, 2)),
                "amp_iso": np.mean(np.sqrt(iso_r ** 2 + iso_i ** 2), axis=(1, 2)),
                "pp_r": ref_r[-200:, 0, 0],
                "pp_i": ref_i[-200:, 0, 0],
                "regime_ref": row["rk4_ref_full"]["regime"],
            })

    with open(os.path.join(OUT_DIR, "autonomous_summary.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Write Markdown summary
    md = ["# Priority 1A — Autonomous Dynamics of Trained SL-RNNs\n"]
    md.append("Protocol: 32 test sequences → set $u(t) = 0$ → evolve $T_{\\mathrm{auto}} = 1000$ unit-time steps.\n")
    md.append("| Model | Task | $\\lambda$ | Trained Integrator Regime ($\\overline{|z|}$, RMS, $\\omega_{\\mathrm{dom}}$) | RK4-$h=0.05$ Full Regime ($\\overline{|z|}$, RMS, $\\omega_{\\mathrm{dom}}$) | $\\|\\delta z(T)\\|/10^{-3}$ | Isolated | Bias-only | Rec-only |")
    md.append("| :--- | :--- | :---: | :--- | :--- | :---: | :--- | :--- | :--- |")
    for r in results:
        tf = r["trained_full"]
        rf = r["rk4_ref_full"]
        md.append(
            f"| `{r['label']}` | {r['task']} | `{r['lam']:+.2f}` | "
            f"{tf['regime']} ({tf['mean_abs_z']:.3f}, {tf['temporal_rms']:.3f}, {tf['dom_freq_rad']:.3f}) | "
            f"{rf['regime']} ({rf['mean_abs_z']:.3f}, {rf['temporal_rms']:.3f}, {rf['dom_freq_rad']:.3f}) | "
            f"{r['perturb_ratio_end']} | {r['rk4_ref_isolated']['regime']} | "
            f"{r['rk4_ref_bias_only']['regime']} | {r['rk4_ref_rec_only']['regime']} |"
        )
    with open(os.path.join(OUT_DIR, "autonomous_summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    plot_traces(plot_data, os.path.join(OUT_DIR, "autonomous_dynamics.pdf"))
    print("Priority 1A complete.")


if __name__ == "__main__":
    main()
