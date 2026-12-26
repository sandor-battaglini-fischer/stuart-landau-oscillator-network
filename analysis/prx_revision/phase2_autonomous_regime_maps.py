"""2D Autonomous Node-vs-Network Agreement Maps across all 4 Phase 4 tasks.

For every (lambda, gamma_real) cell in Fig. 4 (IMDb, sMNIST, MG H=1, MG H=25),
drives each saved rk4_h1 checkpoint with representative test sequences, sets u(t)=0,
and evolves for T_auto=600 under RK4 (h=0.5, K=2) for both the full trained network
and isolated nodes (W_rec=0, b=0) from the same initial state.
"""
import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import paper_rc, pct_str, save_prx_figure, thesis_blue, thesis_red
from experiments.grid_search.lga_heatmaps import _draw_zero_parameter_lines, _param_grid_edges
from training.train_imdb import SLONWithEmbedding, collate_batch, load_imdb_data
from training.train_mackey_glass import build_dataloaders as build_mg_loaders
from utils.model_factory import build_oscillator

P4_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase4_paper_figures")
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision", "task1_autonomous")
FIG_PNG = os.path.join(PROJECT_ROOT, "results", "prx_revision", "figures_png", "10_autonomous_regime_maps.png")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")

TASKS = [
    ("imdb", "fig4a_imdb_map", "(a) IMDb"),
    ("smnist", "fig4b_smnist_map", "(b) sMNIST"),
    ("mg_h1", "fig4c_mg_h1_map", r"(c) Mackey-Glass $H=1$"),
    ("mg_h25", "fig4d_mg_h25_map", r"(d) Mackey-Glass $H=25$"),
]

OSC_THRESH = 0.05  # Temporal RMS threshold separating stationary FP vs sustained LC


def load_test_batch(task_key, n_seq=8):
    if task_key == "smnist":
        ds = torchvision.datasets.MNIST(
            root=DATA_DIR, train=False, transform=torchvision.transforms.ToTensor(), download=False,
        )
        imgs = torch.stack([ds[i][0] for i in range(n_seq)], dim=0)
        return imgs.view(n_seq, 784, 1).permute(1, 0, 2).contiguous(), None
    if task_key in ("mg_h1", "mg_h25"):
        horizon = 1 if task_key == "mg_h1" else 25
        _, _, test_loader, _, _, _ = build_mg_loaders(
            series_length=20000, input_length=50, horizon=horizon, batch_size=max(n_seq, 32),
            val_fraction=0.1, test_fraction=0.1, tau=17.0, delta_t=1.0,
            beta=0.2, gamma_mg=0.1, n=10.0, x0=1.2, seed=0, remove_top_n_freqs=0, strict_windows=True,
        )
        inp, _, _, _ = next(iter(test_loader))
        return inp[:n_seq].permute(1, 0, 2).contiguous(), None
    if task_key == "imdb":
        vocab, train_data, test_data = load_imdb_data(os.path.join(DATA_DIR, "imdb_cache"), 2, 175)
        gen = torch.Generator().manual_seed(1)
        torch.randperm(len(train_data), generator=gen)
        idx = torch.randperm(len(test_data), generator=gen)[:n_seq].tolist()
        tokens, _ = collate_batch([test_data[i] for i in idx])
        return tokens, vocab
    raise ValueError(task_key)


def evolve_rk4_np(zr0, zi0, lam, om, gr, gi, alpha, gain, w_r_t, w_i_t, const_b,
                  T_auto=600, h=0.5, K=2, isolated=False):
    B, N = zr0.shape
    zr = zr0.astype(np.float32, copy=True)
    zi = zi0.astype(np.float32, copy=True)
    lam = np.float32(lam)
    om = np.float32(om)
    gr = np.float32(gr)
    gi = np.float32(gi)
    alpha = np.float32(alpha)
    gain = np.float32(gain)
    h32 = np.float32(h)
    half_h = np.float32(0.5 * h)
    sixth_h = np.float32(h / 6.0)

    tail_len = 200
    tail_start = T_auto - tail_len
    rec_r = np.empty((B, tail_len, N), dtype=np.float32)
    rec_i = np.empty((B, tail_len, N), dtype=np.float32)

    if isolated:
        def rhs(xr, xi):
            r2 = xr * xr + xi * xi
            dr = lam * xr - om * xi + (gr * xr - gi * xi) * r2
            di = lam * xi + om * xr + (gr * xi + gi * xr) * r2
            return dr, di
    else:
        def rhs(xr, xi):
            pre = const_b + gain * (xr @ w_r_t + xi @ w_i_t)
            f = alpha * np.tanh(pre)
            r2 = xr * xr + xi * xi
            dr = lam * xr - om * xi + f + (gr * xr - gi * xi) * r2
            di = lam * xi + om * xr + (gr * xi + gi * xr) * r2
            return dr, di

    for t in range(T_auto):
        for _ in range(K):
            k1r, k1i = rhs(zr, zi)
            k2r, k2i = rhs(zr + half_h * k1r, zi + half_h * k1i)
            k3r, k3i = rhs(zr + half_h * k2r, zi + half_h * k2i)
            k4r, k4i = rhs(zr + h32 * k3r, zi + h32 * k3i)
            zr = zr + sixth_h * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)
            zi = zi + sixth_h * (k1i + 2.0 * k2i + 2.0 * k3i + k4i)
        if not (np.all(np.isfinite(zr)) and np.all(np.isfinite(zi))) or np.max(np.abs(zr)) > 50.0:
            return np.nan, np.nan
        if t >= tail_start:
            rec_r[:, t - tail_start, :] = zr
            rec_i[:, t - tail_start, :] = zi

    z = rec_r + 1j * rec_i
    mean_abs = float(np.mean(np.abs(z)))
    centered = z - np.mean(z, axis=1, keepdims=True)
    rms = float(np.mean(np.sqrt(np.mean(np.abs(centered) ** 2, axis=1))))
    return mean_abs, rms


@torch.no_grad()
def evaluate_task(task_key, subdir):
    base_dir = os.path.join(P4_ROOT, subdir)
    summary_paths = sorted(glob.glob(os.path.join(base_dir, "*", "run_summary.json")))
    if not summary_paths:
        return None
    summaries = [json.load(open(p)) for p in summary_paths]
    lams = sorted({round(float(r["lam"]), 2) for r in summaries})
    grs = sorted({round(float(r["gamma_real"]), 2) for r in summaries})

    seq, vocab = load_test_batch(task_key, n_seq=8)
    print(f"[{task_key}] Evaluating {len(summaries)} runs ({len(grs)}x{len(lams)} grid)...", flush=True)

    cell_net_abs = defaultdict(list)
    cell_net_rms = defaultdict(list)
    cell_iso_abs = defaultdict(list)
    cell_iso_rms = defaultdict(list)
    cell_div = defaultdict(int)
    cell_tot = defaultdict(int)

    for r in summaries:
        i = grs.index(round(float(r["gamma_real"]), 2))
        j = lams.index(round(float(r["lam"]), 2))
        cell_tot[(i, j)] += 1
        rdir = r["out_dir"]
        ckpt_path = os.path.join(rdir, "checkpoint_best.pt")
        cfg_path = os.path.join(rdir, "config.json")
        if r.get("status") != "ok" or not os.path.isfile(ckpt_path) or not os.path.isfile(cfg_path):
            cell_div[(i, j)] += 1
            continue

        cfg = json.load(open(cfg_path))
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        N = int(cfg["num_hidden"])
        lam = float(cfg["lam"])
        om = float(cfg["omega"])
        gr = float(cfg["gamma_real"])
        gi = float(cfg.get("gamma_imag", 0.0))
        alpha = float(cfg["alpha"])

        if task_key == "imdb":
            vocab_size, embed_dim = state["embedding.weight"].shape
            model = SLONWithEmbedding(
                vocab_size, embed_dim, N, 2, 1.0, alpha, om, 0.01, vocab.word2idx["<pad>"],
                dropout=0.0, lambda_param=lam, gamma_real=gr, gamma_imag=gi,
                dynamics="sl", use_tanh=True, integrator="rk4", substeps=1,
            )
            model.load_state_dict(state)
            model.eval()
            ret = model(seq, record=True)
            core = model.slon
        else:
            n_out = 10 if task_key == "smnist" else 1
            model = build_oscillator(
                "sl", 1, N, n_out, 1.0, alpha, om, 0.01,
                lambda_param=lam, gamma_real=gr, gamma_imag=gi,
                use_tanh=True, integrator="rk4", substeps=1,
            )
            model.load_state_dict(state)
            model.eval()
            ret = model(seq, record=True)
            core = model

        zr0 = ret["rec_z_real"][:, -1, :].cpu().numpy()
        zi0 = ret["rec_z_imag"][:, -1, :].cpu().numpy()

        b_i2h = core.i2h.bias.detach().cpu().numpy() if core.i2h.bias is not None else np.zeros(N, dtype=np.float32)
        b_h2h = core.h2h.bias.detach().cpu().numpy() if core.h2h.bias is not None else np.zeros(N, dtype=np.float32)
        w_h2h = core.h2h.weight.detach().cpu().numpy()
        w_r_t = np.ascontiguousarray(w_h2h[:, :N].T, dtype=np.float32)
        w_i_t = np.ascontiguousarray(w_h2h[:, N:].T, dtype=np.float32)
        const_b = (b_i2h + core.gain_rec * b_h2h).astype(np.float32)

        net_abs, net_rms = evolve_rk4_np(
            zr0, zi0, lam, om, gr, gi, alpha, core.gain_rec, w_r_t, w_i_t, const_b, isolated=False,
        )
        iso_abs, iso_rms = evolve_rk4_np(
            zr0, zi0, lam, om, gr, gi, alpha, core.gain_rec, w_r_t, w_i_t, const_b, isolated=True,
        )
        if not (np.isfinite(net_abs) and np.isfinite(net_rms)):
            cell_div[(i, j)] += 1
            continue
        if not (np.isfinite(iso_abs) and np.isfinite(iso_rms)):
            # Isolated node diverges (e.g. lam > 0, gr >= 0) while network stayed bounded via tanh
            iso_abs, iso_rms = np.nan, np.nan
        cell_net_abs[(i, j)].append(net_abs)
        cell_net_rms[(i, j)].append(net_rms)
        if np.isfinite(iso_abs):
            cell_iso_abs[(i, j)].append(iso_abs)
            cell_iso_rms[(i, j)].append(iso_rms)

    shape = (len(grs), len(lams))
    net_abs_g = np.full(shape, np.nan)
    net_rms_g = np.full(shape, np.nan)
    iso_abs_g = np.full(shape, np.nan)
    iso_rms_g = np.full(shape, np.nan)
    diverged_g = np.zeros(shape, dtype=bool)

    for i in range(len(grs)):
        for j in range(len(lams)):
            if cell_net_abs[(i, j)]:
                net_abs_g[i, j] = float(np.mean(cell_net_abs[(i, j)]))
                net_rms_g[i, j] = float(np.mean(cell_net_rms[(i, j)]))
                if cell_iso_abs[(i, j)]:
                    iso_abs_g[i, j] = float(np.mean(cell_iso_abs[(i, j)]))
                    iso_rms_g[i, j] = float(np.mean(cell_iso_rms[(i, j)]))
            elif cell_div[(i, j)] > 0:
                diverged_g[i, j] = True

    return {
        "lams": np.array(lams),
        "grs": np.array(grs),
        "net_abs": net_abs_g,
        "net_rms": net_rms_g,
        "iso_abs": iso_abs_g,
        "iso_rms": iso_rms_g,
        "diverged": diverged_g,
    }


def plot_maps(results):
    rc = paper_rc(**{
        "font.size": 24,
        "axes.titlesize": 25,
        "axes.labelsize": 26,
        "xtick.labelsize": 22,
        "ytick.labelsize": 22,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
    })
    pct = pct_str()

    # Diverging colormap: thesis_blue (net < iso) -- white (exact match) -- thesis_red (net > iso)
    div_cmap = mcolors.LinearSegmentedColormap.from_list(
        "node_net_div", [thesis_blue, (0.97, 0.97, 0.97), thesis_red], N=256,
    )
    div_cmap.set_bad((0.0, 0.0, 0.0, 1.0))  # Diverged = black (matching Fig. 4)

    # Sequential colormap: white (exact match) -- warm amber -- thesis_red (large amplitude deviation)
    seq_cmap = mcolors.LinearSegmentedColormap.from_list(
        "node_net_amp", [(0.97, 0.97, 0.97), (0.90, 0.62, 0.25), thesis_red], N=256,
    )
    seq_cmap.set_bad((0.0, 0.0, 0.0, 1.0))

    task_names = [
        ("imdb", "IMDb"),
        ("smnist", "sMNIST"),
        ("mg_h1", r"MG $H=1$"),
        ("mg_h25", r"MG $H=25$"),
    ]
    top_letters = ["(a)", "(b)", "(c)", "(d)"]
    bot_letters = ["(e)", "(f)", "(g)", "(h)"]

    md = ["# Autonomous Node-vs-Network Agreement Across Full 2D $(\\lambda, \\gamma_{\\mathrm{real}})$ Maps (`rk4_h1`)\n"]
    md.append("| Task | Valid Cells | Qualitative Regime Match | Recurrence-Driven LC (Node FP $\\to$ Net LC) | Coupled-Damped FP (Node LC $\\to$ Net FP) | Mean $|\\Delta\\mathrm{RMS}|$ | Mean $|\\Delta|z||$ |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 4, figsize=(19.0, 11.2), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.12, h_pad=0.18, wspace=0.06, hspace=0.12)

        im_top = None
        im_bot = None
        for col, (tkey, tname) in enumerate(task_names):
            d = results[tkey]
            lams = d["lams"]
            grs = d["grs"]
            x_edges = _param_grid_edges(lams)
            y_edges = _param_grid_edges(grs)

            net_rms = d["net_rms"]
            iso_rms = d["iso_rms"]
            net_abs = d["net_abs"]
            iso_abs = d["iso_abs"]
            valid = np.isfinite(net_rms) & np.isfinite(iso_rms)

            delta_rms = np.where(valid, net_rms - iso_rms, np.nan)
            delta_abs = np.where(valid, np.abs(net_abs - iso_abs), np.nan)

            # Qualitative regime classification on valid cells
            iso_osc = valid & (iso_rms > OSC_THRESH)
            net_osc = valid & (net_rms > OSC_THRESH)
            rec_driven_lc = valid & (~iso_osc) & net_osc   # Node FP -> Net LC
            damped_fp = valid & iso_osc & (~net_osc)       # Node LC -> Net FP
            agree = valid & (iso_osc == net_osc)

            n_val = int(valid.sum())
            n_agr = int(agree.sum())
            n_rec_lc = int(rec_driven_lc.sum())
            n_dmp_fp = int(damped_fp.sum())
            agr_pct = 100.0 * n_agr / max(1, n_val)
            md.append(
                f"| {top_letters[col]} {tname} | {n_val} | **{n_agr}/{n_val} ({agr_pct:.1f}%)** | {n_rec_lc} | {n_dmp_fp} | "
                f"{np.nanmean(np.abs(delta_rms)):.3f} | {np.nanmean(delta_abs):.3f} |"
            )

            # Row 0: Oscillation mismatch Delta RMS
            ax0 = axes[0, col]
            im_top = ax0.pcolormesh(
                x_edges, y_edges, np.ma.masked_invalid(delta_rms),
                cmap=div_cmap, vmin=-0.5, vmax=0.5, shading="flat",
            )
            _draw_zero_parameter_lines(ax0, lams, grs, color="black", linewidth=1.3)
            for i in range(len(grs)):
                for j in range(len(lams)):
                    if rec_driven_lc[i, j]:
                        rect = mpatches.Rectangle(
                            (x_edges[j], y_edges[i]),
                            x_edges[j + 1] - x_edges[j],
                            y_edges[i + 1] - y_edges[i],
                            facecolor="none", edgecolor="black", hatch="///", linewidth=0.7,
                        )
                        ax0.add_patch(rect)
                    elif damped_fp[i, j]:
                        rect = mpatches.Rectangle(
                            (x_edges[j], y_edges[i]),
                            x_edges[j + 1] - x_edges[j],
                            y_edges[i + 1] - y_edges[i],
                            facecolor="none", edgecolor="white", hatch="\\\\\\", linewidth=0.7,
                        )
                        ax0.add_patch(rect)

            ax0.set_title(f"{top_letters[col]} {tname}", loc="left", pad=8)
            ax0.set_xticks([-0.5, 0.0, 0.5])
            ax0.set_xticklabels([])
            ax0.set_yticks([-0.1, 0.0, 0.1])
            if col == 0:
                ax0.set_ylabel("Oscillation mismatch\n" + r"$\gamma_{\mathrm{real}}$", labelpad=8)
            else:
                ax0.set_yticklabels([])

            # Row 1: Total amplitude deviation | |z|_net - |z|_iso |
            ax1 = axes[1, col]
            im_bot = ax1.pcolormesh(
                x_edges, y_edges, np.ma.masked_invalid(delta_abs),
                cmap=seq_cmap, vmin=0.0, vmax=0.6, shading="flat",
            )
            _draw_zero_parameter_lines(ax1, lams, grs, color="black", linewidth=1.3)
            ax1.set_title(f"{bot_letters[col]} {tname}", loc="left", pad=8)
            ax1.set_xlabel(r"$\lambda$")
            ax1.set_xticks([-0.5, 0.0, 0.5])
            ax1.set_yticks([-0.1, 0.0, 0.1])
            if col == 0:
                ax1.set_ylabel("Amplitude shift\n" + r"$\gamma_{\mathrm{real}}$", labelpad=8)
            else:
                ax1.set_yticklabels([])

        cbar0 = fig.colorbar(im_top, ax=axes[0, :], shrink=0.92, pad=0.015, extend="both")
        cbar0.set_label(r"$\Delta\mathrm{RMS} = \mathrm{RMS}_{\mathrm{net}} - \mathrm{RMS}_{\mathrm{iso}}$", fontsize=24)
        cbar0.ax.tick_params(labelsize=21)

        cbar1 = fig.colorbar(im_bot, ax=axes[1, :], shrink=0.92, pad=0.015, extend="max")
        cbar1.set_label(r"$|\,\overline{|z|}_{\mathrm{net}} - \overline{|z|}_{\mathrm{iso}}\,|$", fontsize=24)
        cbar1.ax.tick_params(labelsize=21)

        handles = [
            mpatches.Patch(facecolor=(0.97, 0.97, 0.97), edgecolor="black", label=r"White: net $\approx$ node"),
            mpatches.Patch(facecolor=thesis_red, edgecolor="black", hatch="///", label=r"Hatched: FP $\to$ LC ($\mathrm{RMS}>0.05$)"),
            mpatches.Patch(facecolor="black", edgecolor="black", label="Black: diverged"),
        ]
        fig.legend(
            handles=handles, loc="lower center", bbox_to_anchor=(0.48, -0.075),
            ncol=3, fontsize=22, frameon=True, framealpha=0.92, columnspacing=1.6,
        )
        fig.suptitle(r"Autonomous Dynamics ($u(t)=0$, RK4 $h=1$, 3 seeds): Network vs Isolated Node", fontsize=28)

        save_prx_figure(fig, os.path.join(OUT_DIR, "autonomous_regime_maps.png"), FIG_PNG)

    with open(os.path.join(OUT_DIR, "autonomous_regime_maps_summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"Saved {FIG_PNG} & autonomous_regime_maps_summary.md", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    cache_path = os.path.join(OUT_DIR, "autonomous_regime_maps.npz")

    if args.plot_only and os.path.isfile(cache_path):
        raw = np.load(cache_path)
        results = {}
        for tkey, _, _ in TASKS:
            results[tkey] = {
                k: raw[f"{tkey}__{k}"]
                for k in ("lams", "grs", "net_abs", "net_rms", "iso_abs", "iso_rms", "diverged")
            }
    else:
        torch.set_num_threads(1)
        results = {}
        save_dict = {}
        for tkey, subdir, _ in TASKS:
            res = evaluate_task(tkey, subdir)
            if res is not None:
                results[tkey] = res
                for k, v in res.items():
                    save_dict[f"{tkey}__{k}"] = v
        np.savez_compressed(cache_path, **save_dict)
        print(f"Saved cache {cache_path}", flush=True)

    plot_maps(results)


if __name__ == "__main__":
    main()
