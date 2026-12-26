"""Regenerate publication-ready Fig. 7 readout PCA plots under rk4_h1 matching the exact manuscript style.

Produces:
  - results/prx_revision/phase4_paper_figures/plots/imdb_readout_pca_2d.png
  - results/prx_revision/phase4_paper_figures/plots/smnist_readout_pca_2d.png
  - results/prx_revision/phase4_paper_figures/plots/mackey_glass_readout_pca_2d.png
  - results/prx_revision/phase4_paper_figures/plots/fig7_readout_pca_vertical_rk4.png
(and overwrites the corresponding *_readout_pca_2d.png inside fig7{a,b,c}_*_readout/ for consistency).
"""
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import paper_rc, pct_str, save_prx_figure
from analysis.readout_state_analysis import load_imdb_examples, load_smnist_examples
from training.train_imdb import DATA_DIR as IMDB_DATA_DIR, SLONWithEmbedding, load_imdb_data
from training.train_mackey_glass import build_dataloaders as build_mg_loaders
from utils.device import resolve_device, seed_all
from utils.model_factory import build_oscillator
from utils.plotting_utils.readout_state import trace_readout_states
from utils.plotting_utils.style import ifisc_green, thesis_red

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
P4_ROOT = os.path.join(REV_ROOT, "phase4_paper_figures")
PLOTS_DIR = os.path.join(P4_ROOT, "plots")


def compute_pca_2d(features):
    """Exact 2D PCA via SVD; returns (proj_2d, var_ratio, mean, components_2d)."""
    X = np.asarray(features, dtype=np.float64)
    mu = X.mean(axis=0)
    Xc = X - mu
    U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
    var = (s ** 2) / max(len(X) - 1, 1)
    tot = float(var.sum()) if var.size else 1.0
    var_ratio = var[:2] / (tot if tot > 0 else 1.0)
    comps = Vt[:2]  # (2, D)
    proj = Xc @ comps.T  # (N, 2)
    return proj, var_ratio, mu, comps


def procrustes_align(src, dst):
    """Find scale s, orthogonal R (2x2), translation t minimizing ||s * src @ R + t - dst||_F."""
    mu_s = src.mean(axis=0)
    mu_d = dst.mean(axis=0)
    S = src - mu_s
    D = dst - mu_d
    U, sig, Vt = np.linalg.svd(S.T @ D)
    R = U @ Vt
    denom = float(np.sum(S * S))
    scale = float(np.sum(sig)) / denom if denom > 0 else 1.0
    aligned = scale * (S @ R) + mu_d
    return aligned, scale, R, mu_s, mu_d


def _final_features(traced):
    return np.concatenate([traced["z_real"][-1], traced["z_imag"][-1]], axis=1)


def load_imdb_pca(device):
    ckpt = os.path.join(P4_ROOT, "fig4a_imdb_n9_map", "imdb_n9_lamneg0p10_grneg0p10_s0", "checkpoint_best.pt")
    seed_all(1, device)
    cache_dir = os.path.join(IMDB_DATA_DIR, "imdb_cache")
    vocab, _, _ = load_imdb_data(cache_dir, 2, 175, force_reprocess=False)
    pad_idx = vocab.word2idx["<pad>"]
    model = SLONWithEmbedding(
        len(vocab), 100, 9, 2, 1.0, 0.04, 2.0 * math.pi / 175.0, 0.01, pad_idx,
        dropout=0.3, lambda_param=-0.10, gamma_real=-0.10, gamma_imag=0.0,
        dynamics="sl", use_tanh=True, integrator="rk4", substeps=1,
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    kwargs = {"max_len": 175, "min_freq": 2}
    inputs, labels, _, extras = load_imdb_examples(model, kwargs, n_per_class=1200, seed=1, device=device, cache_dir=cache_dir)
    traced = trace_readout_states(model.slon, inputs, batch_size=64)
    feats = _final_features(traced)
    proj, var_ratio, mu, comps = compute_pca_2d(feats)
    # Orient PC1 so Negative is on left and Positive is on right (matching Fig. 7a)
    if proj[labels == 0, 0].mean() > proj[labels == 1, 0].mean():
        proj[:, 0] *= -1.0
        comps[0] *= -1.0
    # Linear decision boundary: (w1 - w0) . x + (b1 - b0) = 0 projected to PC plane
    W = model.slon.h2o.weight.detach().cpu().numpy().astype(np.float64)
    b = model.slon.h2o.bias.detach().cpu().numpy().astype(np.float64)
    dw = W[1] - W[0]
    db = float(b[1] - b[0])
    a = comps @ dw
    c = float(dw @ mu + db)
    n_tok = np.asarray(extras["review_n_tokens"], dtype=int)
    truncated = n_tok >= int(extras["review_max_len"])
    # Orient PC2 so truncated reviews are in upper half (matching Fig. 7a)
    if proj[truncated, 1].mean() < proj[~truncated, 1].mean():
        proj[:, 1] *= -1.0
        a[1] *= -1.0
    return dict(proj=proj, var_ratio=var_ratio, labels=np.asarray(labels), truncated=truncated, boundary=(a, c))


def load_smnist_pca(device):
    ckpt = os.path.join(P4_ROOT, "fig7b_smnist_n16_ckpt", "smnist_N016_lampos0p00_rk4_h1_s0", "checkpoint_best.pt")
    if not os.path.isfile(ckpt):
        ckpt = os.path.join(P4_ROOT, "fig5b_smnist_scaling", "smnist_N016_lampos0p00_rk4_h1_s0", "checkpoint_best.pt")
    seed_all(1, device)
    model = build_oscillator(
        "sl", 1, 16, 10, 1.0, 0.04, 2.0 * math.pi / 28.0, 0.01,
        lambda_param=0.0, gamma_real=-0.10, gamma_imag=0.0,
        use_tanh=True, integrator="rk4", substeps=1,
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    inputs, labels, _ = load_smnist_examples(n_per_class=300, seed=1, shuffle=False, device=device)
    traced = trace_readout_states(model, inputs, batch_size=64)
    proj, var_ratio, _, _ = compute_pca_2d(_final_features(traced))
    return dict(proj=proj, var_ratio=var_ratio, labels=np.asarray(labels))


def load_mg_pca(device):
    ckpt = os.path.join(REV_ROOT, "task_1c_mg_h25_lambda", "mg_h25_rk4_h1_lamneg0p05_s0", "checkpoint_best.pt")
    seed_all(1, device)
    model = build_oscillator(
        "sl", 1, 50, 1, 1.0, 0.04, 0.15, 0.01,
        lambda_param=-0.05, gamma_real=-0.10, gamma_imag=0.0,
        use_tanh=True, integrator="rk4", substeps=1,
    ).to(device)
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
    _, _, test_loader, _, _, _ = build_mg_loaders(
        series_length=20000, input_length=50, horizon=25, batch_size=128,
        val_fraction=0.1, test_fraction=0.1, tau=17.0, delta_t=1.0,
        beta=0.2, gamma_mg=0.1, n=10.0, x0=1.2, seed=0, remove_top_n_freqs=0,
        strict_windows=True,
    )
    xs = []
    for inp, _, _, _ in test_loader:
        xs.append(inp)
    X_all = torch.cat(xs, dim=0)  # (M, 50, 1) contiguous test windows
    n_pts = min(1800, len(X_all))
    X = X_all[:n_pts].permute(1, 0, 2).to(device)  # (50, n_pts, 1)
    traced = trace_readout_states(model, X, batch_size=128)
    proj_net, var_net, _, _ = compute_pca_2d(_final_features(traced))

    # 25-sample delay-vector embedding of the input attractor (last 25 samples of each window)
    delay_vecs = X_all[:n_pts, -25:, 0].numpy().astype(np.float64)
    proj_delay, var_delay, _, _ = compute_pca_2d(delay_vecs)
    aligned_delay, scale, R, mu_s, mu_d = procrustes_align(proj_delay, proj_net)
    return dict(
        proj=proj_net,
        var_ratio=var_net,
        aligned_delay=aligned_delay,
        proj_delay=proj_delay,
        var_delay=var_delay,
        scale=scale,
        R=R,
        mu_s=mu_s,
        mu_d=mu_d,
    )


def draw_imdb(ax, d, panel_label=None):
    pct = pct_str()
    proj, labels, trunc = d["proj"], d["labels"], d["truncated"]
    colors = [thesis_red, ifisc_green]
    names = ["Negative", "Positive"]
    for c in (0, 1):
        for t, mk in ((False, "o"), (True, "s")):
            mask = (labels == c) & (trunc == t)
            col = colors[c] if t else tuple(0.55 * np.asarray(mcolors.to_rgb(colors[c])) + 0.45)
            lbl = f"{names[c]}, {'truncated' if t else 'padded'}"
            ax.scatter(proj[mask, 0], proj[mask, 1], s=11, alpha=0.72, color=col, marker=mk,
                       edgecolors="none", label=lbl, rasterized=False)
    a, c_val = d["boundary"]
    xlim, ylim = ax.get_xlim(), ax.get_ylim()
    if abs(a[1]) > abs(a[0]):
        xs = np.array(xlim)
        ax.plot(xs, -(a[0] * xs + c_val) / a[1], color="k", lw=1.6, label="decision boundary")
    else:
        ys = np.array(ylim)
        ax.plot(-(a[1] * ys + c_val) / a[0], ys, color="k", lw=1.6, label="decision boundary")
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_xlabel(f"PC1 ({100.0 * d['var_ratio'][0]:.1f}{pct})")
    ax.set_ylabel(f"PC2 ({100.0 * d['var_ratio'][1]:.1f}{pct})")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper right", fontsize=11.5, markerscale=1.4, frameon=True, framealpha=0.9)
    if panel_label:
        ax.text(0.03, 0.96, panel_label, transform=ax.transAxes, ha="left", va="top", fontsize=20)


def draw_smnist(ax, d, panel_label=None):
    pct = pct_str()
    proj, labels = d["proj"], d["labels"]
    cmap = plt.get_cmap("tab10")
    for c in range(10):
        mask = labels == c
        ax.scatter(proj[mask, 0], proj[mask, 1], s=10, alpha=0.68, color=cmap(c),
                   edgecolors="none", label=str(c))
    ax.set_xlabel(f"PC1 ({100.0 * d['var_ratio'][0]:.1f}{pct})")
    ax.set_ylabel(f"PC2 ({100.0 * d['var_ratio'][1]:.1f}{pct})")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper right", ncol=2, fontsize=11.5, markerscale=1.5, frameon=True, framealpha=0.9,
              columnspacing=0.8, handletextpad=0.3)
    if panel_label:
        ax.text(0.03, 0.96, panel_label, transform=ax.transAxes, ha="left", va="top", fontsize=20)


def draw_mg(ax, d, panel_label=None):
    pct = pct_str()
    proj = d["proj"]
    adel = d["aligned_delay"]
    # Continuous gray delay-embedding attractor curve underneath
    ax.plot(
        adel[:, 0], adel[:, 1], color="0.62", lw=0.75, alpha=0.65, zorder=1,
        label=f"PC1 {100.0 * d['var_delay'][0]:.1f}{pct}, PC2 {100.0 * d['var_delay'][1]:.1f}{pct}",
    )
    # Solid thesis_red dots (no color gradient)
    ax.scatter(proj[:, 0], proj[:, 1], s=10, alpha=0.72, color=thesis_red, edgecolors="none", zorder=2)

    # Oblique rotated delay-embedding PC1/PC2 axes through aligned origin
    scale, R, mu_s, mu_d = d["scale"], d["R"], d["mu_s"], d["mu_d"]
    pdel = d["proj_delay"]
    r_max = max(float(np.abs(pdel[:, 0]).max()), float(np.abs(pdel[:, 1]).max())) * 1.15
    for axis_idx, lbl in ((0, "PC1"), (1, "PC2")):
        pts = np.zeros((2, 2))
        pts[0, axis_idx] = -r_max
        pts[1, axis_idx] = r_max
        mapped = scale * ((pts - mu_s) @ R) + mu_d
        ax.plot(mapped[:, 0], mapped[:, 1], color="0.25", lw=0.95, zorder=3)
        # Label positive end
        ax.text(mapped[1, 0], mapped[1, 1], f" {lbl}", fontsize=13, color="0.15", ha="center", va="center", zorder=4)
    origin = scale * ((np.zeros((1, 2)) - mu_s) @ R) + mu_d
    ax.text(origin[0, 0] + 0.03, origin[0, 1], "0", fontsize=12, color="0.2", zorder=4)

    ax.set_xlabel(f"PC1 ({100.0 * d['var_ratio'][0]:.1f}{pct})")
    ax.set_ylabel(f"PC2 ({100.0 * d['var_ratio'][1]:.1f}{pct})")
    ax.grid(True, alpha=0.22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), frameon=False, fontsize=13)
    if panel_label:
        ax.text(0.03, 0.96, panel_label, transform=ax.transAxes, ha="left", va="top", fontsize=20)


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    device = resolve_device("cpu")
    print("[FIG7] Loading IMDb N=9 rk4_h1...", flush=True)
    d_imdb = load_imdb_pca(device)
    print("[FIG7] Loading sMNIST N=16 rk4_h1...", flush=True)
    d_smnist = load_smnist_pca(device)
    print("[FIG7] Loading MG H=25 N=50 rk4_h1...", flush=True)
    d_mg = load_mg_pca(device)

    rc = paper_rc(**{
        "font.size": 17,
        "axes.labelsize": 19,
        "xtick.labelsize": 15,
        "ytick.labelsize": 15,
    })

    # Individual standalone PNGs (no panel letter, clean drop-in replacement)
    with plt.rc_context(rc):
        for name, fn, data, sub_dir in (
            ("imdb_readout_pca_2d.png", draw_imdb, d_imdb, "fig7a_imdb_readout"),
            ("smnist_readout_pca_2d.png", draw_smnist, d_smnist, "fig7b_smnist_readout"),
            ("mackey_glass_readout_pca_2d.png", draw_mg, d_mg, "fig7c_mg_h25_readout"),
        ):
            fig, ax = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
            fn(ax, data, panel_label=None)
            save_prx_figure(
                fig,
                os.path.join(PLOTS_DIR, name),
                os.path.join(P4_ROOT, sub_dir, name),
            )
            print(f"[FIG7] Saved {name}", flush=True)

        # Combined vertical 3-panel Fig. 7 matching manuscript layout
        fig, axes = plt.subplots(3, 1, figsize=(6.2, 14.8), constrained_layout=True)
        draw_imdb(axes[0], d_imdb, panel_label="(a)")
        draw_smnist(axes[1], d_smnist, panel_label="(b)")
        draw_mg(axes[2], d_mg, panel_label="(c)")
        save_prx_figure(fig, os.path.join(PLOTS_DIR, "fig7_readout_pca_vertical_rk4.png"))
        print("[FIG7] Saved fig7_readout_pca_vertical_rk4.png", flush=True)


if __name__ == "__main__":
    main()
