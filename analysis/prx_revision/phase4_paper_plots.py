"""Phase 4 paper-style replacement figure & table generator.

Applies the exact manuscript palette & typography from utils/plotting_utils/style.py
(thesis_blue, ifisc_green, thesis_red, make_task_cmap, 6-variant ablation palette),
with automatic non-LaTeX serif fallback if latex is not installed on the node.

All outputs are saved under results/prx_revision/phase4_paper_figures/:
  plots/{fig4b,fig4d,fig5b,fig5d,fig6b,fig6d}_rk4.{pdf,png}
  fig7b_smnist_readout/  (PCA final states + Fig. 10 amplitude/phase)
  fig7c_mg_h25_readout/  (MG H=25 PCA final states)
  summary.md, data_tables.json
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from experiments.grid_search.lga_heatmaps import make_task_cmap
from utils.plotting_utils.style import RC_PARAMS, apply_style, ifisc_green, thesis_blue, thesis_red

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
P4_ROOT = os.path.join(REV_ROOT, "phase4_paper_figures")
PLOT_DIR = os.path.join(P4_ROOT, "plots")

ABLATION_ORDER = ["SL", "SL_no_tanh", "LO", "LO_no_tanh", "DHO", "DHO_no_tanh"]
ABLATION_LABELS = ["SL", "SL w/o tanh", "LO", "LO w/o tanh", "DHO", "DHO w/o tanh"]
ABLATION_COLORS = [
    thesis_red,
    (0.85, 0.45, 0.5),
    thesis_blue,
    (0.45, 0.65, 0.88),
    (0.6, 0.8, 0.55),
    ifisc_green,
]


def setup_paper_style():
    apply_style()
    if shutil.which("latex") is None:
        plt.rcParams.update({
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "stix",
        })


def _save_fig(fig, stem):
    os.makedirs(PLOT_DIR, exist_ok=True)
    pdf_path = os.path.join(PLOT_DIR, f"{stem}.pdf")
    png_path = os.path.join(PLOT_DIR, f"{stem}.png")
    fig.savefig(pdf_path, dpi=600, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[PLOT] Saved {pdf_path} & {png_path}", flush=True)


def _load_summaries(folder):
    paths = sorted(glob.glob(os.path.join(folder, "*", "run_summary.json")))
    return [json.load(open(p)) for p in paths]


def _mean_std(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return np.nan, np.nan, 0
    return float(np.mean(v)), float(np.std(v, ddof=1) if len(v) > 1 else 0.0), len(v)


def plot_regime_map(folder, task_key, stem, title, cbar_label):
    rows = _load_summaries(folder)
    if not rows:
        return None
    lams = sorted({round(float(r["lam"]), 2) for r in rows})
    grs = sorted({round(float(r["gamma_real"]), 2) for r in rows})
    grid = np.full((len(grs), len(lams)), np.nan, dtype=float)
    n_ok, n_div = 0, 0
    for r in rows:
        li = lams.index(round(float(r["lam"]), 2))
        gi = grs.index(round(float(r["gamma_real"]), 2))
        if r.get("status") == "ok" and r.get("test_at_best_val_pct") is not None:
            val = float(r["test_at_best_val_pct"])
            grid[gi, li] = max(0.0, val) if task_key == "mg" else val
            n_ok += 1
        else:
            grid[gi, li] = np.nan
            n_div += 1

    setup_paper_style()
    cmap, norm = make_task_cmap(task_key, vmax=100.0)
    fig, ax = plt.subplots(figsize=(8.2, 6.8))
    im = ax.imshow(grid, origin="lower", aspect="auto", cmap=cmap, norm=norm, interpolation="nearest")

    ax.set_xticks(range(len(lams)))
    ax.set_xticklabels([f"{v:g}" for v in lams], rotation=45, ha="right", fontsize=15)
    ax.set_yticks(range(len(grs)))
    ax.set_yticklabels([f"{v:g}" for v in grs], fontsize=15)
    ax.set_xlabel(r"$\lambda$", fontsize=21)
    ax.set_ylabel(r"$\gamma_{\mathrm{real}}$", fontsize=21)
    ax.set_title(title, fontsize=21, pad=12)
    ax.grid(False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(True)

    # Mark exact continuous-time Hopf bifurcation lambda = 0 (no Euler boundary line)
    if 0.0 in lams:
        z_idx = lams.index(0.0)
        ax.axvline(z_idx, color="white", linestyle="--", linewidth=1.8, alpha=0.9)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=19)
    cbar.ax.tick_params(labelsize=15)
    _save_fig(fig, stem)
    return {
        "n_total": len(rows), "n_ok": n_ok, "n_diverged": n_div,
        "lams": lams, "gamma_reals": grs,
        "max_test_pct": round(float(np.nanmax(grid)), 4) if np.isfinite(grid).any() else None,
        "grid_test_pct": [[None if not np.isfinite(v) else round(float(v), 3) for v in row] for row in grid],
    }


def plot_ablation(folder, stem, title, ylabel, ylim=(0, 102)):
    rows = _load_summaries(folder)
    if not rows:
        return None
    by_v = defaultdict(list)
    for r in rows:
        by_v[r["variant"]].append(r)

    setup_paper_style()
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    means, stds, table = [], [], []
    for v, lbl in zip(ABLATION_ORDER, ABLATION_LABELS):
        rs = by_v.get(v, [])
        ok = [r for r in rs if r["status"] == "ok"]
        vm, vs, _ = _mean_std([r["best_val_metric_pct"] for r in ok])
        tm, ts, n = _mean_std([r["test_at_best_val_pct"] for r in ok])
        means.append(tm if np.isfinite(tm) else 0.0)
        stds.append(ts if np.isfinite(ts) else 0.0)
        table.append({"variant": lbl, "ok": len(ok), "tot": len(rs), "val_mean": vm, "val_sd": vs, "test_mean": tm, "test_sd": ts})

    x = np.arange(len(ABLATION_ORDER))
    ax.bar(x, means, yerr=stds, capsize=5, color=ABLATION_COLORS, edgecolor="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ABLATION_LABELS, rotation=20, ha="right", fontsize=16)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=20, pad=10)
    ax.grid(axis="y", alpha=0.3)
    ax.grid(axis="x", visible=False)
    _save_fig(fig, stem)
    return table


def plot_scaling(folder, stem, title, ylabel, random_guess, ylim):
    rows = _load_summaries(folder)
    if not rows:
        return None
    by_n = defaultdict(list)
    for r in rows:
        by_n[int(r["num_hidden"])].append(r)

    ns = sorted(by_n.keys())
    xs, ys, es, table = [], [], [], []
    for n in ns:
        rs = by_n[n]
        ok = [r for r in rs if r["status"] == "ok"]
        vm, vs, _ = _mean_std([r["best_val_metric_pct"] for r in ok])
        tm, ts, cnt = _mean_std([r["test_at_best_val_pct"] for r in ok])
        table.append({"N": n, "ok": len(ok), "tot": len(rs), "val_mean": vm, "val_sd": vs, "test_mean": tm, "test_sd": ts})
        if cnt > 0:
            xs.append(n)
            ys.append(tm)
            es.append(ts)

    setup_paper_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    arr_x, arr_y, arr_e = np.array(xs), np.array(ys), np.array(es)
    ax.fill_between(arr_x, arr_y - arr_e, arr_y + arr_e, color=thesis_blue, alpha=0.18, linewidth=0)
    ax.plot(arr_x, arr_y, "o-", color=thesis_blue, linewidth=2.0, markersize=7, label=r"SLON ($\mathrm{RK4}\ h=1$)")
    ax.axhline(random_guess, color="gray", linestyle="--", linewidth=1.2, label="Random / baseline")
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(r"$N$ (hidden oscillators)", fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=20, pad=10)
    ax.legend(fontsize=15, frameon=False)
    _save_fig(fig, stem)
    return table


def run_readout_figures(device_str="cpu"):
    """Generate Fig. 7b/c (PCA final states) and Fig. 10 (sMNIST amp/phase) using exact paper readout_state.py."""
    from analysis.readout_state_analysis import load_smnist_examples, write_final_states, write_recurrent_matrix
    from training.train_mackey_glass import build_dataloaders as build_mg_loaders
    from utils.device import resolve_device, seed_all
    from utils.model_factory import build_oscillator
    from utils.plotting_utils.readout_state import plot_all_readout_analysis, trace_readout_states
    from utils.run_dirs import atomic_write_json

    setup_paper_style()
    device = resolve_device(device_str)
    seed_all(1, device)

    # 1. sMNIST N=16 lam=0.00 rk4_h1 -> Fig. 7b & Fig. 10
    sm_ckpt_candidates = [
        os.path.join(P4_ROOT, "fig7b_smnist_n16_ckpt", "smnist_N016_lampos0p00_rk4_h1_s0", "checkpoint_best.pt"),
        os.path.join(P4_ROOT, "fig5b_smnist_scaling", "smnist_N016_lampos0p00_rk4_h1_s0", "checkpoint_best.pt"),
    ]
    sm_ckpt = next((p for p in sm_ckpt_candidates if os.path.isfile(p)), None)
    if sm_ckpt:
        model = build_oscillator(
            "sl", 1, 16, 10, 1.0, 0.04, 2.0 * math.pi / 28.0, 0.01,
            lambda_param=0.0, gamma_real=-0.10, gamma_imag=0.0, use_tanh=True, integrator="rk4", substeps=1,
        ).to(device)
        model.load_state_dict(torch.load(sm_ckpt, map_location=device, weights_only=True))
        inputs, labels, targets = load_smnist_examples(n_per_class=80, seed=1, shuffle=False, device=device)
        traced = trace_readout_states(model, inputs, batch_size=32)
        payload = {
            **traced,
            "labels": labels,
            "targets": None,
            "h2o_weight": model.h2o.weight.detach().cpu().numpy(),
            "h2o_bias": model.h2o.bias.detach().cpu().numpy(),
            "input_windows": inputs.detach().cpu().numpy()[:, :, 0],
            "mg_delay": 25,
        }
        out_dir = os.path.join(P4_ROOT, "fig7b_smnist_readout")
        summary = plot_all_readout_analysis(payload, out_dir, "smnist", seed=1)
        summary["checkpoint"] = sm_ckpt
        atomic_write_json(os.path.join(out_dir, "summary.json"), summary)
        write_final_states(out_dir, "smnist", labels, traced["z_real"][-1], traced["z_imag"][-1],
                           traced["z_magnitude"][-1], None, logits=traced["logits"])
        write_recurrent_matrix(out_dir, "smnist", model)
        np.savez_compressed(os.path.join(out_dir, "readout_states.npz"),
                            z_real=traced["z_real"], z_imag=traced["z_imag"],
                            z_magnitude=traced["z_magnitude"], readout_features=traced["readout_features"],
                            logits=traced["logits"], labels=labels)
        print(f"[READOUT] sMNIST Fig. 7b & Fig. 10 saved -> {out_dir}", flush=True)
    else:
        print("[READOUT] No sMNIST N=16 rk4_h1 checkpoint found yet; skipping Fig. 7b/10.", flush=True)

    # 2. MG H=25 N=50 lam=-0.05 rk4_h1 -> Fig. 7c (reuses Priority 1C.2 checkpoint)
    mg_ckpt = os.path.join(REV_ROOT, "task_1c_mg_h25_lambda", "mg_h25_rk4_h1_lamneg0p05_s0", "checkpoint_best.pt")
    if os.path.isfile(mg_ckpt):
        model = build_oscillator(
            "sl", 1, 50, 1, 1.0, 0.04, 0.15, 0.01,
            lambda_param=-0.05, gamma_real=-0.10, gamma_imag=0.0, use_tanh=True, integrator="rk4", substeps=1,
        ).to(device)
        model.load_state_dict(torch.load(mg_ckpt, map_location=device, weights_only=True))
        _, _, test_loader, _, _, _ = build_mg_loaders(
            series_length=20000, input_length=50, horizon=25, batch_size=512,
            val_fraction=0.1, test_fraction=0.1, tau=17.0, delta_t=1.0,
            beta=0.2, gamma_mg=0.1, n=10.0, x0=1.2, seed=0, remove_top_n_freqs=0, strict_windows=True,
        )
        xs, ys = [], []
        for inp, tgt, _, _ in test_loader:
            xs.append(inp)
            ys.append(tgt.numpy().reshape(-1))
        X_all = torch.cat(xs, dim=0)  # (M, 50, 1)
        y_all = np.concatenate(ys, axis=0)
        # Subsample 400 evenly spaced test windows for clean PCA visualization
        idx = np.linspace(0, len(y_all) - 1, min(400, len(y_all)), dtype=int)
        inputs = X_all[idx].permute(1, 0, 2).to(device)  # (50, 400, 1)
        targets = y_all[idx]
        # Quartile bins as pseudo-class labels for plotting compatibility
        q = np.quantile(targets, [0.25, 0.5, 0.75])
        labels = np.digitize(targets, q).astype(np.int64)
        traced = trace_readout_states(model, inputs, batch_size=64)
        payload = {
            **traced,
            "labels": labels,
            "targets": targets.astype(np.float64),
            "h2o_weight": model.h2o.weight.detach().cpu().numpy(),
            "h2o_bias": model.h2o.bias.detach().cpu().numpy(),
            "input_windows": inputs.detach().cpu().numpy()[:, :, 0],
            "mg_delay": 25,
        }
        out_dir = os.path.join(P4_ROOT, "fig7c_mg_h25_readout")
        summary = plot_all_readout_analysis(payload, out_dir, "mackey_glass", seed=1)
        summary["checkpoint"] = mg_ckpt
        atomic_write_json(os.path.join(out_dir, "summary.json"), summary)
        write_final_states(out_dir, "mackey_glass", labels, traced["z_real"][-1], traced["z_imag"][-1],
                           traced["z_magnitude"][-1], None, logits=traced["logits"])
        write_recurrent_matrix(out_dir, "mackey_glass", model)
        np.savez_compressed(os.path.join(out_dir, "readout_states.npz"),
                            z_real=traced["z_real"], z_imag=traced["z_imag"],
                            z_magnitude=traced["z_magnitude"], readout_features=traced["readout_features"],
                            logits=traced["logits"], labels=labels, targets=targets)
        print(f"[READOUT] MG H=25 Fig. 7c saved -> {out_dir}", flush=True)
    else:
        print(f"[READOUT] MG checkpoint not found at {mg_ckpt}; skipping Fig. 7c.", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--readout", action="store_true", help="Also run Fig. 7b/c & Fig. 10 readout state analysis")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = p.parse_args()

    os.makedirs(P4_ROOT, exist_ok=True)
    tables = {}
    md = ["# Phase 4 — Final Paper-Consistent `rk4_h1` Results & Replacement Figures\n"]

    # 1. Table I sMNIST N=128 lam=0.00
    t1_sm = _load_summaries(os.path.join(P4_ROOT, "table1_smnist_n128_lam0"))
    if t1_sm:
        ok = [r for r in t1_sm if r["status"] == "ok"]
        vm, vs, _ = _mean_std([r["best_val_metric_pct"] for r in ok])
        tm, ts, _ = _mean_std([r["test_at_best_val_pct"] for r in ok])
        tables["table1_smnist_n128_lam0"] = {"ok": len(ok), "tot": len(t1_sm), "val_mean": vm, "val_sd": vs, "test_mean": tm, "test_sd": ts}
        md.append("## Table I Headline — sMNIST ($N=128, \\lambda=0.00$, `rk4_h1`)\n")
        md.append(f"- Completed: **{len(ok)}/{len(t1_sm)}** | Val: **{vm:.2f} ± {vs:.2f}%** | Test: **{tm:.2f} ± {ts:.2f}%**\n")

    # 2. Fig. 4b & 4d 2D Regime Maps
    f4b = plot_regime_map(
        os.path.join(P4_ROOT, "fig4b_smnist_map"), "smnist", "fig4b_smnist_regime_map_rk4",
        r"sMNIST ($N=50, \omega=2\pi/28, \gamma_{\mathrm{imag}}=0$, RK4 $h=1$)", r"Test accuracy ($\%$)",
    )
    if f4b:
        tables["fig4b_smnist_map"] = f4b
        md.append(f"## Fig. 4b — sMNIST 2D Regime Map (`rk4_h1`)\n- Completed: **{f4b['n_total']}/121** ({f4b['n_ok']} ok, {f4b['n_diverged']} diverged) | Peak test acc: **{f4b['max_test_pct']:.2f}%**\n")

    f4d = plot_regime_map(
        os.path.join(P4_ROOT, "fig4d_mg_h25_map"), "mg", "fig4d_mg_h25_regime_map_rk4",
        r"Mackey-Glass $H=25$ ($N=50, \omega=0.15, \gamma_{\mathrm{imag}}=0$, RK4 $h=1$)", r"Test $R^2$ ($\%$)",
    )
    if f4d:
        tables["fig4d_mg_h25_map"] = f4d
        md.append(f"## Fig. 4d — Mackey-Glass $H=25$ 2D Regime Map (`rk4_h1`, `strict_windows=True`)\n- Completed: **{f4d['n_total']}/121** ({f4d['n_ok']} ok, {f4d['n_diverged']} diverged) | Peak test $R^2$: **{f4d['max_test_pct']:.2f}%**\n")

    # 3. Fig. 6b (re-styled from Phase 2) & Fig. 6d (Phase 4) Nonlinearity Ablation
    f6b = plot_ablation(
        os.path.join(REV_ROOT, "task_1c_smnist_ablation"), "fig6b_smnist_ablation_rk4_paper",
        r"sMNIST Nonlinearity Ablation ($\lambda=-0.05$, RK4 $h=1$)", r"Test accuracy ($\%$)", ylim=(0, 102),
    )
    if f6b:
        tables["fig6b_smnist_ablation"] = f6b

    f6d = plot_ablation(
        os.path.join(P4_ROOT, "fig6d_mg_h25_ablation"), "fig6d_mg_h25_ablation_rk4",
        r"Mackey-Glass $H=25$ Nonlinearity Ablation ($\lambda=-0.05$, RK4 $h=1$)", r"Test $R^2$ ($\%$)", ylim=(0, 102),
    )
    if f6d:
        tables["fig6d_mg_h25_ablation"] = f6d
        md.append("## Fig. 6d — Mackey-Glass $H=25$ Nonlinearity Ablation (`rk4_h1`, `strict_windows=True`)\n")
        md.append("| Variant | Seeds | Val $R^2$ (%) | Test $R^2$ (%) |\n| :--- | :---: | :---: | :---: |")
        for row in f6d:
            md.append(f"| {row['variant']} | {row['ok']}/{row['tot']} | {row['val_mean']:.2f} ± {row['val_sd']:.2f} | **{row['test_mean']:.2f} ± {row['test_sd']:.2f}** |")
        md.append("")

    # 4. Fig. 5b & 5d Scaling Sweeps
    f5b = plot_scaling(
        os.path.join(P4_ROOT, "fig5b_smnist_scaling"), "fig5b_smnist_scaling_rk4",
        r"sMNIST Scaling ($\lambda=0.00$, RK4 $h=1$)", r"Test accuracy ($\%$)", random_guess=10.0, ylim=(10, 100),
    )
    if f5b:
        tables["fig5b_smnist_scaling"] = f5b
        md.append("## Fig. 5b — sMNIST Scaling (`rk4_h1`, $\\lambda=0.00$)\n")
        md.append("| $N$ | Seeds | Val Acc (%) | Test Acc (%) |\n| :---: | :---: | :---: | :---: |")
        for row in f5b:
            md.append(f"| {row['N']} | {row['ok']}/{row['tot']} | {row['val_mean']:.2f} ± {row['val_sd']:.2f} | **{row['test_mean']:.2f} ± {row['test_sd']:.2f}** |")
        md.append("")

    f5d = plot_scaling(
        os.path.join(P4_ROOT, "fig5d_mg_h25_scaling"), "fig5d_mg_h25_scaling_rk4",
        r"Mackey-Glass $H=25$ Scaling ($\lambda=-0.05$, RK4 $h=1$)", r"Test $R^2$ ($\%$)", random_guess=0.0, ylim=(0, 102),
    )
    if f5d:
        tables["fig5d_mg_h25_scaling"] = f5d
        md.append("## Fig. 5d — Mackey-Glass $H=25$ Scaling & Table I $N=128$ (`rk4_h1`, $\\lambda=-0.05$)\n")
        md.append("| $N$ | Seeds | Val $R^2$ (%) | Test $R^2$ (%) |\n| :---: | :---: | :---: | :---: |")
        for row in f5d:
            md.append(f"| {row['N']} | {row['ok']}/{row['tot']} | {row['val_mean']:.2f} ± {row['val_sd']:.2f} | **{row['test_mean']:.2f} ± {row['test_sd']:.2f}** |")
        md.append("")

    with open(os.path.join(P4_ROOT, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(P4_ROOT, "data_tables.json"), "w") as f:
        json.dump(tables, f, indent=2)

    if args.readout:
        run_readout_figures(args.device)

    print(f"[Phase4] Summary written to {os.path.join(P4_ROOT, 'summary.md')}", flush=True)


if __name__ == "__main__":
    main()
