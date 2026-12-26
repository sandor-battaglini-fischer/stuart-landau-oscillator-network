"""Phase 4 paper-style replacement figure & data-table generator.

Matches the exact visual style and plotting helpers of the manuscript:
  - Fig. 4b/4d: experiments/grid_search/lga_heatmaps.py (_save_summary_heatmap, SUMMARY_RC,
    diverged/error cells = 0.0 -> BLACK, white zero lines at lambda=0 & gamma_real=0, no Euler shift line)
  - Fig. 5b/5d: experiments/sweeps/sweep_common.py (plot_scalar_sweep, black line + 95% CI, log-x N)
  - Fig. 6b/6d: experiments/sweeps/nonlinearity_ablation_sweep.py (exact 6-variant palette, both
    epoch learning curves with 95% CI + zoom inset AND final test-metric bar chart)
  - Fig. 7b/c & Fig. 10: utils/plotting_utils/readout_state.py (plot_all_readout_analysis)

Saves all data and figures (vector .pdf + 200-DPI .png) under:
  results/prx_revision/phase4_paper_figures/
"""
import argparse
import csv
import glob
import json
import math
import os
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from experiments.grid_search.lga_heatmaps import SUMMARY_RC, _save_summary_heatmap
from experiments.sweeps.nonlinearity_ablation_sweep import add_zoom_inset
from experiments.sweeps.sweep_common import plot_epoch_curves_with_stats, plot_scalar_sweep
from utils.plotting_utils.style import RC_PARAMS, apply_style, ifisc_green, thesis_blue, thesis_red

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
P4_ROOT = os.path.join(REV_ROOT, "phase4_paper_figures")
PLOTS_DIR = os.path.join(P4_ROOT, "plots")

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


def _safe_rc(base_rc):
    rc = dict(base_rc)
    if shutil.which("latex") is None:
        rc.update({
            "text.usetex": False,
            "font.family": "serif",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "stix",
        })
        rc.pop("text.latex.preamble", None)
    return rc


def setup_paper_style():
    apply_style()
    plt.rcParams.update(_safe_rc(RC_PARAMS))


def save_fig_both(fig, stem, transparent=True):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    png_path = os.path.join(PLOTS_DIR, f"{stem}.png")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", transparent=transparent)
    plt.close(fig)
    print(f"[PLOT] Saved {png_path}", flush=True)


def load_summaries(base_dir):
    return [json.load(open(p)) for p in sorted(glob.glob(os.path.join(base_dir, "*", "run_summary.json")))]


def mean_std_ci95(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return np.nan, np.nan, np.nan, 0
    m = float(np.mean(v))
    s = float(np.std(v, ddof=1) if len(v) > 1 else 0.0)
    ci = 1.96 * s / math.sqrt(len(v)) if len(v) > 1 else 0.0
    return m, s, ci, len(v)


def plot_regime_map(subdir, task_key, stem, metric_label):
    """Uses experiments/grid_search/lga_heatmaps._save_summary_heatmap directly.

    Diverged / numerical_error cells are mapped to 0.0 (BLACK in make_task_cmap),
    while only uncomputed cells remain NaN (white), matching Fig. 4 in the paper.
    """
    rows = load_summaries(os.path.join(P4_ROOT, subdir))
    if not rows:
        return None
    lams = sorted({round(float(r["lam"]), 2) for r in rows})
    grs = sorted({round(float(r["gamma_real"]), 2) for r in rows})
    cell_vals = defaultdict(list)
    n_ok, n_div = 0, 0
    for r in rows:
        i = grs.index(round(float(r["gamma_real"]), 2))
        j = lams.index(round(float(r["lam"]), 2))
        if r.get("status") == "ok" and r.get("test_at_best_val_pct") is not None:
            val = max(0.0, float(r["test_at_best_val_pct"]))
            cell_vals[(i, j)].append(val)
            n_ok += 1
        else:
            # Diverged / NaN / blow-up -> 0.0 (rendered BLACK, identical to paper Fig. 4)
            cell_vals[(i, j)].append(0.0)
            n_div += 1

    grid = np.full((len(grs), len(lams)), np.nan, dtype=float)
    grid_sd = np.full((len(grs), len(lams)), np.nan, dtype=float)
    grid_n = np.zeros((len(grs), len(lams)), dtype=int)
    for (i, j), vals in cell_vals.items():
        grid[i, j] = float(np.mean(vals))
        grid_sd[i, j] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        grid_n[i, j] = len(vals)

    np.savez_compressed(
        os.path.join(P4_ROOT, subdir, "regime_map_grid.npz"),
        lams=np.array(lams), gamma_reals=np.array(grs), grid=grid, grid_sd=grid_sd, grid_n=grid_n,
    )

    os.makedirs(PLOTS_DIR, exist_ok=True)
    chance = {"mg": 0.0, "imdb": 50.0, "smnist": 10.0}[task_key]
    scale = 100.0 if task_key == "mg" else 1.0
    with plt.rc_context(_safe_rc(SUMMARY_RC)):
        out_path = Path(PLOTS_DIR) / f"{stem}.png"
        _save_summary_heatmap(
            grid,
            "lambda",
            "gamma_real",
            lams,
            grs,
            out_path,
            task_name=task_key,
            chance_level=chance,
            scale=scale,
            metric_label=metric_label,
            title_suffix="",
            omega=None,  # No Euler shift line under rk4_h1; white line at lambda=0 is exact
        )
    print(f"[PLOT] Saved {stem}.png (exact lga_heatmaps style)", flush=True)
    valid = grid[np.isfinite(grid)]
    return {
        "n_total": len(rows), "n_ok": n_ok, "n_diverged": n_div,
        "best_val_pct": float(np.nanmax(valid)) if valid.size else None,
        "lams": lams, "gamma_reals": grs,
    }


def _load_epoch_curves(run_dirs, scale=1.0):
    curves = []
    for rdir in run_dirs:
        mpath = os.path.join(rdir, "metrics.csv")
        if not os.path.isfile(mpath):
            continue
        vals = []
        with open(mpath) as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row.get("status") != "ok":
                    break
                v = row.get("val_metric_pct")
                if v not in (None, "", "nan"):
                    vals.append(float(v) * scale)
        if vals:
            curves.append(vals)
    if not curves:
        return None
    max_len = max(len(c) for c in curves)
    # Forward-fill early-stopped runs with their last value (or pad with NaN? use nanmean)
    arr = np.full((len(curves), max_len), np.nan, dtype=float)
    for i, c in enumerate(curves):
        arr[i, :len(c)] = c
        if len(c) < max_len:
            arr[i, len(c):] = c[-1]
    mean = np.nanmean(arr, axis=0)
    sd = np.nanstd(arr, axis=0, ddof=1) if len(curves) > 1 else np.zeros_like(mean)
    ci95 = 1.96 * sd / math.sqrt(len(curves)) if len(curves) > 1 else np.zeros_like(mean)
    return {"mean": mean, "ci95": ci95, "epochs": np.arange(len(mean))}


def plot_ablation(src_dir, title, ylabel, ylim, random_guess, stem, *, use_r2=False, max_epoch=50):
    rows = load_summaries(src_dir)
    if not rows:
        return None
    by_v = defaultdict(list)
    for r in rows:
        by_v[r["variant"]].append(r)

    scale = 0.01 if use_r2 else 1.0
    means, ci95s, table = [], [], []
    curves_by_v = {}
    for v, lbl in zip(ABLATION_ORDER, ABLATION_LABELS):
        rs = by_v.get(v, [])
        ok = [r for r in rs if r["status"] == "ok"]
        vm, vs, _, _ = mean_std_ci95([r["best_val_metric_pct"] for r in ok])
        tm, ts, tci, _ = mean_std_ci95([r["test_at_best_val_pct"] for r in ok])
        means.append((tm * scale) if np.isfinite(tm) else 0.0)
        ci95s.append((tci * scale) if np.isfinite(tci) else 0.0)
        table.append({
            "variant": lbl, "ok": len(ok), "total": len(rs),
            "val_mean": vm, "val_sd": vs, "test_mean": tm, "test_sd": ts,
        })
        cstats = _load_epoch_curves([r["out_dir"] for r in ok], scale=scale)
        if cstats is not None:
            curves_by_v[lbl] = cstats

    # Pad all variant curves to a common max_len so add_zoom_inset never sees empty tail slices
    if curves_by_v:
        global_len = max(len(c["mean"]) for c in curves_by_v.values())
        for lbl, c in curves_by_v.items():
            if len(c["mean"]) < global_len:
                pad_n = global_len - len(c["mean"])
                c["mean"] = np.concatenate([c["mean"], np.full(pad_n, c["mean"][-1])])
                c["ci95"] = np.concatenate([c["ci95"], np.full(pad_n, c["ci95"][-1])])
                c["epochs"] = np.arange(global_len)

    # 1. Final-metric bar chart in exact 6-variant paper palette
    with plt.rc_context(_safe_rc(RC_PARAMS)):
        fig, ax = plt.subplots(figsize=(8.0, 5.0))
        x = np.arange(len(ABLATION_ORDER))
        ax.bar(x, means, yerr=ci95s, capsize=5, color=ABLATION_COLORS, edgecolor="black", linewidth=0.8)
        if random_guess is not None:
            ax.axhline(random_guess, color="gray", linestyle="--", linewidth=1.2, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(ABLATION_LABELS, rotation=20, ha="right", fontsize=17)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", alpha=0.3)
        save_fig_both(fig, stem)

    # 2. Paper Fig. 6 epoch learning curves (exact plot_epoch_curves_with_stats + zoom inset)
    if curves_by_v:
        with plt.rc_context(_safe_rc(RC_PARAMS)):
            fig, ax = plt.subplots(figsize=(8.6, 4.9))
            plot_epoch_curves_with_stats(
                ax,
                curves_by_v,
                ABLATION_COLORS,
                labels=list(curves_by_v.keys()),
                ylabel=ylabel.replace("Test", "Val"),
                xlabel="Epoch",
                ylim=ylim,
                title=title,
                max_epoch=max_epoch,
                legend_fontsize=10.5,
                random_guess=random_guess,
                legend_loc="lower left",
            )
            add_zoom_inset(ax, curves_by_v, ABLATION_COLORS, tail_fraction=0.25)
            save_fig_both(fig, f"{stem}_epochs")

    return table


def plot_scaling(subdir, title, ylabel, ylim, stem, *, use_r2=False):
    """Uses experiments/sweeps/sweep_common.plot_scalar_sweep (black line + 95% CI, log-x N)."""
    rows = load_summaries(os.path.join(P4_ROOT, subdir))
    if not rows:
        return None
    by_n = defaultdict(list)
    for r in rows:
        by_n[int(r["num_hidden"])].append(r)

    scale = 0.01 if use_r2 else 1.0
    ns = sorted(by_n.keys())
    summary_rows, table = [], []
    for N in ns:
        rs = by_n[N]
        ok = [r for r in rs if r["status"] == "ok"]
        vm, vs, _, _ = mean_std_ci95([r["best_val_metric_pct"] for r in ok])
        tm, ts, tci, n = mean_std_ci95([r["test_at_best_val_pct"] for r in ok])
        table.append({
            "N": N, "ok": len(ok), "total": len(rs),
            "val_mean": vm, "val_sd": vs, "test_mean": tm, "test_sd": ts,
        })
        if n > 0:
            summary_rows.append({"num_hidden": N, "mean": tm * scale, "ci95": tci * scale})

    with plt.rc_context(_safe_rc(RC_PARAMS)):
        fig, ax = plt.subplots(figsize=(7.4, 4.6))
        plot_scalar_sweep(
            ax,
            summary_rows,
            "num_hidden",
            "black",
            ylabel,
            xlabel=r"$N$ (hidden units)",
            ylim=ylim,
            title=title,
            legend=True,
        )
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns], fontsize=16)
        if use_r2:
            ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        save_fig_both(fig, stem)
    return table


def run_readout_figures(device):
    """Regenerates Fig. 7b & Fig. 10 (sMNIST N=16 rk4_h1) and Fig. 7c (MG H=25 N=50 rk4_h1)
    using utils/plotting_utils/readout_state.py.
    """
    from analysis.readout_state_analysis import load_imdb_examples, load_smnist_examples
    from training.train_imdb import DATA_DIR as IMDB_DATA_DIR, SLONWithEmbedding, load_imdb_data
    from training.train_mackey_glass import build_dataloaders as build_mg_loaders
    from utils.device import seed_all
    from utils.model_factory import build_oscillator
    from utils.plotting_utils.readout_state import plot_all_readout_analysis, trace_readout_states

    imdb_ckpt = os.path.join(P4_ROOT, "fig4a_imdb_n9_map", "imdb_n9_lamneg0p10_grneg0p10_s0", "checkpoint_best.pt")
    if os.path.isfile(imdb_ckpt):
        seed_all(1, device)
        cache_dir = os.path.join(IMDB_DATA_DIR, "imdb_cache")
        vocab, _, _ = load_imdb_data(cache_dir, 2, 175, force_reprocess=False)
        pad_idx = vocab.word2idx["<pad>"]
        model = SLONWithEmbedding(
            len(vocab), 100, 9, 2, 1.0, 0.04, 2.0 * math.pi / 175.0, 0.01, pad_idx,
            dropout=0.3, lambda_param=-0.10, gamma_real=-0.10, gamma_imag=0.0,
            dynamics="sl", use_tanh=True, integrator="rk4", substeps=1,
        ).to(device)
        model.load_state_dict(torch.load(imdb_ckpt, map_location=device, weights_only=True))
        kwargs = {"max_len": 175, "min_freq": 2}
        inputs, labels, _, review_extras = load_imdb_examples(model, kwargs, n_per_class=400, seed=1, device=device, cache_dir=cache_dir)
        traced = trace_readout_states(model.slon, inputs, batch_size=64)
        payload = {
            **traced, "labels": labels, "targets": None,
            "h2o_weight": model.slon.h2o.weight.detach().cpu().numpy(),
            "h2o_bias": model.slon.h2o.bias.detach().cpu().numpy(),
            **(review_extras or {}),
        }
        out_dir = os.path.join(P4_ROOT, "fig7a_imdb_readout")
        summary = plot_all_readout_analysis(payload, out_dir, "imdb", seed=1)
        np.savez_compressed(os.path.join(out_dir, "readout_states.npz"), **traced, labels=labels)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[READOUT] Saved IMDb Fig. 7a -> {out_dir}", flush=True)

    smnist_ckpt = os.path.join(P4_ROOT, "fig7b_smnist_n16_ckpt", "smnist_N016_lampos0p00_rk4_h1_s0", "checkpoint_best.pt")
    if not os.path.isfile(smnist_ckpt):
        smnist_ckpt = os.path.join(P4_ROOT, "fig5b_smnist_scaling", "smnist_N016_lampos0p00_rk4_h1_s0", "checkpoint_best.pt")
    if os.path.isfile(smnist_ckpt):
        seed_all(1, device)
        model = build_oscillator(
            "sl", 1, 16, 10, 1.0, 0.04, 2.0 * math.pi / 28.0, 0.01,
            lambda_param=0.0, gamma_real=-0.10, gamma_imag=0.0, use_tanh=True, integrator="rk4", substeps=1,
        ).to(device)
        model.load_state_dict(torch.load(smnist_ckpt, map_location=device, weights_only=True))
        inputs, labels, _ = load_smnist_examples(n_per_class=80, seed=1, shuffle=False, device=device)
        traced = trace_readout_states(model, inputs, batch_size=32)
        payload = {
            **traced, "labels": labels, "targets": None,
            "h2o_weight": model.h2o.weight.detach().cpu().numpy(),
            "h2o_bias": model.h2o.bias.detach().cpu().numpy(),
            "input_windows": inputs.detach().cpu().numpy()[:, :, 0], "mg_delay": 25,
        }
        out_dir = os.path.join(P4_ROOT, "fig7b_smnist_readout")
        summary = plot_all_readout_analysis(payload, out_dir, "smnist", seed=1)
        np.savez_compressed(os.path.join(out_dir, "readout_states.npz"), **traced, labels=labels)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[READOUT] Saved sMNIST Fig. 7b & Fig. 10 -> {out_dir}", flush=True)

    mg_ckpt = os.path.join(REV_ROOT, "task_1c_mg_h25_lambda", "mg_h25_rk4_h1_lamneg0p05_s0", "checkpoint_best.pt")
    if os.path.isfile(mg_ckpt):
        seed_all(1, device)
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
            if sum(x.size(0) for x in xs) >= 600:
                break
        X = torch.cat(xs, dim=0)[:600].permute(1, 0, 2).to(device)
        Y = np.concatenate(ys)[:600]
        labels = np.digitize(Y, np.quantile(Y, [0.25, 0.5, 0.75])).astype(np.int64)
        traced = trace_readout_states(model, X, batch_size=64)
        payload = {
            **traced, "labels": labels, "targets": Y.astype(np.float64),
            "h2o_weight": model.h2o.weight.detach().cpu().numpy(),
            "h2o_bias": model.h2o.bias.detach().cpu().numpy(),
            "input_windows": X.detach().cpu().numpy()[:, :, 0], "mg_delay": 25,
        }
        out_dir = os.path.join(P4_ROOT, "fig7c_mg_h25_readout")
        summary = plot_all_readout_analysis(payload, out_dir, "mackey_glass", seed=1)
        np.savez_compressed(os.path.join(out_dir, "readout_states.npz"), **traced, labels=labels, targets=Y)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
        print(f"[READOUT] Saved MG H=25 Fig. 7c -> {out_dir}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--readout", action="store_true", help="Also regenerate Fig. 7b/c & Fig. 10 readout plots")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = p.parse_args()

    setup_paper_style()
    os.makedirs(P4_ROOT, exist_ok=True)
    data_out = {}
    md = ["# Phase 4 — Final Paper-Consistent `rk4_h1` Results & Replacement Figures\n"]

    # Table I sMNIST N=128 lam=0.00
    t1_smnist = load_summaries(os.path.join(P4_ROOT, "table1_smnist_n128_lam0"))
    if t1_smnist:
        ok = [r for r in t1_smnist if r["status"] == "ok"]
        vm, vs, _, _ = mean_std_ci95([r["best_val_metric_pct"] for r in ok])
        tm, ts, _, _ = mean_std_ci95([r["test_at_best_val_pct"] for r in ok])
        data_out["table1_smnist_n128_lam0"] = {"ok": len(ok), "total": len(t1_smnist), "val_mean": vm, "val_sd": vs, "test_mean": tm, "test_sd": ts}
        md.append("## Table I — sMNIST Headline ($N=128, \\lambda=0.00$, `rk4_h1`)")
        md.append(f"- Completed: **{len(ok)}/{len(t1_smnist)}** | Val: **{vm:.2f} ± {vs:.2f}%** | Test: **{tm:.2f} ± {ts:.2f}%**\n")

    # Fig. 4b & 4d 2D regime maps (exact lga_heatmaps._save_summary_heatmap style, diverged=black)
    pct = r"$\%$" if shutil.which("latex") is not None else "%"
    r4a = plot_regime_map("fig4a_imdb_map", "imdb", "fig4a_imdb_regime_map_rk4", f"Test Accuracy ({pct})")
    if r4a:
        data_out["fig4a_imdb_map"] = r4a
        md.append("## Fig. 4a — IMDb 2D Regime Map (`rk4_h1`, $N=50$)")
        md.append(f"- Completed: **{r4a['n_total']}/363** ({r4a['n_ok']} ok, {r4a['n_diverged']} diverged) | Peak test acc: **{r4a['best_val_pct']:.2f}%**\n")

    r4a_n9 = plot_regime_map("fig4a_imdb_n9_map", "imdb", "fig4a_imdb_n9_regime_map_rk4", f"Test Accuracy ({pct})")
    if r4a_n9:
        data_out["fig4a_imdb_n9_map"] = r4a_n9
        md.append("## Fig. 4a (N=9) — IMDb 2D Regime Map (`rk4_h1`, $N=9$)")
        md.append(f"- Completed: **{r4a_n9['n_total']}/363** ({r4a_n9['n_ok']} ok, {r4a_n9['n_diverged']} diverged) | Peak test acc: **{r4a_n9['best_val_pct']:.2f}%**\n")

    r4b = plot_regime_map("fig4b_smnist_map", "smnist", "fig4b_smnist_regime_map_rk4", f"Test Accuracy ({pct})")
    if r4b:
        data_out["fig4b_smnist_map"] = r4b
        md.append("## Fig. 4b — sMNIST 2D Regime Map (`rk4_h1`)")
        md.append(f"- Completed: **{r4b['n_total']}/363** ({r4b['n_ok']} ok, {r4b['n_diverged']} diverged) | Peak test acc: **{r4b['best_val_pct']:.2f}%**\n")

    r4c = plot_regime_map("fig4c_mg_h1_map", "mg", "fig4c_mg_h1_regime_map_rk4", f"Test $R^2$ ({pct})")
    if r4c:
        data_out["fig4c_mg_h1_map"] = r4c
        md.append("## Fig. 4c — Mackey-Glass $H=1$ 2D Regime Map (`rk4_h1`, `strict_windows=True`)")
        md.append(f"- Completed: **{r4c['n_total']}/363** ({r4c['n_ok']} ok, {r4c['n_diverged']} diverged) | Peak test $R^2$: **{r4c['best_val_pct']:.2f}%**\n")

    r4d = plot_regime_map("fig4d_mg_h25_map", "mg", "fig4d_mg_h25_regime_map_rk4", f"Test $R^2$ ({pct})")
    if r4d:
        data_out["fig4d_mg_h25_map"] = r4d
        md.append("## Fig. 4d — Mackey-Glass $H=25$ 2D Regime Map (`rk4_h1`, `strict_windows=True`)")
        md.append(f"- Completed: **{r4d['n_total']}/363** ({r4d['n_ok']} ok, {r4d['n_diverged']} diverged) | Peak test $R^2$: **{r4d['best_val_pct']:.2f}%**\n")

    # Fig. 6b & 6d Nonlinearity Ablations (bar + paper epoch curves)
    r6b = plot_ablation(
        os.path.join(REV_ROOT, "task_1c_smnist_ablation"),
        r"sMNIST ($\lambda=-0.05$, RK4)",
        f"Test accuracy ({pct})", (10, 102), 10.0, "fig6b_smnist_ablation_rk4_paper",
        use_r2=False, max_epoch=20,
    )
    if r6b:
        data_out["fig6b_smnist_ablation"] = r6b

    r6d = plot_ablation(
        os.path.join(P4_ROOT, "fig6d_mg_h25_ablation"),
        r"Mackey-Glass $H=25$ ($\lambda=-0.05$, RK4)",
        r"Test $R^2$", (0.0, 1.03), 0.0, "fig6d_mg_h25_ablation_rk4",
        use_r2=True, max_epoch=50,
    )
    if r6d:
        data_out["fig6d_mg_h25_ablation"] = r6d
        md.append("## Fig. 6d — Mackey-Glass $H=25$ Nonlinearity Ablation (`rk4_h1`, `strict_windows=True`)\n")
        md.append("| Variant | Seeds | Val $R^2$ (%) | Test $R^2$ (%) |")
        md.append("| :--- | :---: | :---: | :---: |")
        for row in r6d:
            md.append(f"| {row['variant']} | {row['ok']}/{row['total']} | {row['val_mean']:.2f} ± {row['val_sd']:.2f} | **{row['test_mean']:.2f} ± {row['test_sd']:.2f}** |")
        md.append("")

    # Fig. 5b & 5d Scaling (exact sweep_common.plot_scalar_sweep style)
    r5b = plot_scaling(
        "fig5b_smnist_scaling", r"sMNIST ($\lambda=0.00$, RK4)",
        f"Test accuracy ({pct})", (10.0, 102.0), "fig5b_smnist_scaling_rk4", use_r2=False,
    )
    if r5b:
        data_out["fig5b_smnist_scaling"] = r5b
        md.append("## Fig. 5b — sMNIST Scaling (`rk4_h1`, $\\lambda=0.00$)\n")
        md.append("| $N$ | Seeds | Val Acc (%) | Test Acc (%) |")
        md.append("| :---: | :---: | :---: | :---: |")
        for row in r5b:
            md.append(f"| {row['N']} | {row['ok']}/{row['total']} | {row['val_mean']:.2f} ± {row['val_sd']:.2f} | **{row['test_mean']:.2f} ± {row['test_sd']:.2f}** |")
        md.append("")

    r5d = plot_scaling(
        "fig5d_mg_h25_scaling", r"Mackey-Glass $H=25$ ($\lambda=-0.05$, RK4)",
        r"Test $R^2$", (0.0, 1.03), "fig5d_mg_h25_scaling_rk4", use_r2=True,
    )
    if r5d:
        data_out["fig5d_mg_h25_scaling"] = r5d
        md.append("## Fig. 5d — Mackey-Glass $H=25$ Scaling & Table I $N=128$ (`rk4_h1`, $\\lambda=-0.05$)\n")
        md.append("| $N$ | Seeds | Val $R^2$ (%) | Test $R^2$ (%) |")
        md.append("| :---: | :---: | :---: | :---: |")
        for row in r5d:
            md.append(f"| {row['N']} | {row['ok']}/{row['total']} | {row['val_mean']:.2f} ± {row['val_sd']:.2f} | **{row['test_mean']:.2f} ± {row['test_sd']:.2f}** |")
        md.append("")

    with open(os.path.join(P4_ROOT, "data_tables.json"), "w") as f:
        json.dump(data_out, f, indent=2)
    with open(os.path.join(P4_ROOT, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[PHASE4] Updated {os.path.join(P4_ROOT, 'summary.md')} & data_tables.json", flush=True)

    if args.readout:
        from utils.device import resolve_device
        run_readout_figures(resolve_device(args.device))


if __name__ == "__main__":
    main()
