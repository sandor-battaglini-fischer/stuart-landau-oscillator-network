"""Phase 6 — 2D Regime Maps across Network Sizes N in {1, 2, 4, 9, 50} for all 4 tasks (rk4_h1).

Protocol (identical to Fig. 4 / Table V, 3 seeds):
  - Grid: lambda in [-0.5, 0.5] (step 0.1, 11 vals) x gamma_real in [-0.10, 0.10] (step 0.02, 11 vals)
  - gamma_imag = 0.0, alpha = 0.04, epochs = 25, rk4_h1, seeds = [0, 1, 2] (363 runs per map)
  - MG H=1 and H=25 use strict_windows=True

Automatically reuses completed Phase 4 directories for N=50 (all 4 tasks) and IMDb N=9.
Saves all new runs, npz grids, summary.md, individual paper-style heatmaps, and a 4x5 overview
figure under results/prx_revision/phase6_regime_maps_by_N/.
"""
import argparse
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

from analysis.prx_revision.phase2_train_runner import run_one
from analysis.prx_revision.phase4_paper_runner import GRID_GREAL, GRID_LAM, OMEGA_SMNIST, _tag, run_imdb_one
from experiments.grid_search.lga_heatmaps import (
    SUMMARY_RC,
    _draw_zero_parameter_lines,
    _param_grid_edges,
    _save_summary_heatmap,
    make_task_cmap,
)
from utils.device import resolve_device

P4_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase4_paper_figures")
P6_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase6_regime_maps_by_N")
PLOTS_DIR = os.path.join(P6_ROOT, "plots")

TASKS = ["imdb", "smnist", "mg_h1", "mg_h25"]
NS = [1, 2, 4, 9, 50]
OMEGA_IMDB = 2.0 * math.pi / 175.0

EXISTING_DIRS = {
    ("imdb", 50): os.path.join(P4_ROOT, "fig4a_imdb_map"),
    ("imdb", 9): os.path.join(P4_ROOT, "fig4a_imdb_n9_map"),
    ("smnist", 50): os.path.join(P4_ROOT, "fig4b_smnist_map"),
    ("mg_h1", 50): os.path.join(P4_ROOT, "fig4c_mg_h1_map"),
    ("mg_h25", 50): os.path.join(P4_ROOT, "fig4d_mg_h25_map"),
}


def map_dir(task, N):
    if (task, N) in EXISTING_DIRS:
        return EXISTING_DIRS[(task, N)]
    return os.path.join(P6_ROOT, f"{task}_N{N}")


def get_specs(task, N):
    out_base = map_dir(task, N)
    specs = []
    for seed in (0, 1, 2):
        for lam in GRID_LAM:
            for gr in GRID_GREAL:
                rid = f"{task}_N{N}_lam{_tag(lam)}_gr{_tag(gr)}_s{seed}"
                if task == "imdb":
                    specs.append(dict(
                        run_id=rid, out_dir=os.path.join(out_base, rid), task="imdb",
                        dynamics="sl", use_tanh=True, num_hidden=N, max_len=175, embed_dim=100,
                        lam=lam, omega=OMEGA_IMDB, alpha=0.04, gamma_real=gr, gamma_imag=0.0,
                        lr=1e-3, weight_decay=0.05, dropout=0.3, batch_size=64,
                        epochs=25, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                    ))
                elif task == "smnist":
                    specs.append(dict(
                        run_id=rid, out_dir=os.path.join(out_base, rid), task="smnist", condition="A_orig",
                        dynamics="sl", use_tanh=True, num_hidden=N, lam=lam, omega=OMEGA_SMNIST,
                        alpha=0.04, gamma_real=gr, gamma_imag=0.0, lr=1e-2, batch_size=64,
                        epochs=25, patience=5, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                    ))
                elif task in ("mg_h1", "mg_h25"):
                    H = 1 if task == "mg_h1" else 25
                    specs.append(dict(
                        run_id=rid, out_dir=os.path.join(out_base, rid), task="mg_h25",
                        dynamics="sl", use_tanh=True, num_hidden=N, input_length=50, horizon=H, strict_windows=True,
                        lam=lam, omega=0.15, alpha=0.04, gamma_real=gr, gamma_imag=0.0, lr=1e-2, batch_size=64,
                        epochs=25, patience=10, integrator_key="rk4_h1", integrator="rk4", h=1.0, K=1, seed=seed,
                    ))
                else:
                    raise ValueError(task)
    return specs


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


def _load_grid(task, N):
    mdir = map_dir(task, N)
    paths = sorted(glob.glob(os.path.join(mdir, "*", "run_summary.json")))
    if not paths:
        return None
    cell_vals = defaultdict(list)
    n_ok, n_div = 0, 0
    for p in paths:
        r = json.load(open(p))
        lam = round(float(r["lam"]), 2)
        gr = round(float(r["gamma_real"]), 2)
        if lam not in GRID_LAM or gr not in GRID_GREAL:
            continue
        i = GRID_GREAL.index(gr)
        j = GRID_LAM.index(lam)
        if r.get("status") == "ok" and r.get("test_at_best_val_pct") is not None:
            cell_vals[(i, j)].append(max(0.0, float(r["test_at_best_val_pct"])))
            n_ok += 1
        else:
            cell_vals[(i, j)].append(0.0)
            n_div += 1
    grid = np.full((len(GRID_GREAL), len(GRID_LAM)), np.nan, dtype=float)
    grid_sd = np.full((len(GRID_GREAL), len(GRID_LAM)), np.nan, dtype=float)
    grid_n = np.zeros((len(GRID_GREAL), len(GRID_LAM)), dtype=int)
    for (i, j), vals in cell_vals.items():
        grid[i, j] = float(np.mean(vals))
        grid_sd[i, j] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        grid_n[i, j] = len(vals)
    np.savez_compressed(
        os.path.join(mdir, "regime_map_grid.npz"),
        lams=np.array(GRID_LAM), gamma_reals=np.array(GRID_GREAL),
        grid=grid, grid_sd=grid_sd, grid_n=grid_n,
    )
    return grid, len(paths), n_ok, n_div


def plot_all(grid_only=False):
    os.makedirs(PLOTS_DIR, exist_ok=True)
    pct = r"$\%$" if shutil.which("latex") is not None else "%"
    task_meta = {
        "imdb": ("imdb", "IMDb", f"Test Acc. ({pct})", 50.0, 1.0),
        "smnist": ("smnist", "sMNIST", f"Test Acc. ({pct})", 10.0, 1.0),
        "mg_h1": ("mg", r"MG $H=1$", f"Test $R^2$ ({pct})", 0.0, 100.0),
        "mg_h25": ("mg", r"MG $H=25$", f"Test $R^2$ ({pct})", 0.0, 100.0),
    }

    grids = {}
    md = ["# Phase 6 — 2D Regime Maps Across Network Size $N \\in \\{1, 2, 4, 9, 50\\}$ (`rk4_h1`, 3 Seeds)\n"]
    md.append("| Task | $N$ | Runs | OK | Diverged | Peak Cell Mean (%) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    with plt.rc_context(_safe_rc(SUMMARY_RC)):
        for task in TASKS:
            cmap_key, tlabel, mlabel, chance, scale = task_meta[task]
            for N in NS:
                res = _load_grid(task, N)
                if res is None:
                    md.append(f"| {tlabel} | {N} | 0/363 | 0 | 0 | — |")
                    continue
                grid, n_tot, n_ok, n_div = res
                grids[(task, N)] = grid
                valid = grid[np.isfinite(grid)]
                peak = float(np.nanmax(valid)) if valid.size else float("nan")
                md.append(f"| {tlabel} | {N} | {n_tot}/363 | {n_ok} | {n_div} | **{peak:.2f}** |")

                if not grid_only:
                    # Individual paper-style heatmap
                    stem = f"{task}_N{N}_regime_map_rk4"
                    _save_summary_heatmap(
                        grid,
                        "lambda",
                        "gamma_real",
                        GRID_LAM,
                        GRID_GREAL,
                        Path(PLOTS_DIR) / f"{stem}.png",
                        task_name=cmap_key,
                        chance_level=chance,
                        scale=scale,
                        metric_label=mlabel,
                        title_suffix=rf"$N={N}$",
                        omega=None,
                    )

    # Master 4 x 5 overview grid (rows = tasks, cols = N in [1, 2, 4, 9, 50])
    rc_grid = _safe_rc(SUMMARY_RC)
    rc_grid.update({"font.size": 32, "axes.titlesize": 42, "axes.labelsize": 36,
                    "xtick.labelsize": 29, "ytick.labelsize": 29})
    with plt.rc_context(rc_grid):
        fig, axes = plt.subplots(len(TASKS), len(NS), figsize=(21.5, 18.0), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.14, h_pad=0.14, wspace=0.06, hspace=0.06)
        x_edges = _param_grid_edges(GRID_LAM)
        y_edges = _param_grid_edges(GRID_GREAL)
        for ri, task in enumerate(TASKS):
            cmap_key, tlabel, mlabel, _, _ = task_meta[task]
            cmap, norm = make_task_cmap(cmap_key, vmax=100.0)
            last_im = None
            for ci, N in enumerate(NS):
                ax = axes[ri, ci]
                ax.grid(False)
                grid = grids.get((task, N))
                if grid is None:
                    ax.set_facecolor("#f5f5f5")
                    ax.text(0.5, 0.5, "Pending", ha="center", va="center", transform=ax.transAxes, fontsize=28)
                else:
                    data = np.ma.array(grid, mask=np.isnan(grid))
                    last_im = ax.pcolormesh(x_edges, y_edges, data, cmap=cmap, norm=norm, shading="flat")
                    _draw_zero_parameter_lines(ax, GRID_LAM, GRID_GREAL, color="white", linewidth=2.2)
                ax.set_xticks([-0.5, 0.0, 0.5])
                ax.set_yticks([-0.1, 0.0, 0.1])
                if ri == 0:
                    ax.set_title(rf"$N = {N}$", fontsize=42, pad=14)
                if ri == len(TASKS) - 1:
                    ax.set_xticklabels(["-0.5", "0", "0.5"], fontsize=29)
                    ax.set_xlabel(r"$\lambda$", fontsize=38, labelpad=8)
                else:
                    ax.set_xticklabels([])
                if ci == 0:
                    ax.set_yticklabels(["-0.1", "0", "0.1"], fontsize=29)
                    ax.set_ylabel(f"{tlabel}\n" + r"$\gamma_{\mathrm{real}}$", fontsize=34, labelpad=10)
                else:
                    ax.set_yticklabels([])
            if last_im is not None:
                cbar = fig.colorbar(last_im, ax=axes[ri, :], fraction=0.022, pad=0.015)
                cbar.set_ticks([0, 50, 100])
                cbar.set_label(mlabel, fontsize=32, labelpad=10)
                cbar.ax.tick_params(labelsize=28)
        fig.savefig(os.path.join(PLOTS_DIR, "all_tasks_vs_N_regime_maps_rk4.png"), dpi=220, bbox_inches="tight", transparent=True)
        plt.close(fig)

    with open(os.path.join(P6_ROOT, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[PHASE6] Updated summary & plots -> {PLOTS_DIR}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=TASKS)
    p.add_argument("--num-hidden", type=int, choices=NS)
    p.add_argument("--task-idx", type=int, default=None)
    p.add_argument("--plot", action="store_true")
    p.add_argument("--grid-only", action="store_true")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = p.parse_args()

    if "TORCH_NUM_THREADS" in os.environ:
        torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
    if args.plot:
        plot_all(grid_only=args.grid_only)
        return
    specs = get_specs(args.task, args.num_hidden)
    if args.task_idx is None or args.task_idx < 0 or args.task_idx >= len(specs):
        raise ValueError(f"--task-idx must be in [0, {len(specs) - 1}]")
    spec = specs[args.task_idx]
    dev = resolve_device(args.device)
    if spec["task"] == "imdb":
        run_imdb_one(spec, dev)
    else:
        run_one(spec, dev)


if __name__ == "__main__":
    main()
