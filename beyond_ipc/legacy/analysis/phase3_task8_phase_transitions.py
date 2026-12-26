"""Phase 3 / Task 8 — Dense 2D Phase-Transition Grids (Option 1 + Option 2).

Grid 1 (Option 1): Dense (delay D, lambda) performance heatmaps for:
  - Linear delayed-cue recall:    y = a
  - Nonlinear delayed-cue recall: y = sqrt(3) * a * b
  10 log-spaced delays x 13 lambdas x 2 tasks = 260 runs.

Grid 2 (Option 2): Dense (delay D, nonlinearity eta) task-space phase diagram
  generalizing Inubushi & Yoshimura (2017) Fig. 2(a)/4(a) across the Hopf bifurcation:
  y = ((1 - eta) * a + eta * sqrt(3) * a * b) / sqrt((1 - eta)^2 + eta^2)
  8 log-spaced delays x 7 eta values x 7 lambdas = 392 runs.

Outputs:
  - results/prx_revision/task8_phase_transitions/summary.md
  - results/prx_revision/figures_png/16_delay_lambda_phase_transition.png
  - results/prx_revision/figures_png/17_task_space_phase_diagram.png
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import PALETTE, paper_rc, save_prx_figure
from experiments.grid_search.lga_heatmaps import _param_grid_edges, make_task_cmap
from training.train_mackey_glass import make_scheduler as make_mg_scheduler
from utils.device import resolve_device, seed_all
from utils.model_factory import build_oscillator

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
OUT_BASE = os.path.join(REV_ROOT, "task8_phase_transitions")
FIG16_PNG = os.path.join(REV_ROOT, "figures_png", "16_delay_lambda_phase_transition.png")
FIG17_PNG = os.path.join(REV_ROOT, "figures_png", "17_task_space_phase_diagram.png")

OMEGA = 2.0 * math.pi / 28.0

# Grid 1: (D, lambda) for pure linear (eta=0) and pure nonlinear (eta=1)
G1_DELAYS = [10, 15, 22, 32, 46, 68, 100, 145, 210, 300]
G1_LAMS = [-0.40, -0.30, -0.22, -0.15, -0.10, -0.05, -0.02, 0.00, 0.02, 0.05, 0.10, 0.20, 0.35]

# Grid 2: (D, eta) task-space phase diagram
G2_DELAYS = [10, 18, 30, 50, 80, 130, 200, 300]
G2_ETAS = [0.00, 0.17, 0.33, 0.50, 0.67, 0.83, 1.00]
G2_LAMS = [-0.30, -0.15, -0.07, -0.02, 0.00, 0.10, 0.30]


def r2_pct(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=np.float64).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot <= 0.0:
        return 0.0
    return 100.0 * float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot)


def make_blended_cue_loaders(delay, eta, seed=0, n_train=1600, n_val=400, n_test=400, batch_size=128):
    """Delayed-cue task with continuous nonlinearity blend eta in [0, 1]."""
    rng = np.random.default_rng(9000 + 31 * delay + int(round(100 * eta)) + seed)
    T = max(50, delay + 25)
    n_tot = n_train + n_val + n_test
    u = rng.normal(0.0, 0.05, size=(n_tot, T, 1)).astype(np.float32)
    a = rng.uniform(-1.0, 1.0, size=(n_tot, 1)).astype(np.float32)
    b = rng.uniform(-1.0, 1.0, size=(n_tot, 1)).astype(np.float32)

    t1_end = T - delay
    t1_start = max(0, t1_end - 10)
    u[:, t1_start:t1_end, 0] += a
    u[:, T - 12 : T - 2, 0] += b

    norm = math.sqrt((1.0 - eta) ** 2 + eta ** 2)
    y = (((1.0 - eta) * a + eta * (math.sqrt(3.0) * a * b)) / norm).astype(np.float32)

    def make_dl(sl, shuffle):
        return DataLoader(TensorDataset(torch.from_numpy(u[sl]), torch.from_numpy(y[sl])),
                          batch_size=batch_size, shuffle=shuffle)

    return (
        make_dl(slice(0, n_train), True),
        make_dl(slice(n_train, n_train + n_val), False),
        make_dl(slice(n_train + n_val, n_tot), False),
    )


def get_specs():
    specs = []
    # Grid 1: 260 runs
    for eta, etag in ((0.0, "lin"), (1.0, "nl")):
        for D in G1_DELAYS:
            for lam in G1_LAMS:
                ltag = f"{lam:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")
                rid = f"g1_{etag}_D{D:03d}_lam{ltag}"
                specs.append(dict(run_id=rid, grid="g1", etag=etag, delay=D, eta=eta, lam=lam, seed=0))

    # Grid 2: 392 runs
    for D in G2_DELAYS:
        for eta in G2_ETAS:
            etag = f"e{int(round(100 * eta)):03d}"
            for lam in G2_LAMS:
                ltag = f"{lam:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")
                rid = f"g2_D{D:03d}_{etag}_lam{ltag}"
                specs.append(dict(run_id=rid, grid="g2", etag=etag, delay=D, eta=eta, lam=lam, seed=0))
    return specs


def run_one(spec, device):
    out_dir = os.path.join(OUT_BASE, spec["run_id"])
    summary_path = os.path.join(out_dir, "run_summary.json")
    if os.path.isfile(summary_path):
        return

    os.makedirs(out_dir, exist_ok=True)
    seed_all(spec["seed"], device)
    t0 = time.perf_counter()

    train_loader, val_loader, test_loader = make_blended_cue_loaders(
        spec["delay"], spec["eta"], seed=spec["seed"],
    )
    model = build_oscillator(
        "sl", 1, 50, 1, 1.0, 0.04, OMEGA, 0.01,
        lambda_param=spec["lam"], gamma_real=-0.10, gamma_imag=0.0,
        use_tanh=True, integrator="rk4", substeps=1,
    ).to(device)
    epochs, patience = 25, 8
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, weight_decay=1e-5)
    scheduler = make_mg_scheduler(optimizer, argparse.Namespace(epochs=epochs, lr_decay_power=1.0, min_lr_ratio=0.0))

    @torch.no_grad()
    def evaluate(loader):
        model.eval()
        preds, targets = [], []
        for inp, tgt in loader:
            out = model(inp.to(device).permute(1, 0, 2))["output"]
            if not torch.isfinite(out).all():
                return float("nan")
            preds.append(out.cpu().numpy().reshape(-1))
            targets.append(tgt.numpy().reshape(-1))
        return r2_pct(np.concatenate(targets), np.concatenate(preds))

    best_val, best_state, patience_c, status = -float("inf"), None, 0, "ok"
    for ep in range(epochs):
        model.train()
        diverged = False
        for inp, tgt in train_loader:
            optimizer.zero_grad()
            out = model(inp.to(device).permute(1, 0, 2))["output"]
            loss = loss_fn(out, tgt.to(device))
            if not torch.isfinite(loss):
                diverged = True
                break
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if not torch.isfinite(gn):
                diverged = True
                break
            optimizer.step()
        if diverged:
            status = "diverged"
            break
        val_r2 = evaluate(val_loader)
        if not np.isfinite(val_r2):
            status = "diverged"
            break
        scheduler.step()
        if val_r2 > best_val:
            best_val, patience_c = val_r2, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_c += 1
        if patience_c >= patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        test_r2 = evaluate(test_loader)
    else:
        test_r2 = float("nan")

    summary = {
        **spec,
        "status": status,
        "best_val_r2_pct": round(best_val, 4) if np.isfinite(best_val) else None,
        "test_at_best_val_pct": round(test_r2, 4) if np.isfinite(test_r2) else None,
        "total_seconds": round(time.perf_counter() - t0, 2),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)


def _log_edges(vals):
    lv = np.log10(np.asarray(vals, dtype=float))
    mids = 0.5 * (lv[:-1] + lv[1:])
    first = lv[0] - (mids[0] - lv[0])
    last = lv[-1] + (lv[-1] - mids[-1])
    return 10.0 ** np.concatenate([[first], mids, [last]])


def analyze():
    os.makedirs(OUT_BASE, exist_ok=True)
    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_BASE, "*", "run_summary.json")))]
    g1_map = {}
    g2_map = {}
    for r in rows:
        if r.get("status") != "ok" or r.get("test_at_best_val_pct") is None:
            continue
        val = max(0.0, float(r["test_at_best_val_pct"]))
        if r["grid"] == "g1":
            g1_map[(r["etag"], int(r["delay"]), round(float(r["lam"]), 2))] = val
        elif r["grid"] == "g2":
            g2_map[(int(r["delay"]), round(float(r["eta"]), 2), round(float(r["lam"]), 2))] = val

    # ---- Figure 16 (Option 1): Side-by-side (D, lambda) Phase-Transition Heatmaps ----
    rc = paper_rc(**{
        "font.size": 20,
        "axes.titlesize": 22,
        "axes.labelsize": 22,
        "xtick.labelsize": 18,
        "ytick.labelsize": 18,
        "legend.fontsize": 14.5,
        "axes.grid": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
    })
    cmap_mg, norm_mg = make_task_cmap("mg", vmax=100.0)
    x_edges_g1 = _log_edges(G1_DELAYS)
    y_edges_g1 = _param_grid_edges(G1_LAMS)

    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 2, figsize=(17.5, 6.8), sharey=True, constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.12, h_pad=0.12, wspace=0.05)

        tau_dense = np.logspace(np.log10(x_edges_g1[0]), np.log10(x_edges_g1[-1]), 300)
        panels = [
            ("lin", r"(a) Linear Delayed Recall ($y = a$)", 6.5, r"$\lambda = -6.5 / D$"),
            ("nl", r"(b) Nonlinear Delayed Product ($y = \sqrt{3}\,ab$)", 3.2, r"$\lambda = -3.2 / D$"),
        ]
        last_im = None
        for idx, (etag, title, c_val, clbl) in enumerate(panels):
            ax = axes[idx]
            grid = np.full((len(G1_LAMS), len(G1_DELAYS)), np.nan)
            for i, lam in enumerate(G1_LAMS):
                for j, D in enumerate(G1_DELAYS):
                    v = g1_map.get((etag, D, round(lam, 2)))
                    if v is not None:
                        grid[i, j] = v
            last_im = ax.pcolormesh(x_edges_g1, y_edges_g1, np.ma.masked_invalid(grid),
                                    cmap=cmap_mg, norm=norm_mg, shading="flat")
            ax.axhline(0.0, color="white", ls="-", lw=2.0, alpha=0.95)
            lam_c = -c_val / tau_dense
            mask = (lam_c >= y_edges_g1[0]) & (lam_c <= y_edges_g1[-1])
            ax.plot(tau_dense[mask], lam_c[mask], color="white", ls="--", lw=2.6, label=clbl)
            ax.set_xscale("log")
            ax.set_xlim(x_edges_g1[0], x_edges_g1[-1])
            ax.set_ylim(y_edges_g1[0], y_edges_g1[-1])
            ax.set_xticks([10, 20, 50, 100, 200, 300])
            ax.set_xticklabels(["10", "20", "50", "100", "200", "300"])
            ax.set_yticks([-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.35])
            ax.set_xlabel(r"Task delay $D$ (steps)")
            if idx == 0:
                ax.set_ylabel(r"Bifurcation parameter $\lambda$")
            ax.set_title(title, loc="left", pad=10)
            ax.legend(loc="lower right", frameon=True, facecolor="black", framealpha=0.65,
                      edgecolor="white", labelcolor="white", fontsize=15)

        cbar = fig.colorbar(last_im, ax=axes, fraction=0.028, pad=0.018)
        cbar.set_label(r"SL ($N=50$) Test $R^2$ (%)", fontsize=20)
        cbar.set_ticks([0, 25, 50, 75, 100])
        cbar.ax.tick_params(labelsize=17)

        save_prx_figure(fig, os.path.join(OUT_BASE, "delay_lambda_phase_transition.png"), FIG16_PNG)

    # ---- Figure 17 (Option 2): Filled (D, f_NL) Task-Space Phase Diagram ----
    f_nl_vals = [100.0 * (e ** 2) / ((1.0 - e) ** 2 + e ** 2) for e in G2_ETAS]
    x_edges_g2 = _log_edges(G2_DELAYS)
    y_edges_g2 = _param_grid_edges(f_nl_vals)

    grid_lmin = np.full((len(G2_ETAS), len(G2_DELAYS)), np.nan)
    grid_adv = np.full((len(G2_ETAS), len(G2_DELAYS)), np.nan)
    for i, eta in enumerate(G2_ETAS):
        for j, D in enumerate(G2_DELAYS):
            sc = {lam: g2_map[(D, round(eta, 2), round(lam, 2))]
                  for lam in G2_LAMS if (D, round(eta, 2), round(lam, 2)) in g2_map}
            if not sc:
                continue
            best = max(sc.values())
            thresh = 0.90 * best
            lm = max(sc.keys())
            for l in sorted(sc.keys()):
                if sc[l] >= thresh:
                    lm = l
                    break
            grid_lmin[i, j] = lm
            sc_nondec = max((sc[l] for l in sc if l >= 0.0), default=0.0)
            sc_damped = max((sc[l] for l in sc if l <= -0.15), default=0.0)
            grid_adv[i, j] = sc_nondec - sc_damped

    div_cmap = mcolors.LinearSegmentedColormap.from_list(
        "lam_phase", [PALETTE["blue"], (0.95, 0.95, 0.95), PALETTE["red"]], N=256,
    )
    seq_adv = mcolors.LinearSegmentedColormap.from_list(
        "adv_phase", [PALETTE["blue"], (0.95, 0.95, 0.95), PALETTE["red"]], N=256,
    )

    with plt.rc_context(rc):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18.2, 6.8), sharey=True, constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.14, h_pad=0.12, wspace=0.08)

        im1 = ax1.pcolormesh(x_edges_g2, y_edges_g2, np.ma.masked_invalid(grid_lmin),
                             cmap=div_cmap, vmin=-0.30, vmax=0.05, shading="flat")
        ax1.set_xscale("log")
        ax1.set_xlim(x_edges_g2[0], x_edges_g2[-1])
        ax1.set_ylim(y_edges_g2[0], y_edges_g2[-1])
        ax1.set_xticks([10, 20, 50, 100, 200, 300])
        ax1.set_xticklabels(["10", "20", "50", "100", "200", "300"])
        ax1.set_yticks([0, 25, 50, 75, 100])
        ax1.set_xlabel(r"Task delay $D$ (steps)")
        ax1.set_ylabel(r"Task nonlinearity fraction $f_{\mathrm{NL}}$ (%)")
        ax1.set_title(r"(a) Minimum Viable $\lambda_{\min}(D, f_{\mathrm{NL}})$", loc="left", pad=10)
        cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.02)
        cbar1.set_label(r"$\lambda_{\min}$ ($\geq 90\%$ of peak)", fontsize=18)
        cbar1.set_ticks([-0.30, -0.15, -0.05, 0.00])
        cbar1.ax.tick_params(labelsize=16)

        im2 = ax2.pcolormesh(x_edges_g2, y_edges_g2, np.ma.masked_invalid(grid_adv),
                             cmap=seq_adv, vmin=-20.0, vmax=100.0, shading="flat")
        ax2.set_xscale("log")
        ax2.set_xlim(x_edges_g2[0], x_edges_g2[-1])
        ax2.set_xticks([10, 20, 50, 100, 200, 300])
        ax2.set_xticklabels(["10", "20", "50", "100", "200", "300"])
        ax2.set_xlabel(r"Task delay $D$ (steps)")
        ax2.set_title(r"(b) Non-Decaying Advantage $R^2(\lambda \geq 0) - R^2(\lambda \leq -0.15)$", loc="left", pad=10)
        cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.02)
        cbar2.set_label(r"$\Delta R^2$ (pp)", fontsize=18)
        cbar2.set_ticks([0, 25, 50, 75, 100])
        cbar2.ax.tick_params(labelsize=16)

        save_prx_figure(fig, os.path.join(OUT_BASE, "task_space_phase_diagram.png"), FIG17_PNG)

    with open(os.path.join(OUT_BASE, "summary.md"), "w") as f:
        f.write(f"# Phase 3 / Task 8 — Dense Phase-Transition Grids\n\n")
        f.write(f"- Total completed runs: {len(rows)} / {len(get_specs())}\n")
        f.write(f"- Grid 1 (`(D, lambda)`): {len(g1_map)} / 260\n")
        f.write(f"- Grid 2 (`(D, eta)`): {len(g2_map)} / 392\n")
    print(f"[Task8] Analyzed {len(rows)} runs -> {FIG16_PNG} & {FIG17_PNG}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task-idx", type=int, default=None)
    p.add_argument("--analyze", action="store_true")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"])
    args = p.parse_args()

    if "TORCH_NUM_THREADS" in os.environ:
        torch.set_num_threads(int(os.environ["TORCH_NUM_THREADS"]))
    if args.analyze:
        analyze()
        return
    specs = get_specs()
    if args.task_idx is None or args.task_idx < 0 or args.task_idx >= len(specs):
        raise ValueError(f"--task-idx must be in [0, {len(specs) - 1}]")
    run_one(specs[args.task_idx], resolve_device(args.device))


if __name__ == "__main__":
    main()
