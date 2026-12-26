"""Phase 3 / Task 6b — Trained vs. Untrained SLON Information Processing Capacity (IPC).

Loads saved rk4_h1 N=50 checkpoints (gamma_real = -0.10, gamma_imag = 0.0, alpha = 0.04) across
lambda in [-0.5, +0.5] (11 values, 3 seeds each) for:
  - IMDb-trained (fig4a_imdb_map; scalar u(t) projected onto fixed unit direction scaled by RMS embedding norm)
  - Mackey-Glass H=25-trained (fig4d_mg_h25_map; direct scalar u(t))
  - sMNIST-trained (fig4b_smnist_map; direct scalar u(t))
and compares them directly against the untrained SL reservoir (reused from task6_ipc/ipc_results.json).

Outputs:
  - results/prx_revision/task6_ipc/ipc_trained_results.json
  - results/prx_revision/task6_ipc/summary_trained.md
  - results/prx_revision/task6_ipc/slon_ipc_trained_vs_untrained.png
  - results/prx_revision/figures_png/12_slon_ipc_trained_vs_untrained.png
"""
import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision._plot_style import PALETTE, paper_rc, save_prx_figure
from analysis.prx_revision.phase3_task6_ipc import (
    ESP_THRESH,
    T_EVAL,
    T_TOTAL,
    T_WASH,
    build_legendre_targets,
    compute_ipc,
)
from utils.model_factory import build_oscillator

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
P4_ROOT = os.path.join(REV_ROOT, "phase4_paper_figures")
OUT_BASE = os.path.join(REV_ROOT, "task6_ipc")
FIG_PNG = os.path.join(REV_ROOT, "figures_png", "12_slon_ipc_trained_vs_untrained.png")

LAMBDAS_11 = [-0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5]
SEEDS_3 = [0, 1, 2]

TASK_SPECS = [
    ("imdb", "IMDb-Trained", os.path.join(P4_ROOT, "fig4a_imdb_map"), "imdb"),
    ("mg_h25", r"MG $H=25$-Trained", os.path.join(P4_ROOT, "fig4d_mg_h25_map"), "mg_h25"),
    ("smnist", "sMNIST-Trained", os.path.join(P4_ROOT, "fig4b_smnist_map"), "smnist"),
]


def _ltag(lam: float) -> str:
    return f"{lam:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")


@torch.no_grad()
def eval_trained_checkpoint(task_key: str, run_dir: str, seed: int, u: np.ndarray, targets: dict):
    cfg_path = os.path.join(run_dir, "config.json")
    ckpt_path = os.path.join(run_dir, "checkpoint_best.pt")
    if not (os.path.isfile(cfg_path) and os.path.isfile(ckpt_path)):
        return None
    with open(cfg_path) as f:
        cfg = json.load(f)

    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if task_key == "imdb":
        num_input = int(cfg.get("embed_dim", 100))
        num_output = 2
        slon_state = {k[5:]: v for k, v in state.items() if k.startswith("slon.")}
        emb_w = state["embedding.weight"].float()
        emb_rms = float(torch.sqrt((emb_w * emb_w).sum(dim=1).mean()).item())
        rng = np.random.default_rng(7000 + seed)
        direction = rng.normal(0.0, 1.0, size=(num_input,))
        direction /= np.linalg.norm(direction) + 1e-12
        u_in = (u[:, None, None] * (emb_rms * direction[None, None, :])).astype(np.float32)
    else:
        num_input = 1
        num_output = 10 if task_key == "smnist" else 1
        slon_state = state
        u_in = u.astype(np.float32).reshape(T_TOTAL, 1, 1)

    model = build_oscillator(
        "sl", num_input, int(cfg["num_hidden"]), num_output,
        1.0, float(cfg["alpha"]), float(cfg["omega"]), 0.01,
        lambda_param=float(cfg["lam"]),
        gamma_real=float(cfg["gamma_real"]),
        gamma_imag=float(cfg["gamma_imag"]),
        use_tanh=True, integrator="rk4", substeps=1,
    )
    model.load_state_dict(slon_state)
    model.eval()
    u_tensor = torch.from_numpy(u_in)

    ret1 = model(u_tensor, random_init=None, record=True)
    zr1 = ret1["rec_z_real"][0].numpy().astype(np.float64)
    zi1 = ret1["rec_z_imag"][0].numpy().astype(np.float64)
    s1 = np.concatenate([zr1, zi1], axis=1)

    torch.manual_seed(9000 + seed)
    ret2 = model(u_tensor, random_init=0.5, record=True)
    zr2 = ret2["rec_z_real"][0].numpy().astype(np.float64)
    zi2 = ret2["rec_z_imag"][0].numpy().astype(np.float64)
    s2 = np.concatenate([zr2, zi2], axis=1)

    if not (np.isfinite(s1).all() and np.isfinite(s2).all()):
        return dict(
            task=task_key, lam=float(cfg["lam"]), seed=seed, status="diverged",
            delta_ic=None, c1=None, c2=None, c3=None, c_tot=None, rank=0,
        )

    s1_ev, s2_ev = s1[T_WASH:], s2[T_WASH:]
    diff_rms = float(np.sqrt(np.mean(np.sum((s1_ev - s2_ev) ** 2, axis=1))))
    state_rms = float(np.sqrt(np.mean(np.sum(s1_ev ** 2, axis=1))))
    delta_ic = diff_rms / (state_rms + 1e-12)
    ipc = compute_ipc(s1_ev, targets)
    return dict(
        task=task_key, lam=float(cfg["lam"]), seed=seed, status="ok",
        delta_ic=delta_ic, c1=ipc[1], c2=ipc[2], c3=ipc[3], c_tot=ipc["total"],
        rank=ipc["rank"], eps=ipc["eps"],
    )


def run_all():
    os.makedirs(OUT_BASE, exist_ok=True)
    t0 = time.perf_counter()
    results = []
    for seed in SEEDS_3:
        rng = np.random.default_rng(2026 + seed)
        u = rng.uniform(-1.0, 1.0, size=T_TOTAL)
        targets = build_legendre_targets(u, T_WASH)
        for task_key, _, map_dir, prefix in TASK_SPECS:
            for lam in LAMBDAS_11:
                rdir = os.path.join(map_dir, f"{prefix}_lam{_ltag(lam)}_grneg0p10_s{seed}")
                rec = eval_trained_checkpoint(task_key, rdir, seed, u, targets)
                if rec is not None:
                    results.append(rec)
        print(f"[IPC-Trained] Finished seed {seed} ({time.perf_counter() - t0:.1f}s)", flush=True)

    with open(os.path.join(OUT_BASE, "ipc_trained_results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print(f"[IPC-Trained] Saved {len(results)} measurements in {time.perf_counter() - t0:.1f}s", flush=True)
    return results


def summarize_and_plot(trained_res=None):
    if trained_res is None:
        with open(os.path.join(OUT_BASE, "ipc_trained_results.json")) as f:
            trained_res = json.load(f)
    with open(os.path.join(OUT_BASE, "ipc_results.json")) as f:
        untrained_all = json.load(f)
    untrained_res = [
        {**r, "task": "untrained"}
        for r in untrained_all
        if r["variant"] == "SL" and any(abs(r["lam"] - l) < 1e-9 for l in LAMBDAS_11)
    ]
    all_rows = untrained_res + trained_res

    def stats(task_key, lam, key):
        vals = [
            r[key] for r in all_rows
            if r["task"] == task_key and abs(r["lam"] - lam) < 1e-9
            and r["status"] == "ok" and r[key] is not None and np.isfinite(r[key])
        ]
        if not vals:
            return np.nan, np.nan
        return float(np.mean(vals)), float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)

    def median_val(task_key, lam, key):
        vals = [
            r[key] for r in all_rows
            if r["task"] == task_key and abs(r["lam"] - lam) < 1e-9
            and r["status"] == "ok" and r[key] is not None and np.isfinite(r[key])
        ]
        return float(np.median(vals)) if vals else np.nan

    panels = [
        ("untrained", "(a) Untrained Reservoir"),
        ("imdb", "(b) IMDb-Trained"),
        ("mg_h25", r"(c) MG $H=25$-Trained"),
        ("smnist", "(d) sMNIST-Trained"),
    ]

    md = [
        "# Phase 3 / Task 6b — Trained vs. Untrained SLON Information Processing Capacity (`rk4_h1`, $N=50$, $\\gamma_{\\text{real}}=-0.10$)\n",
        "Protocol: $u(t) \\sim \\mathcal{U}[-1,1]$ i.i.d., $T_{\\text{wash}}=1000$, $T_{\\text{eval}}=5000$, Legendre basis up to degree 3 ($\\chi^2_r$ threshold $p=10^{-4}$). "
        "IMDb uses a fixed random unit direction scaled by the trained embedding RMS norm.\n",
    ]
    for tkey, ttitle in panels:
        md.append(f"\n## {ttitle}\n")
        md.append("| $\\lambda$ | $\\Delta_{\\text{IC}}$ | ESP? | $C_1$ | $C_2$ | $C_3$ | $C_{\\text{tot}}$ |")
        md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for l in LAMBDAS_11:
            dic = median_val(tkey, l, "delta_ic")
            c1m, c1s = stats(tkey, l, "c1")
            c2m, c2s = stats(tkey, l, "c2")
            c3m, c3s = stats(tkey, l, "c3")
            ctm, cts = stats(tkey, l, "c_tot")
            esp = "Yes" if (np.isfinite(dic) and dic < ESP_THRESH) else "**No**"
            md.append(
                f"| `{l:+.1f}` | {dic:.2e} | {esp} | {c1m:.2f} ± {c1s:.2f} | "
                f"{c2m:.2f} ± {c2s:.2f} | {c3m:.2f} ± {c3s:.2f} | {ctm:.2f} ± {cts:.2f} |"
            )

    with open(os.path.join(OUT_BASE, "summary_trained.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    rc = paper_rc(**{
        "font.size": 21,
        "axes.titlesize": 23,
        "axes.labelsize": 23,
        "xtick.labelsize": 19,
        "ytick.labelsize": 19,
        "legend.fontsize": 18,
    })
    series = [
        ("c_tot", r"Total ($C_1+C_2+C_3$)", "#222222", "D", "-"),
        ("c1", r"Linear ($C_1$)", PALETTE["blue"], "s", "-"),
        ("c2", r"Quadratic ($C_2$)", PALETTE["green"], "^", "--"),
        ("c3", r"Cubic ($C_3$)", PALETTE["red"], "o", "-"),
    ]
    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.4), sharex=True, sharey=True)
        handles_lbls = None
        ymax = 0.0
        for ax, (tkey, ttitle) in zip(axes.flat, panels):
            # Shade cells where median delta_ic >= ESP_THRESH (robust to 1-seed fixed-point bistability)
            broken = [l for l in LAMBDAS_11 if median_val(tkey, l, "delta_ic") >= ESP_THRESH]
            if broken:
                x0 = min(broken) - 0.05
                ax.axvspan(x0, 0.55, color=PALETTE["gray"], alpha=0.14, zorder=0)
                ax.text(
                    0.97, 0.95, f"ESP broken\n($\\lambda \\geq {min(broken):+.1f}$)",
                    transform=ax.transAxes, ha="right", va="top", fontsize=14.5, color="#444444",
                )
            ax.axvline(0.0, color=PALETTE["gray"], ls=":", lw=1.2)
            for key, lbl, col, mk, ls in series:
                ms_v = np.array([stats(tkey, l, key)[0] for l in LAMBDAS_11])
                sd_v = np.array([stats(tkey, l, key)[1] for l in LAMBDAS_11])
                ax.fill_between(LAMBDAS_11, np.maximum(ms_v - sd_v, 0.0), ms_v + sd_v, color=col, alpha=0.16, linewidth=0)
                ax.plot(LAMBDAS_11, ms_v, marker=mk, markersize=6.5, lw=2.2, ls=ls, color=col, label=lbl)
                if np.any(np.isfinite(ms_v + sd_v)):
                    ymax = max(ymax, float(np.nanmax(ms_v + sd_v)))
            ax.set_title(ttitle, loc="left", pad=10)
            ax.set_xlim(-0.55, 0.55)
            ax.grid(alpha=0.3)
            if handles_lbls is None:
                handles_lbls = ax.get_legend_handles_labels()

        for ax in axes.flat:
            ax.set_ylim(0.0, ymax * 1.08)
        for ax in axes[1, :]:
            ax.set_xlabel(r"Bifurcation parameter $\lambda$")
        for ax in axes[:, 0]:
            ax.set_ylabel("Capacity (dims)")

        fig.legend(
            handles_lbls[0], handles_lbls[1],
            loc="lower center", bbox_to_anchor=(0.5, -0.01),
            ncol=4, frameon=True, framealpha=0.94,
        )
        fig.tight_layout(rect=[0.0, 0.055, 1.0, 1.0])
        save_prx_figure(fig, os.path.join(OUT_BASE, "slon_ipc_trained_vs_untrained.png"), FIG_PNG)
    print(f"[IPC-Trained] Wrote summary and plot -> {FIG_PNG}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--plot-only", action="store_true")
    args = p.parse_args()
    if args.plot_only:
        summarize_and_plot()
    else:
        res = run_all()
        summarize_and_plot(res)


if __name__ == "__main__":
    main()
