"""Phase 8: Unified rk4_h1 Frequency (omega) Sweep Across All Tasks at New Best Settings.

Sweeps oscillator natural frequency omega in [0.0, 0.9] (16 points, including exact nominal
characteristic frequencies 2*pi/175, 0.15, 2*pi/28 and fine spacing in [0.0, 0.35]) across
IMDb, sMNIST, Mackey-Glass H=1, and Mackey-Glass H=25 at the unified Phase 5 best rk4_h1
settings (N=50, alpha=0.04, gamma_real=-0.10, gamma_imag=0.0, 25 epochs, 5 seeds):

  - IMDb:            lam=-0.05, lr=1e-3, wd=0.05, dropout=0.3, max_len=175, patience=10
  - sMNIST:          lam= 0.00, lr=1e-2, patience=10
  - Mackey-Glass H=1:  lam=-0.20, L=50, strict_windows=True, lr=1e-2, patience=10
  - Mackey-Glass H=25: lam=-0.05, L=50, strict_windows=True, lr=1e-2, patience=10

Outputs under results/prx_revision/phase8_freq_sweep/:
  - <task>/runs/<run_id>.json
  - plots/freq_sweep_all_tasks_paper_rk4.png   (Paper Fig. S1 style: all tasks on one plot)
  - plots/freq_sweep_with_psd_rk4.png          (07-style: input PSD + per-task panels)
  - summary.md
Also copies both figures into results/prx_revision/figures_png/ as:
  - 18_freq_sweep_all_tasks_rk4.png
  - 19_freq_sweep_with_psd_rk4.png
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from analysis.prx_revision.phase7_sm_s3_alpha_maps import (
    _atomic_write_json,
    _get_imdb_base,
    _get_mnist_base,
    _run_imdb,
    _run_smnist_or_mg,
)
from training.train_mackey_glass import generate_mackey_glass
from utils.device import resolve_device

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
P8_ROOT = os.path.join(REV_ROOT, "phase8_freq_sweep")
FIG_PNG_DIR = os.path.join(REV_ROOT, "figures_png")

OMEGA_IMDB = 2.0 * math.pi / 175.0   # ~0.035904
OMEGA_MG = 0.15
OMEGA_SMNIST = 2.0 * math.pi / 28.0  # ~0.224399

# 16 frequencies: fine spacing in [0.0, 0.35] + exact nominal frequencies + paper Fig. S1 [0.0, 0.9]
OMEGA_GRID = [
    0.0,
    OMEGA_IMDB,
    0.05,
    0.10,
    0.15,
    0.20,
    OMEGA_SMNIST,
    0.25,
    0.30,
    0.35,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
]

SEEDS = [0, 1, 2, 3, 4]
ALL_TASKS = ("imdb", "smnist", "mg_h1", "mg_h25")

TASK_CONFIGS = {
    "imdb": dict(
        label="IMDb",
        lam=-0.05,
        nominal_omega=OMEGA_IMDB,
        nominal_label=r"$\omega_{\mathrm{IMDb}} = 2\pi/175$",
        max_len=175,
        embed_dim=100,
        lr=1e-3,
        weight_decay=0.05,
        dropout=0.3,
        epochs=25,
        patience=10,
    ),
    "smnist": dict(
        label="sMNIST",
        lam=0.00,
        nominal_omega=OMEGA_SMNIST,
        nominal_label=r"$\omega_{\mathrm{sMNIST}} = 2\pi/28$",
        condition="A_orig",
        lr=1e-2,
        epochs=25,
        patience=10,
    ),
    "mg_h1": dict(
        label=r"Mackey--Glass $H=1$",
        lam=-0.20,
        nominal_omega=OMEGA_MG,
        nominal_label=r"$\omega_{\mathrm{MG}} = 0.15$",
        input_length=50,
        horizon=1,
        strict_windows=True,
        lr=1e-2,
        epochs=25,
        patience=10,
    ),
    "mg_h25": dict(
        label=r"Mackey--Glass $H=25$",
        lam=-0.05,
        nominal_omega=OMEGA_MG,
        nominal_label=r"$\omega_{\mathrm{MG}} = 0.15$",
        input_length=50,
        horizon=25,
        strict_windows=True,
        lr=1e-2,
        epochs=25,
        patience=10,
    ),
}


def _omtag(val: float) -> str:
    return f"{val:.4f}".replace(".", "p")


def p8_summary_path(task: str, omega: float, seed: int) -> str:
    rid = f"{task}_om{_omtag(omega)}_s{seed}"
    return os.path.join(P8_ROOT, task, "runs", f"{rid}.json")


def build_all_specs(task: str) -> list[dict]:
    cfg = TASK_CONFIGS[task]
    specs = []
    for om in OMEGA_GRID:
        for seed in SEEDS:
            rid = f"{task}_om{_omtag(om)}_s{seed}"
            spec = dict(
                run_id=rid,
                task=task,
                dynamics="sl",
                use_tanh=True,
                num_hidden=50,
                lam=cfg["lam"],
                omega=float(om),
                alpha=0.04,
                gamma_real=-0.10,
                gamma_imag=0.0,
                batch_size=64,
                epochs=cfg["epochs"],
                patience=cfg["patience"],
                lr=cfg["lr"],
                integrator_key="rk4_h1",
                integrator="rk4",
                h=1.0,
                K=1,
                seed=seed,
                out_json=p8_summary_path(task, om, seed),
            )
            if task == "imdb":
                spec.update(
                    max_len=cfg["max_len"],
                    embed_dim=cfg["embed_dim"],
                    weight_decay=cfg["weight_decay"],
                    dropout=cfg["dropout"],
                )
            elif task == "smnist":
                spec.update(condition=cfg["condition"])
            else:
                spec.update(
                    input_length=cfg["input_length"],
                    horizon=cfg["horizon"],
                    strict_windows=cfg["strict_windows"],
                )
            specs.append(spec)
    return specs


def _worker_run_one(spec: dict) -> tuple[str, str, float | None, float]:
    torch.set_num_threads(1)
    device = resolve_device("cpu")
    out_json = spec["out_json"]
    if os.path.isfile(out_json):
        try:
            with open(out_json) as f:
                existing = json.load(f)
            return spec["run_id"], f"skip({existing.get('status')})", existing.get("test_at_best_val_pct"), 0.0
        except Exception:
            pass

    if spec["task"] == "imdb":
        summary = _run_imdb(spec, device)
    else:
        summary = _run_smnist_or_mg(spec, device)

    _atomic_write_json(out_json, summary)
    return spec["run_id"], summary["status"], summary.get("test_at_best_val_pct"), summary.get("total_seconds", 0.0)


def run_shard(task: str, shard_id: int, num_shards: int, workers: int, dry_run: bool = False) -> None:
    all_specs = build_all_specs(task)
    pending = [s for s in all_specs if not os.path.isfile(s["out_json"])]
    done_cnt = len(all_specs) - len(pending)

    rng = random.Random(20261215 + hash(task) % 10000)
    rng.shuffle(pending)
    my_specs = pending[shard_id::num_shards]

    print(
        f"[Phase 8 Freq] task={task} total={len(all_specs)} done={done_cnt} "
        f"pending={len(pending)} shard={shard_id}/{num_shards} assigned={len(my_specs)} workers={workers}",
        flush=True,
    )
    if dry_run or not my_specs:
        return

    t0 = time.perf_counter()
    completed = 0
    if workers <= 1:
        for spec in my_specs:
            rid, status, metric, secs = _worker_run_one(spec)
            completed += 1
            print(f"  [{completed}/{len(my_specs)}] {rid}: {status} test={metric} ({secs:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_run_one, s) for s in my_specs]
            for fut in as_completed(futs):
                rid, status, metric, secs = fut.result()
                completed += 1
                if completed % 5 == 0 or completed == len(my_specs):
                    elapsed = time.perf_counter() - t0
                    rate = completed / max(elapsed, 1e-6)
                    eta = (len(my_specs) - completed) / max(rate, 1e-9)
                    print(
                        f"  [{completed}/{len(my_specs)}] {rid}: {status} test={metric} "
                        f"({secs:.1f}s) | elapsed={elapsed/60:.1f}m ETA={eta/60:.1f}m",
                        flush=True,
                    )
    print(f"[Phase 8 Freq] task={task} shard={shard_id} finished {completed} runs in {(time.perf_counter()-t0)/60:.1f}m", flush=True)


def _load_task_results(task: str) -> dict[float, list[dict]]:
    by_om: dict[float, list[dict]] = defaultdict(list)
    for spec in build_all_specs(task):
        p = spec["out_json"]
        if os.path.isfile(p):
            try:
                with open(p) as f:
                    d = json.load(f)
                by_om[round(float(d["omega"]), 6)].append(d)
            except Exception:
                pass
    return by_om


def _compute_input_psds():
    """Compute normalized mean input PSD vs angular frequency omega for sMNIST, MG, and IMDb."""
    def norm_psd(arr_2d: np.ndarray):
        # arr_2d: (B, T)
        c = arr_2d - arr_2d.mean(axis=1, keepdims=True)
        p = np.mean(np.abs(np.fft.rfft(c, axis=1)) ** 2, axis=0) / arr_2d.shape[1]
        om = 2.0 * math.pi * np.fft.rfftfreq(arr_2d.shape[1], d=1.0)
        sel = (om >= 0.015) & (om <= 0.92)
        p_sel = p[sel]
        return om[sel], p_sel / max(float(np.mean(p_sel)), 1e-12)

    psds = {}

    # 1. sMNIST (500 test images, T=784)
    _, mnist_test = _get_mnist_base()
    imgs = torch.stack([mnist_test[i][0] for i in range(500)], dim=0).numpy().reshape(500, 784)
    psds["smnist"] = norm_psd(imgs)

    # 2. Mackey-Glass (20,000 steps split into non-overlapping T=256 windows for crisp spectral resolution)
    mg_series = generate_mackey_glass(length=20000, tau=17.0, delta_t=1.0, beta=0.2, gamma=0.1, n=10.0, x0=1.2)
    mg_arr = np.asarray(mg_series, dtype=np.float64)
    n_win = len(mg_arr) // 256
    mg_wins = mg_arr[: n_win * 256].reshape(n_win, 256)
    psds["mg"] = norm_psd(mg_wins)

    # 3. IMDb (500 test reviews embedded with GloVe-100d, T=175, averaged over embedding dims)
    try:
        _, _, test_raw, _, emb_w = _get_imdb_base(175, 100)
        emb_np = emb_w.numpy()  # (V, 100)
        n_rev = min(500, len(test_raw))
        seqs = []
        for i in range(n_rev):
            toks = test_raw[i][0]
            if isinstance(toks, torch.Tensor):
                toks = toks.numpy()
            toks = np.asarray(toks, dtype=np.int64)[:175]
            if len(toks) < 175:
                toks = np.pad(toks, (0, 175 - len(toks)), constant_values=0)
            seqs.append(emb_np[toks])  # (175, 100)
        imdb_arr = np.stack(seqs, axis=0)  # (N, 175, 100)
        # Transpose to (N*100, 175) so norm_psd averages PSD across both reviews and embedding dims
        imdb_2d = np.transpose(imdb_arr, (0, 2, 1)).reshape(-1, 175)
        psds["imdb"] = norm_psd(imdb_2d)
    except Exception as e:
        print(f"[WARN] Could not compute IMDb PSD: {e}", flush=True)

    return psds


def plot_all() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis.prx_revision._plot_style import (
        PALETTE,
        has_latex,
        ifisc_green,
        paper_rc,
        pct_str,
        save_prx_figure,
        thesis_blue,
        thesis_red,
    )

    plots_dir = os.path.join(P8_ROOT, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    pct = pct_str()

    # Load and aggregate
    curves = {}
    md = [
        "# Phase 8 — Unified `rk4_h1` Frequency ($\\omega$) Sweep Across All Tasks\n",
        "All runs: `SL` (`use_tanh=True`), `rk4_h1`, $N=50$, $\\alpha=0.04$, $\\gamma_{\\text{real}}=-0.10$, $\\gamma_{\\text{imag}}=0.0$, 25 epochs, 5 seeds.\n",
        "- IMDb: $\\lambda=-0.05$ | sMNIST: $\\lambda=0.00$ | MG $H=1$: $\\lambda=-0.20$ (`strict_windows=True`) | MG $H=25$: $\\lambda=-0.05$ (`strict_windows=True`)\n",
    ]

    for task in ALL_TASKS:
        by_om = _load_task_results(task)
        oms_sorted = sorted(by_om.keys())
        xs, means, sds, ci95s, ns = [], [], [], [], []
        md.append(f"\n## {TASK_CONFIGS[task]['label']} (`{task}`, $\\lambda = {TASK_CONFIGS[task]['lam']:+.2f}$)\n")
        md.append("| $\\omega$ | OK/Tot | Mean ± SD (%) | 95% CI (%) |")
        md.append("| :---: | :---: | :---: | :---: |")
        for om in oms_sorted:
            rs = by_om[om]
            ok_vals = [float(r["test_at_best_val_pct"]) for r in rs if r.get("status") == "ok" and r.get("test_at_best_val_pct") is not None]
            if ok_vals:
                m = float(np.mean(ok_vals))
                sd = float(np.std(ok_vals, ddof=1)) if len(ok_vals) > 1 else 0.0
                ci = 1.96 * sd / math.sqrt(len(ok_vals)) if len(ok_vals) > 1 else 0.0
                xs.append(om)
                means.append(m)
                sds.append(sd)
                ci95s.append(ci)
                ns.append(len(ok_vals))
                md.append(f"| `{om:.4f}` | {len(ok_vals)}/{len(rs)} | **{m:.2f} ± {sd:.2f}** | ± {ci:.2f} |")
            else:
                md.append(f"| `{om:.4f}` | 0/{len(rs)} | — | — |")
        if xs:
            curves[task] = (np.array(xs), np.array(means), np.array(sds), np.array(ci95s))

    with open(os.path.join(P8_ROOT, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    if not curves:
        print("[Phase 8 Plot] No completed runs found yet.", flush=True)
        return

    # Colors matching paper Fig. S1 (experiments/sweeps/param_sweep.py)
    mg_h25_color = tuple(0.45 * c + 0.55 for c in thesis_red)
    task_colors = {
        "imdb": thesis_blue,
        "smnist": ifisc_green,
        "mg_h1": thesis_red,
        "mg_h25": mg_h25_color,
    }
    task_markers = {"imdb": "o", "smnist": "s", "mg_h1": "^", "mg_h25": "D"}

    # ------------------------------------------------------------------
    # Figure 1: Paper Fig. S1 style — all 4 tasks on a single twin-axis plot
    # ------------------------------------------------------------------
    rc1 = paper_rc(**{
        "font.size": 19,
        "axes.titlesize": 21,
        "axes.labelsize": 21,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "legend.fontsize": 15,
    })
    with plt.rc_context(rc1):
        fig, ax_acc = plt.subplots(figsize=(10.5, 6.2), constrained_layout=True)
        ax_r2 = ax_acc.twinx()

        handles = []
        drawn_centers = set()
        for task in ("imdb", "smnist", "mg_h1", "mg_h25"):
            if task not in curves:
                continue
            xs, means, sds, _ = curves[task]
            is_mg = task.startswith("mg_")
            ax = ax_r2 if is_mg else ax_acc
            y = means / 100.0 if is_mg else means
            e = sds / 100.0 if is_mg else sds
            col = task_colors[task]
            lbl = f"{TASK_CONFIGS[task]['label']} ($\\lambda={TASK_CONFIGS[task]['lam']:+.2f}$)"
            h, = ax.plot(xs, y, marker=task_markers[task], markersize=6, lw=2.4, color=col, label=lbl)
            ax.fill_between(xs, y - e, y + e, color=col, alpha=0.20, linewidth=0)
            handles.append(h)

            nom = TASK_CONFIGS[task]["nominal_omega"]
            c_key = "mg" if is_mg else task
            if c_key not in drawn_centers:
                ax_acc.axvline(nom, color=col, linestyle="--", lw=1.7, alpha=0.85)
                drawn_centers.add(c_key)

        ax_acc.set_xlabel(r"Oscillator frequency $\omega$")
        ax_acc.set_ylabel(f"Test accuracy ({pct})")
        ax_r2.set_ylabel(r"Test $R^2$")
        ax_acc.set_xlim(-0.02, 0.92)
        ax_acc.set_ylim(50, 100)
        ax_r2.set_ylim(0.0, 1.02)
        ax_acc.grid(alpha=0.3)
        ax_r2.grid(False)
        ax_acc.set_title(r"Frequency Sweep Across All Tasks (rk4\_h1, $N=50$, best $\lambda$)" if has_latex()
                         else r"Frequency Sweep Across All Tasks (rk4_h1, $N=50$, best $\lambda$)",
                         loc="left", pad=10)
        if handles:
            ax_acc.legend(handles=handles, loc="lower right", frameon=True, framealpha=0.92)

        save_prx_figure(
            fig,
            os.path.join(plots_dir, "freq_sweep_all_tasks_paper_rk4.png"),
            os.path.join(FIG_PNG_DIR, "18_freq_sweep_all_tasks_rk4.png"),
        )

    # ------------------------------------------------------------------
    # Figure 2: 07-style 2x2 figure — (a) Input PSDs, (b) sMNIST, (c) MG H=1 & H=25, (d) IMDb
    # ------------------------------------------------------------------
    psds = _compute_input_psds()
    rc2 = paper_rc(**{
        "font.size": 19,
        "axes.titlesize": 21,
        "axes.labelsize": 21,
        "xtick.labelsize": 17,
        "ytick.labelsize": 17,
        "legend.fontsize": 15.5,
    })
    with plt.rc_context(rc2):
        fig, axes = plt.subplots(2, 2, figsize=(16.0, 11.4), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.14, h_pad=0.16, wspace=0.06, hspace=0.10)

        # (a) Normalized Input Power Spectra
        ax = axes[0, 0]
        if "imdb" in psds:
            ax.plot(*psds["imdb"], lw=2.3, color=thesis_blue, label="IMDb (GloVe-100d)")
        if "smnist" in psds:
            ax.plot(*psds["smnist"], lw=2.3, color=ifisc_green, label="sMNIST (Orig, $P=28$)")
        if "mg" in psds:
            ax.plot(*psds["mg"], lw=2.3, color=thesis_red, label=r"Mackey--Glass ($\tau=17$)")
        ax.axvline(OMEGA_IMDB, color=thesis_blue, linestyle="--", lw=1.6)
        ax.axvline(OMEGA_MG, color=thesis_red, linestyle="--", lw=1.6)
        ax.axvline(OMEGA_SMNIST, color=ifisc_green, linestyle="--", lw=1.6)
        ax.set_yscale("log")
        ax.set_xlim(0.0, 0.92)
        ax.set_xlabel(r"Angular frequency $\omega$")
        ax.set_ylabel("Normalized input PSD")
        ax.set_title("(a) Input Power Spectra", loc="left", pad=10)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92)

        # (b) sMNIST (lam = 0.00)
        ax = axes[0, 1]
        if "smnist" in curves:
            xs, means, sds, _ = curves["smnist"]
            ax.fill_between(xs, means - sds, means + sds, color=ifisc_green, alpha=0.20, linewidth=0)
            ax.plot(xs, means, "s-", markersize=6.5, lw=2.4, color=ifisc_green, label=r"sMNIST ($\lambda=0.00$)")
        ax.axvline(OMEGA_SMNIST, color=ifisc_green, linestyle="--", lw=1.7, label=r"$\omega_{28} = 2\pi/28$")
        ax.set_xlim(-0.02, 0.92)
        ax.set_xlabel(r"Oscillator frequency $\omega$")
        ax.set_ylabel(f"Test accuracy ({pct})")
        ax.set_title(r"(b) sMNIST ($\lambda = 0.00$)", loc="left", pad=10)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", frameon=True, framealpha=0.92)

        # (c) Mackey-Glass H=1 & H=25
        ax = axes[1, 0]
        for task in ("mg_h1", "mg_h25"):
            if task not in curves:
                continue
            xs, means, sds, _ = curves[task]
            col = task_colors[task]
            lbl = f"{TASK_CONFIGS[task]['label']} ($\\lambda={TASK_CONFIGS[task]['lam']:+.2f}$)"
            ax.fill_between(xs, means - sds, means + sds, color=col, alpha=0.20, linewidth=0)
            ax.plot(xs, means, marker=task_markers[task], markersize=6.5, lw=2.4, color=col, label=lbl)
        ax.axvline(OMEGA_MG, color=thesis_red, linestyle="--", lw=1.7, label=r"$\omega_{\mathrm{MG}} = 0.15$")
        ax.set_xlim(-0.02, 0.92)
        ax.set_xlabel(r"Oscillator frequency $\omega$")
        ax.set_ylabel(f"Test $R^2$ ({pct})")
        ax.set_title(r"(c) Mackey--Glass ($H=1, 25$)", loc="left", pad=10)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left", frameon=True, framealpha=0.92)

        # (d) IMDb (lam = -0.05)
        ax = axes[1, 1]
        if "imdb" in curves:
            xs, means, sds, _ = curves["imdb"]
            ax.fill_between(xs, means - sds, means + sds, color=thesis_blue, alpha=0.20, linewidth=0)
            ax.plot(xs, means, "o-", markersize=6.5, lw=2.4, color=thesis_blue, label=r"IMDb ($\lambda=-0.05$)")
        ax.axvline(OMEGA_IMDB, color=thesis_blue, linestyle="--", lw=1.7, label=r"$\omega_{\mathrm{IMDb}} = 2\pi/175$")
        ax.set_xlim(-0.02, 0.92)
        ax.set_xlabel(r"Oscillator frequency $\omega$")
        ax.set_ylabel(f"Test accuracy ({pct})")
        ax.set_title(r"(d) IMDb ($\lambda = -0.05$)", loc="left", pad=10)
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", frameon=True, framealpha=0.92)

        save_prx_figure(
            fig,
            os.path.join(plots_dir, "freq_sweep_with_psd_rk4.png"),
            os.path.join(FIG_PNG_DIR, "19_freq_sweep_with_psd_rk4.png"),
        )

    print(f"[Phase 8 Plot] Saved plots under {plots_dir} and {FIG_PNG_DIR}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Phase 8: Unified rk4_h1 frequency sweep across all tasks.")
    p.add_argument("--task", choices=list(ALL_TASKS), default=None)
    p.add_argument("--shard-id", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()

    if args.task is not None:
        run_shard(args.task, args.shard_id, args.num_shards, args.workers, dry_run=args.dry_run)
    if args.plot:
        plot_all()


if __name__ == "__main__":
    main()
