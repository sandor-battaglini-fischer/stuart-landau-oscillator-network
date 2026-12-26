"""Phase 3 / Task 5 — Mackey-Glass Forecast Horizon Dependence (strict windows, rk4_h1).

Horizons: H in {1, 5, 10, 15, 25, 35, 50}
Models (3 seeds each):
  - SLON N=50 across lam in {-0.20, -0.10, -0.05, 0.0, +0.10}
  - SLON N=10 across lam in {-0.20, -0.10, -0.05, 0.0, +0.10}
  - LO w/o tanh N=50 across lam in {-0.20, -0.10, -0.05, 0.0}
Baselines (exact same strict-window train/val/test splits):
  - Persistence: y_hat = u(T)
  - Linear Ridge Regression: alpha tuned on val R^2

Deliverables under results/prx_revision/task5_mg_horizon/:
  summary.md, mg_horizon_dependence.pdf (3-panel vector figure)
"""
import argparse
import csv
import glob
import json
import os
import sys
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["text.usetex"] = False
import numpy as np
import torch

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_ROOT)

from training.train_mackey_glass import (
    NormalizedErrorLoss,
    build_dataloaders as build_mg_loaders,
    make_scheduler as make_mg_scheduler,
)
from utils.device import resolve_device, seed_all
from utils.model_factory import build_oscillator

OUT_BASE = os.path.join(PROJECT_ROOT, "results", "prx_revision", "task5_mg_horizon")
HORIZONS = [1, 5, 10, 15, 25, 35, 50]
LAMS_SL = [-0.20, -0.10, -0.05, 0.0, 0.10]
LAMS_LO = [-0.20, -0.10, -0.05, 0.0]
SEEDS = [0, 1, 2]
RIDGE_ALPHAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


def r2_pct(y_true, y_pred):
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot == 0.0:
        return 0.0
    return 100.0 * float(1.0 - np.sum((y_true - y_pred) ** 2) / ss_tot)


def get_specs():
    specs = []
    for H in HORIZONS:
        for N in (1, 4, 10, 50):
            for lam in LAMS_SL:
                for seed in SEEDS:
                    ltag = f"{lam:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")
                    rid = f"mg_H{H:02d}_sl_N{N}_lam{ltag}_s{seed}"
                    specs.append(dict(
                        run_id=rid, horizon=H, dynamics="sl", use_tanh=True,
                        num_hidden=N, lam=lam, seed=seed,
                    ))
        for lam in LAMS_LO:
            for seed in SEEDS:
                ltag = f"{lam:+.2f}".replace("+", "pos").replace("-", "neg").replace(".", "p")
                rid = f"mg_H{H:02d}_lo_notanh_N50_lam{ltag}_s{seed}"
                specs.append(dict(
                    run_id=rid, horizon=H, dynamics="lo", use_tanh=False,
                    num_hidden=50, lam=lam, seed=seed,
                ))
    return specs


def run_one(spec, device):
    out_dir = os.path.join(OUT_BASE, spec["run_id"])
    summary_path = os.path.join(out_dir, "run_summary.json")
    if os.path.isfile(summary_path):
        print(f"[SKIP] {spec['run_id']} already complete", flush=True)
        return

    os.makedirs(out_dir, exist_ok=True)
    seed_all(spec["seed"], device)

    input_length, epochs, patience, batch_size, lr = 50, 50, 10, 64, 1e-2
    train_loader, val_loader, test_loader, _, _, _ = build_mg_loaders(
        series_length=20000, input_length=input_length, horizon=spec["horizon"],
        batch_size=batch_size, val_fraction=0.1, test_fraction=0.1, tau=17.0, delta_t=1.0,
        beta=0.2, gamma_mg=0.1, n=10.0, x0=1.2, seed=spec["seed"], remove_top_n_freqs=0,
        strict_windows=True,
    )
    model = build_oscillator(
        spec["dynamics"], 1, spec["num_hidden"], 1, 1.0, 0.04, 0.15, 0.01,
        lambda_param=spec["lam"], gamma_real=-0.10, gamma_imag=0.0,
        use_tanh=spec["use_tanh"], integrator="rk4", substeps=1,
    ).to(device)
    loss_fn = NormalizedErrorLoss(epsilon=1e-3, max_ratio=100.0, min_denominator=1e-4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = make_mg_scheduler(optimizer, argparse.Namespace(epochs=epochs, lr_decay_power=1.0, min_lr_ratio=0.0))

    cfg = {**spec, "input_length": input_length, "epochs": epochs, "patience": patience,
           "batch_size": batch_size, "lr": lr, "omega": 0.15, "alpha": 0.04,
           "gamma_real": -0.10, "gamma_imag": 0.0, "integrator": "rk4_h1", "strict_windows": True}
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)

    @torch.no_grad()
    def evaluate(loader, record_first=False):
        model.eval()
        preds, targets = [], []
        max_z = 0.0
        for bi, (inputs, target, _, _) in enumerate(loader):
            rec = record_first and bi == 0
            ret = model(inputs.to(device, non_blocking=True).permute(1, 0, 2), record=rec)
            out = ret["output"]
            if not torch.isfinite(out).all():
                return float("nan"), float("inf")
            if rec:
                zr, zi = ret["rec_z_real"], ret["rec_z_imag"]
                max_z = float(torch.sqrt(zr * zr + zi * zi).max().item())
            preds.append(out.cpu().numpy().reshape(-1))
            targets.append(target.numpy().reshape(-1))
        return r2_pct(np.concatenate(targets), np.concatenate(preds)), max_z

    ckpt_path = os.path.join(out_dir, "checkpoint_best.pt")
    metrics_path = os.path.join(out_dir, "metrics.csv")
    best_val, best_epoch, patience_c, status = -float("inf"), -1, 0, "ok"
    t_start = time.perf_counter()

    with open(metrics_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_r2_pct", "max_abs_z", "epoch_seconds", "status"])
        for ep in range(epochs):
            t0 = time.perf_counter()
            model.train()
            loss_sum, nb, diverged = 0.0, 0, False
            for inputs, targets, _, prev in train_loader:
                optimizer.zero_grad()
                out = model(inputs.to(device, non_blocking=True).permute(1, 0, 2))["output"]
                loss = loss_fn(out, targets.to(device, non_blocking=True), prev.to(device, non_blocking=True))
                if not torch.isfinite(loss):
                    diverged = True
                    break
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                if not torch.isfinite(gn):
                    diverged = True
                    break
                optimizer.step()
                loss_sum += float(loss.item())
                nb += 1
            ep_s = time.perf_counter() - t0
            if diverged:
                status = "diverged"
                writer.writerow([ep, "nan", "nan", "inf", round(ep_s, 2), status])
                break
            val_r2, max_z = evaluate(val_loader, record_first=True)
            if not np.isfinite(val_r2) or max_z > 1e3:
                status = "diverged"
                writer.writerow([ep, round(loss_sum / max(nb, 1), 6), "nan",
                                 round(max_z, 3) if np.isfinite(max_z) else "inf", round(ep_s, 2), status])
                break
            scheduler.step()
            is_best = val_r2 > best_val
            if is_best:
                best_val, best_epoch, patience_c = val_r2, ep, 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                patience_c += 1
            writer.writerow([ep, round(loss_sum / max(nb, 1), 6), round(val_r2, 4), round(max_z, 4), round(ep_s, 2), "ok"])
            f.flush()
            if patience_c >= patience:
                break

    if os.path.isfile(ckpt_path):
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        test_r2, test_max_z = evaluate(test_loader, record_first=True)
    else:
        test_r2, test_max_z = float("nan"), float("inf")

    summary = {
        **cfg,
        "status": status,
        "best_epoch": best_epoch,
        "best_val_r2_pct": round(best_val, 4) if np.isfinite(best_val) else None,
        "test_at_best_val_pct": round(test_r2, 4) if np.isfinite(test_r2) else None,
        "test_max_abs_z": round(test_max_z, 4) if np.isfinite(test_max_z) else None,
        "total_seconds": round(time.perf_counter() - t_start, 2),
    }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{spec['run_id']}] DONE status={status} val={summary['best_val_r2_pct']} test={summary['test_at_best_val_pct']}", flush=True)


def compute_baselines():
    """Persistence and linear Ridge regression baselines on identical strict-window splits."""
    res = {}
    for H in HORIZONS:
        train_loader, val_loader, test_loader, _, _, _ = build_mg_loaders(
            series_length=20000, input_length=50, horizon=H,
            batch_size=2048, val_fraction=0.1, test_fraction=0.1, tau=17.0, delta_t=1.0,
            beta=0.2, gamma_mg=0.1, n=10.0, x0=1.2, seed=0, remove_top_n_freqs=0,
            strict_windows=True,
        )
        def extract(loader):
            xs, ys = [], []
            for inp, tgt, _, _ in loader:
                xs.append(inp.numpy().reshape(inp.size(0), -1))
                ys.append(tgt.numpy().reshape(-1))
            return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

        Xtr, ytr = extract(train_loader)
        Xva, yva = extract(val_loader)
        Xte, yte = extract(test_loader)

        pers_val = r2_pct(yva, Xva[:, -1])
        pers_test = r2_pct(yte, Xte[:, -1])

        # Augment with bias column (unregularized)
        Xtr_b = np.hstack([Xtr, np.ones((len(Xtr), 1))])
        Xva_b = np.hstack([Xva, np.ones((len(Xva), 1))])
        Xte_b = np.hstack([Xte, np.ones((len(Xte), 1))])
        XtX = Xtr_b.T @ Xtr_b
        Xty = Xtr_b.T @ ytr
        reg_eye = np.eye(Xtr_b.shape[1])
        reg_eye[-1, -1] = 0.0

        best_alpha, best_vr2, best_w = None, -float("inf"), None
        for a in RIDGE_ALPHAS:
            w = np.linalg.solve(XtX + a * reg_eye, Xty)
            vr2 = r2_pct(yva, Xva_b @ w)
            if vr2 > best_vr2:
                best_vr2, best_alpha, best_w = vr2, a, w
        ridge_test = r2_pct(yte, Xte_b @ best_w)
        res[H] = {
            "persistence_val_r2": round(pers_val, 4),
            "persistence_test_r2": round(pers_test, 4),
            "ridge_best_alpha": best_alpha,
            "ridge_val_r2": round(best_vr2, 4),
            "ridge_test_r2": round(ridge_test, 4),
        }
    return res


def analyze():
    os.makedirs(OUT_BASE, exist_ok=True)
    bpath = os.path.join(OUT_BASE, "baselines.json")
    if os.path.isfile(bpath):
        with open(bpath) as f:
            baselines = {int(k): v for k, v in json.load(f).items()}
    else:
        baselines = compute_baselines()
        with open(bpath, "w") as f:
            json.dump(baselines, f, indent=2)

    rows = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT_BASE, "*", "run_summary.json")))]
    by_key = defaultdict(list)
    for r in rows:
        if r["status"] == "ok":
            by_key[(r["dynamics"], r["use_tanh"], int(r["num_hidden"]), int(r["horizon"]), float(r["lam"]))].append(r)

    def ms(vals):
        v = [x for x in vals if x is not None and np.isfinite(x)]
        if not v:
            return np.nan, np.nan, 0
        return float(np.mean(v)), float(np.std(v, ddof=1) if len(v) > 1 else 0.0), len(v)

    def pick_best(dyn, ut, N, lams):
        best_lam, test_m, test_s = {}, {}, {}
        for H in HORIZONS:
            best_l, best_vm = None, -float("inf")
            for l in lams:
                rs = by_key.get((dyn, ut, N, H, l), [])
                if not rs:
                    continue
                vm, _, _ = ms([r["best_val_r2_pct"] for r in rs])
                if np.isfinite(vm) and vm > best_vm:
                    best_vm, best_l = vm, l
            if best_l is not None:
                best_lam[H] = best_l
                tm, ts, _ = ms([r["test_at_best_val_pct"] for r in by_key[(dyn, ut, N, H, best_l)]])
                test_m[H], test_s[H] = tm, ts
        return best_lam, test_m, test_s

    bl_sl1, tm_sl1, ts_sl1 = pick_best("sl", True, 1, LAMS_SL)
    bl_sl4, tm_sl4, ts_sl4 = pick_best("sl", True, 4, LAMS_SL)
    bl_sl10, tm_sl10, ts_sl10 = pick_best("sl", True, 10, LAMS_SL)
    bl_sl50, tm_sl50, ts_sl50 = pick_best("sl", True, 50, LAMS_SL)
    bl_lo50, tm_lo50, ts_lo50 = pick_best("lo", False, 50, LAMS_LO)

    def pers_skill_pct(model_r2_pct, pers_r2_pct):
        """Persistence-relative skill: 1 - MSE_model / MSE_pers = 1 - (1 - R2_m)/(1 - R2_p)."""
        denom = 100.0 - pers_r2_pct
        if denom <= 0.0:
            return float("nan")
        return 100.0 * (1.0 - (100.0 - model_r2_pct) / denom)

    md = ["# Phase 3 / Task 5 — Mackey-Glass Forecast Horizon Dependence (`rk4_h1`, `strict_windows=True`, $L=50$)\n"]
    md.append("| $H$ | Persistence $R^2$ (%) | Ridge $R^2$ (%) | SL $N=1$ (val-best $\\lambda$) | SL $N=4$ (val-best $\\lambda$) | SL $N=10$ (val-best $\\lambda$) | SL $N=50$ (val-best $\\lambda$) | LO w/o tanh $N=50$ (val-best $\\lambda$) | SL $N=50$ Skill vs Pers. (%) |")
    md.append("| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for H in HORIZONS:
        b = baselines[H]
        s1 = f"{tm_sl1[H]:.2f} ± {ts_sl1[H]:.2f} (`{bl_sl1[H]:+.2f}`)" if H in tm_sl1 else "-"
        s4 = f"{tm_sl4[H]:.2f} ± {ts_sl4[H]:.2f} (`{bl_sl4[H]:+.2f}`)" if H in tm_sl4 else "-"
        s10 = f"{tm_sl10[H]:.2f} ± {ts_sl10[H]:.2f} (`{bl_sl10[H]:+.2f}`)" if H in tm_sl10 else "-"
        s50 = f"**{tm_sl50[H]:.2f} ± {ts_sl50[H]:.2f}** (`{bl_sl50[H]:+.2f}`)" if H in tm_sl50 else "-"
        l50 = f"{tm_lo50[H]:.2f} ± {ts_lo50[H]:.2f} (`{bl_lo50[H]:+.2f}`)" if H in tm_lo50 else "-"
        sk = f"{pers_skill_pct(tm_sl50[H], b['persistence_test_r2']):.1f}" if H in tm_sl50 else "-"
        md.append(f"| {H} | {b['persistence_test_r2']:.2f} | {b['ridge_test_r2']:.2f} | {s1} | {s4} | {s10} | {s50} | {l50} | {sk} |")

    with open(os.path.join(OUT_BASE, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")

    from analysis.prx_revision._plot_style import PALETTE, paper_rc, pct_str, save_prx_figure

    pct = pct_str()
    rc = paper_rc(**{
        "font.size": 22,
        "axes.titlesize": 24,
        "axes.labelsize": 24,
        "xtick.labelsize": 20,
        "ytick.labelsize": 20,
        "legend.fontsize": 17.5,
    })
    fig_png = os.path.join(PROJECT_ROOT, "results", "prx_revision", "figures_png", "09_mg_horizon_dependence.png")
    with plt.rc_context(rc):
        fig, axes = plt.subplots(1, 3, figsize=(20.5, 6.6), sharey=True, constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.10, h_pad=0.12, wspace=0.05)

        legend_kw = dict(
            frameon=True, facecolor="white", framealpha=1.0,
            edgecolor="#cccccc", borderpad=0.45, handlelength=2.0, labelspacing=0.35,
        )

        # Panel (a): Bifurcation regime dependence (SL N=50 across lambda)
        ax = axes[0]
        lam_styles = [
            (0.00, r"$\lambda = 0.00$", PALETTE["red"], "s", "-", 2.6),
            (-0.05, r"$\lambda = -0.05$", PALETTE["amber"], "o", "-", 2.3),
            (-0.10, r"$\lambda = -0.10$", PALETTE["green"], "^", "-", 2.3),
            (-0.20, r"$\lambda = -0.20$", PALETTE["blue"], "v", "-", 2.3),
            (0.10, r"$\lambda = +0.10$", PALETTE["purple"], "D", "--", 2.3),
        ]
        for lam, lbl, col, mk, ls, lw in lam_styles:
            hs, means, stds = [], [], []
            for H in HORIZONS:
                rs = by_key.get(("sl", True, 50, H, lam), [])
                if rs:
                    m, s, _ = ms([r["test_at_best_val_pct"] for r in rs])
                    if np.isfinite(m):
                        hs.append(H)
                        means.append(m)
                        stds.append(s)
            if hs:
                m_arr = np.array(means)
                s_arr = np.array(stds)
                ax.fill_between(
                    hs, m_arr - s_arr, np.minimum(m_arr + s_arr, 100.0),
                    color=col, alpha=0.14, linewidth=0,
                )
                ax.plot(
                    hs, m_arr, marker=mk, markersize=7.5, lw=lw, ls=ls,
                    color=col, label=lbl,
                )
        ax.set_ylabel(rf"Test $R^2$ ({pct})")
        ax.set_title(r"(a) Bifurcation Regime ($N=50$)", loc="left", pad=12)
        ax.legend(loc="lower left", **legend_kw)

        # Panel (b): Network size scaling (val-best lambda per N, H)
        ax = axes[1]
        size_series = [
            (r"SL ($N=50$)", tm_sl50, ts_sl50, PALETTE["red"], "s", "-", 2.6),
            (r"SL ($N=10$)", tm_sl10, ts_sl10, PALETTE["amber"], "o", "-", 2.3),
            (r"SL ($N=4$)", tm_sl4, ts_sl4, PALETTE["green"], "^", "-", 2.3),
            (r"SL ($N=1$)", tm_sl1, ts_sl1, PALETTE["blue"], "v", "-", 2.3),
        ]
        for lbl, tm, ts, col, mk, ls, lw in size_series:
            hs = sorted(tm.keys())
            if hs:
                m_arr = np.array([tm[h] for h in hs])
                s_arr = np.array([ts[h] for h in hs])
                ax.fill_between(
                    hs, m_arr - s_arr, np.minimum(m_arr + s_arr, 100.0),
                    color=col, alpha=0.14, linewidth=0,
                )
                ax.plot(
                    hs, m_arr, marker=mk, markersize=7.5, lw=lw, ls=ls,
                    color=col, label=lbl,
                )
        ax.set_title(r"(b) Network Size Scaling", loc="left", pad=12)
        ax.legend(loc="lower left", **legend_kw)

        # Panel (c): Nonlinear SL vs linear & persistence baselines
        ax = axes[2]
        hs_sl = sorted(tm_sl50.keys())
        if hs_sl:
            m_arr = np.array([tm_sl50[h] for h in hs_sl])
            s_arr = np.array([ts_sl50[h] for h in hs_sl])
            ax.fill_between(
                hs_sl, m_arr - s_arr, np.minimum(m_arr + s_arr, 100.0),
                color=PALETTE["red"], alpha=0.14, linewidth=0,
            )
            ax.plot(
                hs_sl, m_arr, marker="s", markersize=7.5, lw=2.6,
                color=PALETTE["red"], label=r"SL ($N=50$)",
            )
        ax.plot(
            HORIZONS, [baselines[h]["ridge_test_r2"] for h in HORIZONS],
            marker="d", markersize=7.0, lw=2.3, ls="--", color=PALETTE["blue"],
            label=r"Linear ridge ($L=50$)",
        )
        hs_lo = sorted(tm_lo50.keys())
        if hs_lo:
            m_arr = np.array([tm_lo50[h] for h in hs_lo])
            s_arr = np.array([ts_lo50[h] for h in hs_lo])
            ax.fill_between(
                hs_lo, m_arr - s_arr, np.minimum(m_arr + s_arr, 100.0),
                color=PALETTE["purple"], alpha=0.14, linewidth=0,
            )
            ax.plot(
                hs_lo, m_arr, marker="^", markersize=7.5, lw=2.3,
                color=PALETTE["purple"], label=r"LO w/o tanh ($N=50$)",
            )
        ax.set_title("(c) Nonlinear vs. Linear Baselines", loc="left", pad=12)
        ax.legend(loc="lower left", **legend_kw)

        for ax in axes:
            ax.axhline(0.0, color=PALETTE["gray"], ls="-", lw=0.9, alpha=0.45, zorder=0)
            ax.set_xticks(HORIZONS)
            ax.set_xlim(-1.5, 52.5)
            ax.set_ylim(-5, 105)
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.set_xlabel(r"Forecast horizon $H$")
            ax.grid(alpha=0.28)

        save_prx_figure(fig, os.path.join(OUT_BASE, "mg_horizon_dependence.png"), fig_png)
    print(f"[Task5] Analyzed {len(rows)} runs + baselines -> {OUT_BASE}")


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
        raise ValueError(f"--task-idx must be in [0, {len(specs)-1}]")
    run_one(specs[args.task_idx], resolve_device(args.device))


if __name__ == "__main__":
    main()
