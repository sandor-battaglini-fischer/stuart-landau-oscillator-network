"""Phase 2 analysis & vector figure generator for Priorities 1B, 1C, and 1D."""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
from analysis.prx_revision._plot_style import ABLATION_COLORS, PALETTE, paper_rc, pct_str, save_prx_figure

REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
FIG_PNG_DIR = os.path.join(REV_ROOT, "figures_png")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")


def load_summaries(subdir):
    paths = sorted(glob.glob(os.path.join(REV_ROOT, subdir, "*", "run_summary.json")))
    rows = []
    for p in paths:
        with open(p) as f:
            rows.append(json.load(f))
    return rows


def mean_std(vals):
    v = [x for x in vals if x is not None and np.isfinite(x)]
    if not v:
        return np.nan, np.nan, 0
    return float(np.mean(v)), float(np.std(v, ddof=1) if len(v) > 1 else 0.0), len(v)


def analyze_p1b():
    sub = "task3_smnist_step_size"
    rows = load_summaries(sub)
    if not rows:
        return None
    out_dir = os.path.join(REV_ROOT, sub)
    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["integrator_key"], float(r["lam"]))].append(r)

    lams = sorted({float(r["lam"]) for r in rows})
    om = 2.0 * math.pi / 28.0
    lam_c_euler = -1.0 + math.sqrt(1.0 - om * om)

    pct = pct_str()
    rc = paper_rc(**{
        "font.size": 23,
        "axes.titlesize": 24,
        "axes.labelsize": 25,
        "xtick.labelsize": 20,
        "ytick.labelsize": 21,
        "legend.fontsize": 18,
    })
    md = ["# Priority 1B — sMNIST Numerical Integration Control (`euler_h1` vs `rk4_h1`)\n"]
    md.append(f"Isolated-node Hopf thresholds: $\\lambda_c^{{\\mathrm{{Euler}}}} = {lam_c_euler:.4f}$, $\\lambda_c^{{\\mathrm{{ODE}}}} = 0.0000$.\n")
    md.append("| Integrator | $\\lambda$ | Seeds (OK/Tot) | Val Acc Mean ± SD (%) | Test Acc Mean ± SD (%) |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")

    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(8.6, 5.8), constrained_layout=True)
        for ikey, label, color, marker in (
            ("euler_h1", r"Forward Euler $h=1.0$ ($K=1$)", PALETTE["red"], "o"),
            ("rk4_h1", r"RK4 $h=1.0$ ($K=1$)", PALETTE["blue"], "s"),
        ):
            xs, ys, es = [], [], []
            for lam in lams:
                rs = by_key.get((ikey, lam), [])
                ok = [r for r in rs if r["status"] == "ok"]
                vm, vs, _ = mean_std([r["best_val_metric_pct"] for r in ok])
                tm, ts, n = mean_std([r["test_at_best_val_pct"] for r in ok])
                md.append(f"| `{ikey}` | `{lam:+.2f}` | {len(ok)}/{len(rs)} | {vm:.2f} ± {vs:.2f} | **{tm:.2f} ± {ts:.2f}** |")
                if n > 0:
                    xs.append(lam)
                    ys.append(tm)
                    es.append(ts)
            if xs:
                ax.errorbar(xs, ys, yerr=es, marker=marker, markersize=6, color=color, lw=2.0, capsize=4, label=label)

        ax.axvline(lam_c_euler, color=PALETTE["red"], linestyle="--", lw=1.4,
                   label=rf"$\lambda_c^{{\mathrm{{Euler}}}} \approx {lam_c_euler:.3f}$")
        ax.axvline(0.0, color=PALETTE["blue"], linestyle=":", lw=1.6, label=r"$\lambda_c^{\mathrm{ODE}} = 0$")
        ax.set_xticks([-0.10, -0.05, 0.00, 0.05, 0.10])
        ax.set_xlabel(r"$\lambda$")
        ax.set_ylabel(f"Test accuracy ({pct})")
        ax.set_title(r"sMNIST ($N=50,\ \omega=2\pi/28$): Euler $h=1$ vs RK4 $h=1$", loc="left", pad=8)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right", frameon=True, framealpha=0.9)
        save_prx_figure(
            fig,
            os.path.join(out_dir, "smnist_step_size_control.png"),
            os.path.join(FIG_PNG_DIR, "04_smnist_step_size_control.png"),
        )
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[P1B] Analyzed {len(rows)} runs -> {out_dir}")
    return len(rows)


def analyze_p1c_mg():
    sub = "task_1c_mg_h25_lambda"
    rows = load_summaries(sub)
    if not rows:
        return None
    out_dir = os.path.join(REV_ROOT, sub)
    by_lam = defaultdict(list)
    for r in rows:
        by_lam[float(r["lam"])].append(r)
    lams = sorted(by_lam.keys())

    pct = pct_str()
    rc = paper_rc(**{
        "font.size": 23,
        "axes.titlesize": 24,
        "axes.labelsize": 25,
        "xtick.labelsize": 20,
        "ytick.labelsize": 21,
        "legend.fontsize": 19,
    })
    md = ["# Priority 1C.2 — Mackey-Glass $H=25$ 1D $\\lambda$-Sweep (`rk4_h1`, `strict_windows=True`)\n"]
    md.append("| $\\lambda$ | Seeds (OK/Tot) | Val $R^2$ Mean ± SD (%) | Test $R^2$ Mean ± SD (%) |")
    md.append("| :---: | :---: | :---: | :---: |")
    xs, ys, es = [], [], []
    for lam in lams:
        rs = by_lam[lam]
        ok = [r for r in rs if r["status"] == "ok"]
        vm, vs, _ = mean_std([r["best_val_metric_pct"] for r in ok])
        tm, ts, n = mean_std([r["test_at_best_val_pct"] for r in ok])
        md.append(f"| `{lam:+.2f}` | {len(ok)}/{len(rs)} | {vm:.2f} ± {vs:.2f} | **{tm:.2f} ± {ts:.2f}** |")
        if n > 0:
            xs.append(lam)
            ys.append(tm)
            es.append(ts)
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(8.6, 5.8), constrained_layout=True)
        if xs:
            ax.errorbar(xs, ys, yerr=es, marker="s", markersize=6, color=PALETTE["blue"], lw=2.0, capsize=4, label=r"SLON RK4 $h=1.0$")
        ax.axvline(0.0, color=PALETTE["gray"], linestyle=":", lw=1.5, label=r"$\lambda_c^{\mathrm{ODE}} = 0$")
        ax.set_xlabel(r"$\lambda$")
        ax.set_ylabel(rf"Test $R^2$ ({pct})")
        ax.set_title(r"Mackey-Glass $H=25$ ($N=50,\ L=50$, RK4 $h=1$)", loc="left", pad=8)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower left", frameon=True, framealpha=0.9)
        save_prx_figure(
            fig,
            os.path.join(out_dir, "mg_h25_lambda_rk4.png"),
            os.path.join(FIG_PNG_DIR, "06_mg_h25_lambda_rk4.png"),
        )
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[P1C.2 MG] Analyzed {len(rows)} runs -> {out_dir}")
    return len(rows)


def analyze_p1c_ablation():
    sub = "task_1c_smnist_ablation"
    rows = load_summaries(sub)
    if not rows:
        return None
    out_dir = os.path.join(REV_ROOT, sub)
    order = ["SL", "SL_no_tanh", "LO", "LO_no_tanh", "DHO", "DHO_no_tanh"]
    labels = ["SL", "SL w/o tanh", "LO", "LO w/o tanh", "DHO", "DHO w/o tanh"]
    by_v = defaultdict(list)
    for r in rows:
        by_v[r["variant"]].append(r)

    md = ["# Priority 1C.1 — sMNIST Nonlinearity Ablation (Fig. 6b) with `rk4_h1`\n"]
    md.append("$N=50, \\lambda=-0.05, \\omega=2\\pi/28, \\gamma_{\\mathrm{real}}=-0.1, \\gamma_{\\mathrm{imag}}=0, \\alpha=0.04$, 3 seeds.\n")
    md.append("| Variant | Seeds (OK/Tot) | Val Acc Mean ± SD (%) | Test Acc Mean ± SD (%) |")
    md.append("| :--- | :---: | :---: | :---: |")
    means, stds = [], []
    for v, lbl in zip(order, labels):
        rs = by_v.get(v, [])
        ok = [r for r in rs if r["status"] == "ok"]
        vm, vs, _ = mean_std([r["best_val_metric_pct"] for r in ok])
        tm, ts, _ = mean_std([r["test_at_best_val_pct"] for r in ok])
        md.append(f"| {lbl} | {len(ok)}/{len(rs)} | {vm:.2f} ± {vs:.2f} | **{tm:.2f} ± {ts:.2f}** |")
        means.append(tm if np.isfinite(tm) else 0.0)
        stds.append(ts if np.isfinite(ts) else 0.0)

    pct = pct_str()
    with plt.rc_context(paper_rc(**{"axes.titlesize": 25, "axes.labelsize": 25, "ytick.labelsize": 21})):
        fig, ax = plt.subplots(figsize=(8.4, 5.8), constrained_layout=True)
        x = np.arange(len(order))
        ax.bar(x, means, yerr=stds, capsize=5, color=ABLATION_COLORS, edgecolor="black", linewidth=0.9)
        ax.axhline(10.0, color="gray", linestyle="--", linewidth=1.4, alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=21)
        ax.set_ylabel(f"Test accuracy ({pct})")
        ax.set_ylim(10, 102)
        ax.set_title(r"sMNIST ($\lambda=-0.05$, RK4 $h=1$)", loc="left", pad=8)
        ax.grid(axis="y", alpha=0.3)
        save_prx_figure(
            fig,
            os.path.join(out_dir, "smnist_ablation_rk4.png"),
            os.path.join(FIG_PNG_DIR, "05_smnist_ablation_rk4.png"),
        )
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[P1C.1 Abl] Analyzed {len(rows)} runs -> {out_dir}")
    return len(rows)


def analyze_p1c_n128():
    sub = "task_1c_smnist_n128"
    rows = load_summaries(sub)
    if not rows:
        return None
    out_dir = os.path.join(REV_ROOT, sub)
    ok = [r for r in rows if r["status"] == "ok"]
    vm, vs, _ = mean_std([r["best_val_metric_pct"] for r in ok])
    tm, ts, _ = mean_std([r["test_at_best_val_pct"] for r in ok])
    md = ["# Priority 1C.3 — Table I Headline sMNIST Model ($N=128, \\lambda=+0.10$, `rk4_h1`)\n"]
    md.append(f"- Completed: **{len(ok)}/{len(rows)}** seeds")
    md.append(f"- Val Acc: **{vm:.2f} ± {vs:.2f}%**")
    md.append(f"- Test Acc: **{tm:.2f} ± {ts:.2f}%**\n")
    md.append("| Seed | Status | Best Epoch | Best Val (%) | Test Acc (%) |")
    md.append("| :---: | :---: | :---: | :---: | :---: |")
    for r in sorted(rows, key=lambda x: x["seed"]):
        md.append(f"| {r['seed']} | {r['status']} | {r['best_epoch']} | {r['best_val_metric_pct']} | **{r['test_at_best_val_pct']}** |")
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[P1C.3 N=128] Analyzed {len(rows)} runs -> {out_dir}")
    return len(rows)


def analyze_p1d():
    sub = "task2_smnist_periodicity"
    rows = load_summaries(sub)
    if not rows:
        return None
    out_dir = os.path.join(REV_ROOT, sub)

    # Compute input FFT power spectra for A_orig, B_perm, C_pad14 on 500 MNIST test images
    test_set = torchvision.datasets.MNIST(root=DATA_DIR, train=False,
                                          transform=torchvision.transforms.ToTensor(), download=False)
    imgs = torch.stack([test_set[i][0] for i in range(500)], dim=0).numpy()  # (500, 1, 28, 28)
    g = torch.Generator().manual_seed(12345)
    perm = torch.randperm(784, generator=g).numpy()
    seq_A = imgs.reshape(500, 784)
    seq_B = seq_A[:, perm]
    seq_C = np.concatenate([imgs.reshape(500, 28, 28), np.zeros((500, 28, 14), dtype=imgs.dtype)], axis=2).reshape(500, 1176)
    g_d = torch.Generator().manual_seed(54321)
    irreg_pos = torch.sort(torch.randperm(1176, generator=g_d)[:784]).values.numpy()
    seq_D = np.zeros((500, 1176), dtype=imgs.dtype)
    seq_D[:, irreg_pos] = seq_A

    def mean_psd(arr):
        c = arr - arr.mean(axis=1, keepdims=True)
        p = np.mean(np.abs(np.fft.rfft(c, axis=1)) ** 2, axis=0) / arr.shape[1]
        om = 2.0 * math.pi * np.fft.rfftfreq(arr.shape[1], d=1.0)
        return om, p

    by_key = defaultdict(list)
    for r in rows:
        by_key[(r["condition"], float(r["lam"]), round(float(r["omega"]), 4))].append(r)

    pct = pct_str()
    rc = paper_rc(**{
        "font.size": 21,
        "axes.titlesize": 23,
        "axes.labelsize": 23,
        "xtick.labelsize": 19,
        "ytick.labelsize": 19,
        "legend.fontsize": 18,
    })

    cond_colors = {
        "A_orig": PALETTE["blue"],
        "B_perm": PALETTE["purple"],
        "C_pad14": PALETTE["amber"],
        "D_irreg": PALETTE["red"],
    }
    cond_markers = {"A_orig": "o", "B_perm": "^", "C_pad14": "s", "D_irreg": "D"}
    cond_labels = {
        "A_orig": r"A: Orig ($P=28, T=784$)",
        "B_perm": r"B: Permuted ($T=784$)",
        "C_pad14": r"C: Pad-14 ($P=42, T=1176$)",
        "D_irreg": r"D: Irreg-Pad ($T=1176$)",
    }

    om28 = 2.0 * math.pi / 28.0
    om42 = 2.0 * math.pi / 42.0
    om42_2 = 4.0 * math.pi / 42.0

    # Precompute curves & markdown summary
    md = ["# Priority 1D — Input Periodicity & Oscillator Frequency on sMNIST (`rk4_h1`)\n"]
    md.append("| Condition | $\\lambda$ | $\\omega$ | Seeds (OK/Tot) | Test Acc Mean ± SD (%) |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")

    curves = {}
    for lam in (-0.10, 0.10):
        for cond in ("A_orig", "B_perm", "C_pad14", "D_irreg"):
            oms = sorted({k[2] for k in by_key if k[0] == cond and abs(k[1] - lam) < 1e-6})
            xs, ys, es = [], [], []
            for om in oms:
                rs = by_key[(cond, lam, om)]
                ok = [r for r in rs if r["status"] == "ok"]
                tm, ts, n = mean_std([r["test_at_best_val_pct"] for r in ok])
                md.append(f"| `{cond}` | `{lam:+.2f}` | `{om:.4f}` | {len(ok)}/{len(rs)} | **{tm:.2f} ± {ts:.2f}** |")
                if n > 0:
                    xs.append(om)
                    ys.append(tm)
                    es.append(ts)
            if xs:
                curves[(cond, lam)] = (np.array(xs), np.array(ys), np.array(es))

    def draw_band(ax, cond, lam, label=None):
        if (cond, lam) not in curves:
            return None
        xs, ys, es = curves[(cond, lam)]
        col = cond_colors[cond]
        ax.fill_between(xs, ys - es, ys + es, color=col, alpha=0.18, linewidth=0)
        line, = ax.plot(xs, ys, marker=cond_markers[cond], markersize=7, lw=2.4, color=col, label=label)
        return line

    with plt.rc_context(rc):
        fig, axes = plt.subplots(2, 2, figsize=(16.8, 12.2), constrained_layout=True)
        fig.set_constrained_layout_pads(w_pad=0.14, h_pad=0.16, wspace=0.06, hspace=0.10)

        # (a) Input Power Spectra
        ax = axes[0, 0]
        cond_handles = []
        for cond, arr in (("A_orig", seq_A), ("B_perm", seq_B), ("C_pad14", seq_C), ("D_irreg", seq_D)):
            om, psd = mean_psd(arr)
            sel = (om >= 0.02) & (om <= 0.40)
            h, = ax.plot(om[sel], psd[sel], lw=2.4, color=cond_colors[cond], label=cond_labels[cond])
            cond_handles.append(h)
        h_om28 = ax.axvline(om28, color=cond_colors["A_orig"], linestyle="--", lw=1.8, label=r"$\omega_{28}=2\pi/28$")
        h_om42 = ax.axvline(om42, color=cond_colors["C_pad14"], linestyle="--", lw=1.8, label=r"$\omega_{42}=2\pi/42$")
        h_om42_2 = ax.axvline(om42_2, color=cond_colors["C_pad14"], linestyle=":", lw=1.8, label=r"$2\omega_{42}=4\pi/42$")
        ax.set_yscale("log")
        ax.set_xlabel(r"Angular frequency $\omega$")
        ax.set_ylabel("Mean input PSD")
        ax.set_title("(a) Input Power Spectra", loc="left", pad=10)
        ax.set_xticks([0.05, 0.15, 0.25, 0.35])
        ax.grid(alpha=0.3)

        # (b) Supercritical (lam=+0.10): A Orig vs B Permuted
        ax = axes[0, 1]
        draw_band(ax, "A_orig", 0.10)
        draw_band(ax, "B_perm", 0.10)
        ax.axvline(om28, color=cond_colors["A_orig"], linestyle="--", lw=1.8)
        ax.set_xlabel(r"Oscillator frequency $\omega$")
        ax.set_ylabel(f"Test accuracy ({pct})")
        ax.set_title(r"(b) Supercritical ($\lambda=+0.10$): Orig vs Permuted", loc="left", pad=10)
        ax.set_xticks([0.05, 0.15, 0.25, 0.35])
        ax.set_ylim(68, 97)
        ax.grid(alpha=0.3)

        # (c) Supercritical (lam=+0.10): C Pad-14 vs D Irreg-Pad
        ax = axes[1, 0]
        draw_band(ax, "C_pad14", 0.10)
        draw_band(ax, "D_irreg", 0.10)
        ax.axvline(om42, color=cond_colors["C_pad14"], linestyle="--", lw=1.8)
        ax.axvline(om42_2, color=cond_colors["C_pad14"], linestyle=":", lw=1.8)
        ax.set_xlabel(r"Oscillator frequency $\omega$")
        ax.set_ylabel(f"Test accuracy ({pct})")
        ax.set_title(r"(c) Supercritical ($\lambda=+0.10$): Periodic vs Irreg. Pad", loc="left", pad=10)
        ax.set_xticks([0.05, 0.15, 0.25, 0.35])
        ax.set_ylim(68, 97)
        ax.grid(alpha=0.3)

        # (d) Damped (lam=-0.10): All 4 Conditions
        ax = axes[1, 1]
        for cond in ("A_orig", "B_perm", "C_pad14", "D_irreg"):
            draw_band(ax, cond, -0.10)
        ax.axvline(om28, color=cond_colors["A_orig"], linestyle="--", lw=1.6)
        ax.axvline(om42, color=cond_colors["C_pad14"], linestyle="--", lw=1.6)
        ax.axvline(om42_2, color=cond_colors["C_pad14"], linestyle=":", lw=1.6)
        ax.set_xlabel(r"Oscillator frequency $\omega$")
        ax.set_ylabel(f"Test accuracy ({pct})")
        ax.set_title(r"(d) Damped ($\lambda=-0.10$): All Conditions", loc="left", pad=10)
        ax.set_xticks([0.05, 0.15, 0.25, 0.35])
        ax.set_ylim(30, 80)
        ax.grid(alpha=0.3)

        all_handles = cond_handles + [h_om28, h_om42, h_om42_2]
        all_labels = [cond_labels[c] for c in ("A_orig", "B_perm", "C_pad14", "D_irreg")] + [
            r"$\omega_{28}=2\pi/28$", r"$\omega_{42}=2\pi/42$", r"$2\omega_{42}=4\pi/42$",
        ]
        fig.legend(
            all_handles, all_labels,
            loc="lower center", bbox_to_anchor=(0.5, -0.10),
            ncol=4, fontsize=17.5, frameon=True, framealpha=0.92, columnspacing=1.4,
        )

        save_prx_figure(
            fig,
            os.path.join(out_dir, "smnist_periodicity_rk4.png"),
            os.path.join(FIG_PNG_DIR, "07_smnist_periodicity_rk4.png"),
        )
    with open(os.path.join(out_dir, "summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"[P1D] Analyzed {len(rows)} runs -> {out_dir}")
    return len(rows)


def main():
    analyze_p1b()
    analyze_p1c_mg()
    analyze_p1c_ablation()
    analyze_p1c_n128()
    analyze_p1d()


if __name__ == "__main__":
    main()
