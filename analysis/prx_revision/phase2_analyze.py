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
plt.rcParams["text.usetex"] = False
import numpy as np
import torch
import torchvision

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
REV_ROOT = os.path.join(PROJECT_ROOT, "results", "prx_revision")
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

    fig, ax = plt.subplots(figsize=(6.8, 4.4), constrained_layout=True)
    md = ["# Priority 1B — sMNIST Numerical Integration Control (`euler_h1` vs `rk4_h1`)\n"]
    md.append(f"Isolated-node Hopf thresholds: $\\lambda_c^{{\\mathrm{{Euler}}}} = {lam_c_euler:.4f}$, $\\lambda_c^{{\\mathrm{{ODE}}}} = 0.0000$.\n")
    md.append("| Integrator | $\\lambda$ | Seeds (OK/Tot) | Val Acc Mean ± SD (%) | Test Acc Mean ± SD (%) |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")

    for ikey, label, color, marker in (
        ("euler_h1", r"Forward Euler $h=1.0$ ($K=1$)", "#d95f02", "o"),
        ("rk4_h1", r"RK4 $h=1.0$ ($K=1$)", "#1b9e77", "s"),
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
            ax.errorbar(xs, ys, yerr=es, marker=marker, color=color, lw=2.0, capsize=4, label=label)

    ax.axvline(lam_c_euler, color="#d95f02", linestyle="--", lw=1.3,
               label=rf"$\lambda_c^{{\mathrm{{Euler}}}} \approx {lam_c_euler:.3f}$")
    ax.axvline(0.0, color="#1b9e77", linestyle=":", lw=1.5, label=r"$\lambda_c^{\mathrm{ODE}} = 0$")
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel("sMNIST Test Accuracy (%)")
    ax.set_title(r"Priority 1B: sMNIST ($N=50, \omega=2\pi/28$) — Euler $h=1$ vs RK4 $h=1$")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.savefig(os.path.join(out_dir, "smnist_step_size_control.pdf"), bbox_inches="tight")
    plt.close(fig)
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

    fig, ax = plt.subplots(figsize=(6.4, 4.2), constrained_layout=True)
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
    if xs:
        ax.errorbar(xs, ys, yerr=es, marker="s", color="#1b9e77", lw=2.0, capsize=4, label=r"SLON RK4 $h=1.0$")
    ax.axvline(0.0, color="gray", linestyle=":", lw=1.3, label=r"$\lambda_c^{\mathrm{ODE}} = 0$")
    ax.set_xlabel(r"$\lambda$")
    ax.set_ylabel(r"MG $H=25$ Test $R^2$ (%)")
    ax.set_title(r"Priority 1C.2: Mackey-Glass $H=25$ ($N=50, L=50, \omega=0.15$) with RK4 $h=1$")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(os.path.join(out_dir, "mg_h25_lambda_rk4.pdf"), bbox_inches="tight")
    plt.close(fig)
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

    fig, ax = plt.subplots(figsize=(7.4, 4.2), constrained_layout=True)
    x = np.arange(len(order))
    colors = ["#b2182b", "#ef8a62", "#2166ac", "#67a9cf", "#1b7837", "#a6dba0"]
    ax.bar(x, means, yerr=stds, capsize=4, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=15, ha="right")
    ax.set_ylabel("sMNIST Test Accuracy (%)")
    ax.set_ylim(0, 102)
    ax.set_title(r"Priority 1C.1: sMNIST Nonlinearity Ablation ($\lambda=-0.05$, RK4 $h=1.0$)")
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(os.path.join(out_dir, "smnist_ablation_rk4.pdf"), bbox_inches="tight")
    plt.close(fig)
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

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3), constrained_layout=True)

    has_d = any(r["condition"] == "D_irreg" for r in rows)
    psd_specs = [
        ("A: Orig (P=28)", seq_A, "#1b9e77"),
        ("B: Permuted", seq_B, "#7570b3"),
        ("C: Pad-14 (P=42)", seq_C, "#d95f02"),
    ]
    if has_d:
        psd_specs.append(("D: Irreg-Pad (T=1176)", seq_D, "#e7298a"))

    # Panel 0: Input FFT power spectra
    ax0 = axes[0]
    for label, arr, color in psd_specs:
        om, psd = mean_psd(arr)
        sel = (om >= 0.02) & (om <= 0.40)
        ax0.plot(om[sel], psd[sel], lw=1.4, color=color, label=label)
    ax0.axvline(2.0 * math.pi / 28.0, color="#1b9e77", linestyle="--", lw=1.1, label=r"$2\pi/28$")
    ax0.axvline(2.0 * math.pi / 42.0, color="#d95f02", linestyle="--", lw=1.1, label=r"$2\pi/42$")
    ax0.set_yscale("log")
    ax0.set_xlabel(r"Angular frequency $\omega$")
    ax0.set_ylabel("Mean Input Power Spectral Density")
    ax0.set_title("A. Input Power Spectra (500 MNIST digits)")
    ax0.grid(alpha=0.3)
    ax0.legend(fontsize=7.5)

    md = ["# Priority 1D — Input Periodicity & Oscillator Frequency on sMNIST (`rk4_h1`)\n"]
    md.append("| Condition | $\\lambda$ | $\\omega$ | Seeds (OK/Tot) | Test Acc Mean ± SD (%) |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")

    for panel_idx, lam in enumerate((-0.10, 0.10)):
        ax = axes[panel_idx + 1]
        for cond, label, color, marker in (
            ("A_orig", "A: Orig (P=28, T=784)", "#1b9e77", "o"),
            ("B_perm", "B: Permuted (T=784)", "#7570b3", "^"),
            ("C_pad14", "C: Pad-14 (P=42, T=1176)", "#d95f02", "s"),
            ("D_irreg", "D: Irreg-Pad (T=1176)", "#e7298a", "D"),
        ):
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
                ax.errorbar(xs, ys, yerr=es, marker=marker, color=color, lw=1.8, capsize=3, label=label)
        ax.axvline(2.0 * math.pi / 28.0, color="#1b9e77", linestyle="--", lw=1.1, label=r"$2\pi/28$")
        ax.axvline(2.0 * math.pi / 42.0, color="#d95f02", linestyle="--", lw=1.1, label=r"$2\pi/42$")
        ax.set_xlabel(r"Oscillator frequency $\omega$")
        ax.set_ylabel("sMNIST Test Accuracy (%)")
        ax.set_title(rf"Accuracy vs $\omega$ ($\lambda = {lam:+.2f}$, RK4 $h=1.0$)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7.5)

    fig.savefig(os.path.join(out_dir, "smnist_periodicity_rk4.pdf"), bbox_inches="tight")
    plt.close(fig)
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
