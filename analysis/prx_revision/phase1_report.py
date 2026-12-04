"""Phase 1.3: Generate integrator_compute_cost.pdf and integrator_comparison.md from Phase 1.1 & 1.2 outputs."""
import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_DIR = os.path.join(PROJECT_ROOT, "results", "prx_revision", "phase1_integrator_benchmark")

INTEG_ORDER = ["euler_h1", "euler_h025", "rk4_h1"]
INTEG_LABELS = {
    "euler_h1": "Euler h=1.0 (K=1)",
    "euler_h025": "Euler h=0.25 (K=4)",
    "rk4_h1": "RK4 h=1.0 (K=1)",
}
TASK_ORDER = ["imdb", "mg_h25", "smnist"]
TASK_LABELS = {"imdb": "IMDb (N=9, T=175)", "mg_h25": "MG H=25 (N=50, L=50)", "smnist": "sMNIST (N=50, T=784)"}


def load_json(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def plot_cost_and_fidelity(cost_cpu, cost_gpu, fidelity_rows, out_pdf):
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.6), constrained_layout=True)

    # Panel A: Epoch wall-clock time (CPU vs GPU)
    ax = axes[0]
    x = np.arange(len(TASK_ORDER))
    width = 0.13
    colors = {"euler_h1": "#d95f02", "euler_h025": "#7570b3", "rk4_h1": "#1b9e77"}

    cpu_map = {(r["task"], r["integrator_key"]): r["epoch_seconds"] for r in (cost_cpu or [])}
    gpu_map = {(r["task"], r["integrator_key"]): r["epoch_seconds"] for r in (cost_gpu or [])}

    for idx, integ in enumerate(INTEG_ORDER):
        offset_cpu = (idx - 1) * 2 * width - width / 2
        offset_gpu = (idx - 1) * 2 * width + width / 2
        y_cpu = [cpu_map.get((t, integ), np.nan) for t in TASK_ORDER]
        y_gpu = [gpu_map.get((t, integ), np.nan) for t in TASK_ORDER]
        ax.bar(x + offset_cpu, y_cpu, width=width, color=colors[integ], alpha=0.95,
               label=f"{INTEG_LABELS[integ]} (CPU)")
        if cost_gpu:
            ax.bar(x + offset_gpu, y_gpu, width=width, color=colors[integ], alpha=0.45, hatch="//",
                   edgecolor="black", linewidth=0.5, label=f"{INTEG_LABELS[integ]} (GPU)")

    ax.set_xticks(x)
    ax.set_xticklabels([TASK_LABELS[t] for t in TASK_ORDER], fontsize=9)
    ax.set_ylabel("Wall-clock seconds / epoch")
    ax.set_yscale("log")
    ax.set_title("A. Compute Cost per Epoch (1 CPU core vs 1 B200 GPU)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.2, ncol=2, loc="upper left")

    # Panel B: Frozen-weight ODE fidelity drop vs RK4 (h=0.25, K=4)
    ax = axes[1]
    regimes = []
    for r in fidelity_rows:
        key = (r["task"], r["lam"])
        if key not in regimes:
            regimes.append(key)
    regimes.sort(key=lambda k: (TASK_ORDER.index(k[0]), k[1]))

    rx = np.arange(len(regimes))
    bw = 0.25
    fid_map = {(r["task"], r["lam"], r["integrator_key"]): r for r in fidelity_rows}

    for idx, integ in enumerate(INTEG_ORDER):
        drops = []
        for task, lam in regimes:
            row = fid_map.get((task, lam, integ))
            if row is None or row.get("metric_drop_pct") is None:
                drops.append(np.nan)
            else:
                drops.append(max(row["metric_drop_pct"], 1e-4))
        ax.bar(rx + (idx - 1) * bw, drops, width=bw, color=colors[integ], label=INTEG_LABELS[integ])

    ax.axhline(1.0, color="red", linestyle="--", linewidth=1.3, label="PASS threshold (1.0%)")
    ax.set_xticks(rx)
    ax.set_xticklabels([f"{t}\n$\\lambda={lam:+.2f}$" for t, lam in regimes], fontsize=8)
    ax.set_ylabel(r"Frozen-weight $|\Delta\mathrm{metric}|$ vs RK4 $h=0.25$ (%)")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 200)
    ax.set_title("B. Coupled ODE Fidelity Drop (Frozen Weights -> RK4 h=0.25)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper left")

    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_pdf}")


def write_comparison_md(vmaps, cost_cpu, cost_gpu, fidelity_rows, out_md):
    lines = []
    lines.append("# Phase 1 — Integrator Limits & Compute Cost Comparison\n")
    lines.append("## 1. Isolated-Node Validity Maps (Phase 1.1)\n")
    lines.append("Reference: RK4 at $h = 0.01$, $T = 2000$ ($\\gamma_{\\mathrm{real}} = -0.1$). ")
    lines.append("Criteria: linear rate error $< 0.005$ (or $< 5\\%$ for $|\\lambda| \\ge 0.1$), ")
    lines.append("rotation error $< 2\\%$, limit-cycle radius error $< 0.02$ ($\\lambda > 0$), ")
    lines.append("and no spurious limit cycle ($r_T < 0.05$ for $\\lambda \\le 0$).\n")

    lines.append("| Integrator | $\\gamma_{\\mathrm{imag}}=0.0$ PASS | $\\gamma_{\\mathrm{imag}}=0.1$ PASS | "
                 "IMDb ($\\omega=0.036$) PASS $\\lambda$ | MG ($\\omega=0.15$) PASS $\\lambda$ | "
                 "sMNIST ($\\omega=0.224$) PASS $\\lambda$ | sMNIST $r_T(\\lambda=0)$ |")
    lines.append("| :--- | :---: | :---: | :--- | :--- | :--- | :---: |")

    gi0 = vmaps["by_gamma_imag"]["0.0"]["integrators"]
    gi1 = vmaps["by_gamma_imag"]["0.1"]["integrators"]
    for integ in INTEG_ORDER:
        d0, d1 = gi0[integ], gi1[integ]
        def fmt_range(sl):
            lams = sl["pass_lambdas"]
            if not lams:
                return "NONE (0/21)"
            if len(lams) == sl["total"]:
                return f"ALL [{lams[0]:+.2f}, {lams[-1]:+.2f}] ({len(lams)}/21)"
            return f"[{min(lams):+.2f}, {max(lams):+.2f}] ({len(lams)}/21)"
        sm_r0 = d0["task_slices"]["sMNIST"]["lambda_zero_r_T"]
        lines.append(
            f"| `{integ}` | {d0['pass_count']}/{d0['total']} ({d0['pass_pct']:.1f}%) | "
            f"{d1['pass_count']}/{d1['total']} ({d1['pass_pct']:.1f}%) | "
            f"{fmt_range(d0['task_slices']['IMDb'])} | "
            f"{fmt_range(d0['task_slices']['MG'])} | "
            f"{fmt_range(d0['task_slices']['sMNIST'])} | {sm_r0:.4f} |"
        )

    lines.append("\n## 2. Compute Cost per Epoch: 1 CPU Core vs. 1 B200 GPU (Phase 1.2)\n")
    lines.append("| Task | Integrator | CPU s/epoch | GPU s/epoch | CPU Peak RAM (MB) | GPU Peak VRAM (MB) | Faster Device |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: | :---: |")
    cpu_map = {(r["task"], r["integrator_key"]): r for r in (cost_cpu or [])}
    gpu_map = {(r["task"], r["integrator_key"]): r for r in (cost_gpu or [])}
    for task in TASK_ORDER:
        for integ in INTEG_ORDER:
            rc = cpu_map.get((task, integ))
            rg = gpu_map.get((task, integ))
            cs = f"{rc['epoch_seconds']:.2f}" if rc else "N/A"
            gs = f"{rg['epoch_seconds']:.2f}" if rg else "N/A"
            ram = f"{rc['peak_ram_mb']:.0f}" if rc else "N/A"
            vram = f"{rg['peak_vram_mb']:.0f}" if rg else "N/A"
            if rc and rg:
                faster = "CPU" if rc["epoch_seconds"] < rg["epoch_seconds"] else "GPU"
            else:
                faster = "CPU" if rc else "GPU"
            lines.append(f"| {TASK_LABELS[task]} | `{integ}` | {cs} | {gs} | {ram} | {vram} | **{faster}** |")

    lines.append("\n## 3. Coupled ODE Fidelity Benchmark (Frozen Best-Val Checkpoint -> RK4 $h=0.25, K=4$)\n")
    lines.append("| Task | $\\lambda$ | Integrator | Status | Trained Test (%) | Frozen RK4-$h=0.25$ (%) | $|\\Delta\\mathrm{metric}|$ (%) | Max Rel State Err | Verdict |")
    lines.append("| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    fidelity_rows_sorted = sorted(fidelity_rows, key=lambda r: (TASK_ORDER.index(r["task"]), r["lam"], INTEG_ORDER.index(r["integrator_key"])))
    for r in fidelity_rows_sorted:
        tr = f"{r['trained_test_metric_pct']:.2f}" if r.get("trained_test_metric_pct") is not None else "N/A"
        rf = f"{r['rk4_h025_test_metric_pct']:.2f}" if r.get("rk4_h025_test_metric_pct") is not None else "N/A"
        dr = f"{r['metric_drop_pct']:.3f}" if r.get("metric_drop_pct") is not None else "N/A"
        se = f"{r['max_rel_state_err']:.2e}" if r.get("max_rel_state_err") is not None else "N/A"
        verd = "**PASS**" if r.get("fidelity_pass") else "**FAIL**"
        lines.append(f"| {r['task']} | `{r['lam']:+.2f}` | `{r['integrator_key']}` | {r['status']} | {tr} | {rf} | {dr} | {se} | {verd} |")

    lines.append("\n## 4. Estimated Phase 2 Wall-Clock Budget (3 Seeds per Config)\n")
    lines.append("Assuming 1-core CPU job arrays (up to 48 concurrent cores on `uib_focosineu_cpu`, `qos=normal`) and L40S GPUs for $N=128$ / $T=1176$:\n")
    lines.append("- **Priority 1B** (sMNIST $\\lambda$ sweep: 5 $\\lambda$ × 3 seeds = 15 runs × 20 epochs)")
    lines.append("- **Priority 1C** (sMNIST 6-variant ablation = 18 runs × 20 ep; MG $H=25$ 5 $\\lambda$ = 15 runs × 50 ep; sMNIST $N=128$ = 3 runs × 40 ep on GPU)")
    lines.append("- **Priority 1D** (sMNIST periodicity: 3 conditions × 2 $\\lambda$ × 13 $\\omega$ × 3 seeds = 234 runs × 20 epochs; C has $T=1176$ = $1.5\\times$ length)")
    lines.append("")
    lines.append("| Integrator | sMNIST 20-ep run (1 CPU) | MG 50-ep run (1 CPU) | Total CPU-core-hours (P1B+1C+1D) | Wall-clock at 32 CPU cores |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")
    for integ in INTEG_ORDER:
        sm_s = cpu_map.get(("smnist", integ), {}).get("epoch_seconds", 0.0)
        mg_s = cpu_map.get(("mg_h25", integ), {}).get("epoch_seconds", 0.0)
        sm_run_h = (sm_s * 20) / 3600.0
        mg_run_h = (mg_s * 50) / 3600.0
        # 15 (1B) + 18 (1C abl) + 234*1.167 (1D, avg length factor 1.167) sMNIST runs + 15 MG runs + 3 N=128 runs (~3x)
        total_h = (15 + 18 + 234 * 1.167 + 9) * sm_run_h + 15 * mg_run_h
        wall_32 = total_h / 32.0
        lines.append(f"| `{integ}` | {sm_run_h:.2f} h | {mg_run_h:.2f} h | {total_h:.1f} core-h | **{wall_32:.1f} h** |")

    lines.append("\n## 5. Recommendation & Hard Stop\n")
    lines.append("Please review `integrator_validity_maps.pdf`, `integrator_compute_cost.pdf`, and the tables above, ")
    lines.append("and specify `SELECTED_INTEGRATOR` (e.g., `rk4_h1` or `euler_h025`) to proceed to Phase 2.\n")

    with open(out_md, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved {out_md}")


def main():
    vmaps = load_json(os.path.join(OUT_DIR, "validity_maps.json"))
    cost_cpu = load_json(os.path.join(OUT_DIR, "cost_cpu.json"))
    cost_gpu = load_json(os.path.join(OUT_DIR, "cost_cuda.json"))
    fid_paths = sorted(glob.glob(os.path.join(OUT_DIR, "coupled", "*", "fidelity_summary.json")))
    fidelity_rows = [load_json(p) for p in fid_paths]

    plot_cost_and_fidelity(cost_cpu, cost_gpu, fidelity_rows, os.path.join(OUT_DIR, "integrator_compute_cost.pdf"))
    write_comparison_md(vmaps, cost_cpu, cost_gpu, fidelity_rows, os.path.join(OUT_DIR, "integrator_comparison.md"))


if __name__ == "__main__":
    main()
