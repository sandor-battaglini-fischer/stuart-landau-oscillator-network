# Phase 4 — Final Paper-Consistent `rk4_h1` Reruns & Replacement Figures

**Target:** PRX Intelligence manuscript (*Role of Task Structure, Dynamical Regimes and Dimensionality for Computing with Oscillator Networks*)  
**All outputs & replacement figures saved under:** `results/prx_revision/phase4_paper_figures/` (never overwriting legacy `euler_h1` checkpoints or figures).  
**Integrator & Data Protocol:** `rk4_h1` (`integrator="rk4"`, `h=1.0`, `substeps=1`, zero-order hold on $u(t)$, recurrent feedback recomputed at every RK4 stage). All Mackey-Glass runs use leakage-free `--strict-windows`.  
**Plotting Style:** All replacement plots use the manuscript's exact palette and typography from `utils/plotting_utils/style.py` (`thesis_blue`, `ifisc_green`, `thesis_red`, `lga_heatmaps.make_task_cmap`, and the 6-variant palette from `nonlinearity_ablation_sweep.py`), saved as both vector `.pdf` and 200-DPI `.png`.

---

## Tier 1: Must Rerun (Blocking Submission)

| # | Paper Target | Experiment Key (`phase4_paper_runner.py`) | Configuration | Runs | Slurm Script & Est. Walltime |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **1** | sMNIST Periodicity Control (`D_irreg`) | *(already running: Job `223328`)* | $T=1176$, irregular zero-padding, $\lambda \in \{-0.10, +0.10\}$, $13\ \omega$, 3 seeds | 78 | Already running (`cn1013`, finishes ~22:30; auto-updates `smnist_periodicity_rk4.pdf`) |
| **2** | **Table I** Headline sMNIST ($N=128$) | `t1_table1_smnist_n128_lam0` | $N=128, \lambda=0.00$ (true ODE optimum), $\omega=2\pi/28$, 40 ep, patience 10, 3 seeds | 3 | `scripts/prx_revision/phase4_t1_table1_smnist_n128.sbatch` (3 cores, ~10 h) |
| **3a** | **Fig. 4d** MG $H=25$ 2D Regime Map | `t1_fig4d_mg_map` | $N=50, L=50, \omega=0.15, \gamma_{\mathrm{imag}}=0$, $11\times 11$ grid ($\lambda \in [-0.5,0.5]$, $\gamma_{\mathrm{real}} \in [-0.1,0.1]$), 1 seed, 25 ep, `--strict-windows` | 121 | `scripts/prx_revision/phase4_t1_fig4d_mg_map.sbatch` (32 cores, ~2 h) |
| **3b** | **Fig. 4b** sMNIST 2D Regime Map | `t1_fig4b_smnist_map` | $N=50, \omega=2\pi/28, \gamma_{\mathrm{imag}}=0$, $11\times 11$ grid ($\lambda \in [-0.5,0.5]$, $\gamma_{\mathrm{real}} \in [-0.1,0.1]$), 1 seed, 25 ep | 121 | `scripts/prx_revision/phase4_t1_fig4b_smnist_map.sbatch` (32 cores, ~18 h) |
| **4** | **Fig. 6d** MG $H=25$ Nonlinearity Ablation | `t1_fig6d_mg_ablation` | $N=50, \lambda=-0.05, \omega=0.15$, 6 Table II variants (`SL`, `SL w/o tanh`, `LO`, `LO w/o tanh`, `DHO`, `DHO w/o tanh`), 5 seeds, 50 ep, `--strict-windows` | 30 | `scripts/prx_revision/phase4_t1_fig6d_mg_ablation.sbatch` (30 cores, ~1.5 h) |

---

## Tier 2: Strongly Recommended for 100% Unified `rk4_h1` Consistency

| # | Paper Target | Experiment Key (`phase4_paper_runner.py`) | Configuration | Runs | Slurm Script & Est. Walltime |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **5a + 7** | **Fig. 5d** MG $H=25$ Scaling **+ Table I** MG $H=25$ ($N=128$) | `t2_fig5d_mg_scaling` | $N \in \{1, 2, 4, 9, 50, 128\}$, $\lambda=-0.05, \omega=0.15$, 5 seeds, 50 ep, `--strict-windows` *(includes $N=128$ headline for Table I)* | 30 | `scripts/prx_revision/phase4_t2_fig5d_mg_scaling.sbatch` (30 cores, ~2 h) |
| **5b** | **Fig. 5b** sMNIST Scaling | `t2_fig5b_smnist_scaling` | $N \in \{1, 2, 4, 9, 16, 25, 50, 128\}$, $\lambda=0.00, \omega=2\pi/28$, 3 seeds, 20 ep (40 ep for $N=128$) | 24 | `scripts/prx_revision/phase4_t2_fig5b_smnist_scaling.sbatch` (24 cores, ~12 h) |
| **6** | **Fig. 7b/c** (PCA Final States) & **Fig. 10** (Appendix B sMNIST Amp/Phase) | `t2_fig7b_smnist_n16_ckpt` + `phase4_paper_plots.py --readout` | Trains 1 sMNIST $N=16, \lambda=0.00$ checkpoint (<1 h) + reuses existing MG $H=25$ $N=50, \lambda=-0.05$ `rk4_h1` checkpoint from Priority 1C.2; runs `utils/plotting_utils/readout_state.py` | 1 | `scripts/prx_revision/phase4_t2_fig7_fig10_readout.sbatch` (4 cores, ~1 h) |

---

## Tier 3: Do NOT Rerun (Keep As-Is)

- **All IMDb figures & Table I entry (Fig. 4a, 5a, 6a, 7a, 9, Table I):** Phase 1 proved `euler_h1` is already converged to the continuous-time ODE on IMDb ($|\Delta| = 0.032\%$). State this explicitly in Methods, and include the Phase 3 Task 4 linear/leaky baseline table.
- **All MG $H=1$ figures (Fig. 4c, 5c, 6c):** $H=1$ is solved by linear damped dynamics ($R^2 = 100\%$ for Ridge). Keep existing plots and plug the Phase 3 Task 5 `--strict-windows` `rk4_h1` number (`99.91 ± 0.01%`) into Table I.

---

## Output Directory Layout

Every run saves `config.json`, `metrics.csv`, `checkpoint_best.pt`, and `run_summary.json`. Aggregated tables and paper-style figures are written to:

```
results/prx_revision/phase4_paper_figures/
├── table1_smnist_n128_lam0/       # Item 2 runs
├── fig4d_mg_h25_map/              # Item 3a runs (121 pts)
├── fig4b_smnist_map/              # Item 3b runs (121 pts)
├── fig6d_mg_h25_ablation/         # Item 4 runs (30 runs)
├── fig5d_mg_h25_scaling/          # Item 5a + Item 7 runs (30 runs)
├── fig5b_smnist_scaling/          # Item 5b runs (24 runs)
├── fig7b_smnist_n16_ckpt/         # Item 6 sMNIST N=16 checkpoint
├── fig7b_smnist_readout/          # Item 6 Fig. 7b (PCA) & Fig. 10 (amp/phase)
├── fig7c_mg_h25_readout/          # Item 6 Fig. 7c (MG H=25 PCA)
├── plots/                         # All paper-styled replacement PDFs & PNGs
│   ├── fig4b_smnist_regime_map_rk4.{pdf,png}
│   ├── fig4d_mg_h25_regime_map_rk4.{pdf,png}
│   ├── fig5b_smnist_scaling_rk4.{pdf,png}
│   ├── fig5d_mg_h25_scaling_rk4.{pdf,png}
│   ├── fig6b_smnist_ablation_rk4_paper.{pdf,png}
│   └── fig6d_mg_h25_ablation_rk4.{pdf,png}
└── summary.md                     # Aggregated Phase 4 tables & Table I summary
```

## Quick Launch Commands

```bash
# Tier 1 (must rerun)
sbatch scripts/prx_revision/phase4_t1_table1_smnist_n128.sbatch
sbatch scripts/prx_revision/phase4_t1_fig4d_mg_map.sbatch
sbatch scripts/prx_revision/phase4_t1_fig4b_smnist_map.sbatch
sbatch scripts/prx_revision/phase4_t1_fig6d_mg_ablation.sbatch

# Tier 2 (unified rk4_h1 consistency)
sbatch scripts/prx_revision/phase4_t2_fig5d_mg_scaling.sbatch
sbatch scripts/prx_revision/phase4_t2_fig5b_smnist_scaling.sbatch
sbatch scripts/prx_revision/phase4_t2_fig7_fig10_readout.sbatch

# Regenerate all paper-style plots & summary.md at any time
sbatch scripts/prx_revision/phase4_plot_all.sbatch
```
