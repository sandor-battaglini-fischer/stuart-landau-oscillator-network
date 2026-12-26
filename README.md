# Matching Physical Dynamics to Computational Tasks in Oscillator Networks

Official code for the paper:

> **Matching Physical Dynamics to Computational Tasks in Oscillator Networks**
> Sándor Battaglini-Fischer, Miguel C. Soriano, Raul De Palma Aristides, Ingo Fischer, and Claudio R. Mirasso
> Institute for Cross-Disciplinary Physics and Complex Systems (IFISC), CSIC–UIB, Palma de Mallorca, Spain

Companion resources:
- **Interactive companion website:** https://personal.ifisc.uib-csic.es/sandor/stuart-landau-network-explorer/
- **Single-oscillator regime visualizer:** https://github.com/sandor-battaglini-fischer/sl-osc-webapp

## Model

The Stuart–Landau Recurrent Neural Network (SL-RNN) couples $N$ homogeneous complex oscillators:

$$\dot{\mathbf{z}}(t) = (\lambda + i\omega)\mathbf{z}(t) + (\gamma_{\text{real}} + i\gamma_{\text{imag}})|\mathbf{z}(t)|^2 \odot \mathbf{z}(t) + \alpha \tanh\!\left(\mathbf{W}_{\text{in}}\mathbf{u}(t) + \mathbf{b} + \frac{1}{\sqrt{N}}\mathbf{W}_{\text{rec}}\begin{bmatrix}\mathbf{z}_{\text{real}}(t)\\\mathbf{z}_{\text{imag}}(t)\end{bmatrix}\right)$$

Only the input, recurrent, and final-step linear readout weights are trained end-to-end via backpropagation through time (AdamW); the physical oscillator parameters $(\lambda, \omega, \gamma_{\text{real}}, \gamma_{\text{imag}}, \alpha)$ are held fixed. All paper results use fourth-order Runge–Kutta (RK4) integration with step size $h = 1.0$, weak input drive $\alpha = 0.04$, and isochronous nodes ($\gamma_{\text{imag}} = 0$).

- `--dynamics` selects the full Stuart–Landau node (`sl`), the linear oscillator without the cubic term (`lo`), or the damped harmonic oscillator (`dho`, HORN with matched linear eigenvalues and $2N$ position+velocity readout).
- `--no-tanh` removes the input/recurrent $\tanh$ nonlinearity.
- `models/slon_fast.cpp` provides a fused C++ CPU kernel for RK4 forward and analytical backward passes.

## Setup

Dependencies are pinned in `uv.lock` (Python 3.12, PyTorch with CUDA on Linux). With [uv](https://docs.astral.sh/uv/):

```bash
source env.sh && uv sync   # once: installs the locked environment
source env.sh              # activate environment in each shell or job
```

Optional: compile the fused C++ CPU kernel (takes < 1 s with `g++`):

```bash
python models/build_slon_fast.py
```

Figures use LaTeX text rendering, so a TeX installation is required for plotting. MNIST, IMDb, and GloVe (6B, 100d) are downloaded into `data/` on first use; Mackey–Glass time series are generated automatically. Run all commands from the repository root; outputs are written to `results/`.

## Quick Start (Training)

```bash
python training/train_imdb.py --integrator rk4 --h 1.0 --epochs 40 --num-hidden 128 --lambda-param -0.05 --alpha 0.04
python training/train_smnist.py --integrator rk4 --h 1.0 --epochs 40 --num-hidden 128 --lambda-param 0.0 --alpha 0.04
python training/train_mackey_glass.py --integrator rk4 --h 1.0 --epochs 40 --num-hidden 128 --horizon 25 --input-length 50 --lambda-param -0.05 --alpha 0.04
python training/train_smnist_pixel_values.py --epochs 20
```

Each run writes `log.txt`, `metrics.json`, checkpoints, and diagnostics to `results/<task>/<timestamp>/`. Pass `--sweep-mode` to save only `log.txt` and `metrics.json`, or `--output-dir` to set a fixed destination. See `--help` on each script for all options.

## Reproducing Paper Figures

All experiments follow the training and sweep protocols in Appendix A (Tables IV and V) of the manuscript.

### Main Text

| Figure / Table | Description | Script(s) |
| --- | --- | --- |
| Fig. 1 | Isolated Stuart–Landau bifurcation diagram | `analysis/dynamics/stuart_landau_bifurcation.py --analytic-only` |
| Fig. 3 | Input signals for IMDb, sMNIST, and Mackey–Glass | `analysis/input_signal_analysis.py compare` and `... mg` |
| Table I & Fig. 4 | Best models ($N=128$) & 2D $(\lambda, \gamma_{\text{real}})$ regime maps | `analysis/prx_revision/phase4_paper_runner.py`, `analysis/prx_revision/phase4_paper_plots.py` |
| Fig. 5 | Network-size scaling & nonlinearity ablation summary | `analysis/prx_revision/phase5_full_fig5_fig6.py`, `analysis/prx_revision2/plot_fig5_fig6_summary.py` |
| Fig. 6 | Mackey–Glass forecast-horizon dependence ($H \le 50$) | `analysis/prx_revision/phase3_task5_mg_horizon.py`, `analysis/prx_revision2/plot_fig_s4_vertical.py` |
| Fig. 7 | PCA of trained final states $z(T)$ | `analysis/prx_revision/phase4_fig7_pca.py` |
| Fig. 8 | Finite-sequence reset IPC & mean memory lag across $\lambda$ | `analysis/prx_revision2/compute_reset_ipc_split.py`, `analysis/prx_revision2/plot_capacity_handoff_single_split.py` |
| Fig. 9 | Trained final-state amplitude & phase-alignment distributions | `analysis/prx_revision/phase4_imdb_vs_smnist_amp_phase.py`, `analysis/prx_revision2/plot_amp_phase_dist_compact.py` |

### Supplemental Material

| Figure | Description | Script(s) |
| --- | --- | --- |
| Fig. S1 | Autonomous ($u(t)=0$) trained network vs. isolated node maps | `analysis/prx_revision/phase2_autonomous_regime_maps.py` |
| Fig. S2 | Full $(\lambda, \gamma_{\text{real}})$ maps across $N \in \{1, 2, 4, 9, 50\}$ | `analysis/prx_revision/phase6_regime_maps_by_N.py` |
| Figs. S3–S4 | Full training curves for scaling and nonlinearity ablation | `analysis/prx_revision/phase5_full_fig5_fig6.py` |
| Fig. S5 | sMNIST pixel-value reconstruction from final state $z(T)$ | `training/train_smnist_pixel_values.py` |
| Fig. S6 | sMNIST input periodicity & frequency-matching controls | `analysis/prx_revision/phase2_train_runner.py`, `analysis/prx_revision/phase2_analyze.py` |
| Fig. S7 | IMDb frozen-embedding & linear/leaky-integrator baselines | `analysis/prx_revision/phase3_task4_imdb_full.py` |
| Figs. S8–S9 | Detailed amplitude/phase logit-margin scatter & polar distributions | `analysis/prx_revision/phase4_imdb_vs_smnist_amp_phase.py`, `analysis/prx_revision2/plot_amp_phase_dist_compact.py` |
| Fig. S10 | Standard continuous-driving IPC & ESP diagnostic (untrained) | `analysis/prx_revision/phase3_task6_ipc.py` |
| Fig. S11 | Standard IPC of trained vs. untrained networks | `analysis/prx_revision/phase3_task6_ipc_trained.py` |
| Fig. S12 | Fading-memory to phase-clock handoff under fixed initial state | `analysis/prx_revision/phase3_task6c_handoff.py` |

Slurm job templates for cluster execution are provided in `scripts/prx_revision/`.

## Repository Layout

```
models/        SLON (Stuart–Landau), HORN (damped harmonic oscillator), and fused C++ RK4 kernel
training/      Standalone training scripts for IMDb, sMNIST, Mackey–Glass, and sMNIST pixel reconstruction
experiments/   Grid search, scaling, nonlinearity ablation, and parameter sweep frameworks
analysis/      Paper figure generation, dynamics, IPC, and readout-state analysis scripts
scripts/       Slurm batch scripts for reproducing sweeps and paper figures on HPC clusters
utils/         Model factory, run directory management, manifold analysis, and plotting utilities
examples/      Minimal example of an untrained network driven by a sine pulse
```

## Citation

```bibtex
@article{battaglini_fischer_2026_slrnn,
  title   = {Matching Physical Dynamics to Computational Tasks in Oscillator Networks},
  author  = {Battaglini-Fischer, S{\'a}ndor and Soriano, Miguel C. and De Palma Aristides, Raul and Fischer, Ingo and Mirasso, Claudio R.},
  year    = {2026}
}
```

## License

Released under the [MIT License](LICENSE).
