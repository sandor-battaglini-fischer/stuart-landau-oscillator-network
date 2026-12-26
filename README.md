# Matching Physical Dynamics to Computational Tasks in Oscillator Networks

Official code for **Matching Physical Dynamics to Computational Tasks in Oscillator Networks**
by Sándor Battaglini-Fischer, Miguel C. Soriano, Raul De Palma Aristides, Ingo Fischer, and Claudio R. Mirasso
*(Institute for Cross-Disciplinary Physics and Complex Systems — IFISC, CSIC–UIB, Palma de Mallorca, Spain)*.

- **Interactive companion website:** https://personal.ifisc.uib-csic.es/sandor/stuart-landau-network-explorer/
- **Single-oscillator regime visualizer:** https://github.com/sandor-battaglini-fischer/sl-osc-webapp

---

## Model

The Stuart–Landau Recurrent Neural Network (SL-RNN) couples $`N`$ homogeneous complex oscillators whose state $`\mathbf{z}(t) = \mathbf{z}_{\mathrm{real}}(t) + i\,\mathbf{z}_{\mathrm{imag}}(t) \in \mathbb{C}^N`$ evolves according to

```math
\dot{\mathbf{z}}(t) = (\lambda + i\omega)\mathbf{z}(t) + (\gamma_{\mathrm{real}} + i\gamma_{\mathrm{imag}})|\mathbf{z}(t)|^2 \odot \mathbf{z}(t) + \alpha \tanh\bigl(\mathbf{I}(t)\bigr),
```

with real-valued input and recurrent drive

```math
\mathbf{I}(t) = \mathbf{W}_{\mathrm{in}}\mathbf{u}(t) + \mathbf{b} + \frac{1}{\sqrt{N}}\mathbf{W}_{\mathrm{rec}}
\begin{bmatrix}
\mathbf{z}_{\mathrm{real}}(t) \\
\mathbf{z}_{\mathrm{imag}}(t)
\end{bmatrix},
```

and a final-step linear readout after $`T`$ discrete input steps,

```math
\hat{\mathbf{y}} = \mathbf{W}_{\mathrm{out}}
\begin{bmatrix}
\mathbf{z}_{\mathrm{real}}(T) \\
\mathbf{z}_{\mathrm{imag}}(T)
\end{bmatrix}
+ \mathbf{b}_{\mathrm{out}}.
```

Only the weights $`(\mathbf{W}_{\mathrm{in}}, \mathbf{b}, \mathbf{W}_{\mathrm{rec}}, \mathbf{W}_{\mathrm{out}}, \mathbf{b}_{\mathrm{out}})`$ are trained end-to-end via backpropagation through time (AdamW); the physical oscillator parameters $`(\lambda, \omega, \gamma_{\mathrm{real}}, \gamma_{\mathrm{imag}}, \alpha)`$ are held fixed. All paper results use fourth-order Runge–Kutta (RK4) integration with step size $`h = 1.0`$, weak input drive $`\alpha = 0.04`$, and isochronous nodes ($`\gamma_{\mathrm{imag}} = 0`$).

- `--dynamics` selects the full Stuart–Landau node (`sl`), the linear oscillator without the cubic term (`lo`), or the damped harmonic oscillator (`dho`, HORN with matched linear eigenvalues and $`2N`$ position + velocity readout).
- `--no-tanh` removes the input/recurrent $`\tanh`$ nonlinearity.
- `models/slon_fast.cpp` provides a fused C++ CPU kernel for RK4 forward and exact analytical backward passes.

---

## Setup

Dependencies are pinned in `uv.lock` (Python 3.12, PyTorch with CUDA on Linux). Using [uv](https://docs.astral.sh/uv/):

```bash
source env.sh && uv sync   # once: installs the locked environment
source env.sh              # activate the environment in each shell or job
```

*(Optional)* Compile the custom fused C++ CPU kernel (takes < 1 s with `g++`):

```bash
python models/build_slon_fast.py
```

Figures use LaTeX text rendering, so a TeX installation is required for plotting. MNIST, IMDb, and GloVe (6B, 100d) are downloaded into `data/` on first use; Mackey–Glass time series are generated automatically. Run all commands from the repository root; outputs are written to `results/`.

## Compute Environment & Hardware

All paper experiments were run on the **TalaIA HPC cluster** (BSAI / UIB, Slurm) with Python 3.12 and PyTorch 2.15.0 (pinned in `uv.lock`):

- **CPUs (primary for sweeps and $`N \le 128`$ training):** AMD EPYC 9655 (`x86_64`) compute nodes, running independent single-thread workers (`OMP_NUM_THREADS=1`) in parallel across 30–64 cores per job with the fused C++ RK4 kernel (`models/slon_fast.cpp`, `g++ -O3 -march=x86-64-v3`). For small recurrent networks ($`N \le 128`$) over long sequences ($`T = 50\text{--}1176`$), the fused CPU kernel avoids per-step GPU kernel-launch overhead and provides a 3–5× speedup over eager PyTorch.
- **GPUs:** NVIDIA L40S (48 GB) and NVIDIA B200 (180 GB) GPUs (CUDA 13) for GPU benchmarks and CUDA-accelerated training. All training scripts automatically use CUDA when available and also run cleanly on a standard workstation CPU/GPU (`--device cpu` or `--device cuda`).

---

## Quick Start

```bash
# IMDb sentiment classification (Table I)
python training/train_imdb.py --integrator rk4 --h 1.0 --epochs 40 --num-hidden 128 --lambda-param -0.05 --alpha 0.04

# Sequential MNIST (Table I)
python training/train_smnist.py --integrator rk4 --h 1.0 --epochs 40 --num-hidden 128 --lambda-param 0.0 --alpha 0.04

# Mackey–Glass prediction, H = 25 (Table I)
python training/train_mackey_glass.py --integrator rk4 --h 1.0 --epochs 40 --num-hidden 128 --horizon 25 --input-length 50 --lambda-param -0.05 --alpha 0.04
```

Each run writes `log.txt`, `metrics.json`, checkpoints, and diagnostics to `results/<task>/<timestamp>/`. Pass `--sweep-mode` to save only `log.txt` and `metrics.json`, or `--output-dir` to set a fixed output directory. Run any script with `--help` for all options.

---

## Reproducing Paper Figures

All experiments follow the training and sweep protocols in Appendix A (Tables IV and V) of the manuscript. Slurm job templates for HPC execution are provided in `scripts/prx_revision/`.

### Main Text

| Figure / Table | Description | Script(s) |
| --- | --- | --- |
| Fig. 1 | Isolated Stuart–Landau bifurcation diagram | `analysis/dynamics/stuart_landau_bifurcation.py --analytic-only` |
| Fig. 3 | Input signals for IMDb, sMNIST, and Mackey–Glass | `analysis/input_signal_analysis.py compare`, `... mg` |
| Table I & Fig. 4 | Best models ($`N = 128`$) & 2D $`(\lambda, \gamma_{\mathrm{real}})`$ regime maps | `analysis/prx_revision/phase4_paper_runner.py`, `phase4_paper_plots.py` |
| Fig. 5 | Network-size scaling & nonlinearity ablation summary | `analysis/prx_revision/phase5_full_fig5_fig6.py`, `analysis/prx_revision2/plot_fig5_fig6_summary.py` |
| Fig. 6 | Mackey–Glass forecast-horizon dependence ($`H \le 50`$) | `analysis/prx_revision/phase3_task5_mg_horizon.py`, `analysis/prx_revision2/plot_fig_s4_vertical.py` |
| Fig. 7 | PCA of trained final states $`\mathbf{z}(T)`$ | `analysis/prx_revision/phase4_fig7_pca.py` |
| Fig. 8 | Finite-sequence reset IPC & mean memory lag across $`\lambda`$ | `analysis/prx_revision2/compute_reset_ipc_split.py`, `plot_capacity_handoff_single_split.py` |
| Fig. 9 | Trained final-state amplitude & phase-alignment distributions | `analysis/prx_revision/phase4_imdb_vs_smnist_amp_phase.py`, `analysis/prx_revision2/plot_amp_phase_dist_compact.py` |

### Supplemental Material

| Figure | Description | Script(s) |
| --- | --- | --- |
| Fig. S1 | Autonomous ($`\mathbf{u}(t) = 0`$) trained network vs. isolated node maps | `analysis/prx_revision/phase2_autonomous_regime_maps.py` |
| Fig. S2 | Full $`(\lambda, \gamma_{\mathrm{real}})`$ regime maps across $`N \in \{1, 2, 4, 9, 50\}`$ | `analysis/prx_revision/phase6_regime_maps_by_N.py` |
| Figs. S3–S4 | Full training curves for scaling and nonlinearity ablation | `analysis/prx_revision/phase5_full_fig5_fig6.py` |
| Fig. S5 | sMNIST pixel-value reconstruction from final state $`\mathbf{z}(T)`$ | `training/train_smnist_pixel_values.py` |
| Fig. S6 | sMNIST input periodicity & frequency-matching controls | `analysis/prx_revision/phase2_train_runner.py`, `phase2_analyze.py` |
| Fig. S7 | IMDb frozen-embedding & linear/leaky-integrator baselines | `analysis/prx_revision/phase3_task4_imdb_full.py` |
| Figs. S8–S9 | Detailed amplitude/phase logit-margin scatter & polar distributions | `analysis/prx_revision/phase4_imdb_vs_smnist_amp_phase.py`, `analysis/prx_revision2/plot_amp_phase_dist_compact.py` |
| Fig. S10 | Standard continuous-driving IPC & ESP diagnostic (untrained) | `analysis/prx_revision/phase3_task6_ipc.py` |
| Fig. S11 | Standard IPC of trained vs. untrained networks | `analysis/prx_revision/phase3_task6_ipc_trained.py` |
| Fig. S12 | Fading-memory to phase-clock handoff under fixed initial state | `analysis/prx_revision/phase3_task6c_handoff.py` |

---

## Repository Layout

```text
models/        SLON (Stuart–Landau), HORN (damped harmonic oscillator), and fused C++ RK4 kernel
training/      Standalone training scripts for IMDb, sMNIST, Mackey–Glass, and sMNIST pixel reconstruction
experiments/   Grid search, scaling, nonlinearity ablation, and parameter sweep frameworks
analysis/      Paper figure generation, dynamics, IPC, and readout-state analysis scripts
scripts/       Slurm batch scripts for reproducing sweeps and paper figures on HPC clusters
utils/         Model factory, run directory management, manifold analysis, and plotting utilities
examples/      Minimal example of an untrained network driven by a sine pulse
```

---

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
