# SL-RNN Simulation, Audit & Verification Runbook

**Target:** PRX Intelligence manuscript (*Role of Task Structure, Dynamical Regimes and Dimensionality for Computing with Oscillator Networks*)  
**Deadline:** Main results ready by **11 December 2026** (submission 17 December).  
**Audience:** Autonomous coding agent or researcher operating on `stuart-landau-oscillator-network`.

---

## 0. Global Rules & Compute Strategy (Read Before Running)

### A. Substep & Integrator Rules (MANDATORY)
- The time interval between successive external inputs $u(t)$ always remains $\Delta t = 1$.
- Hold $u(t)$ constant across all substeps/stages within sample $t$ (zero-order hold).
- **Recompute the recurrent feedback** $I(t)$ from the updated state $z$ at **every substep or RK stage**.
- **Do NOT rescale** $(\lambda, \omega, \gamma_{\text{real}}, \gamma_{\text{imag}}, \alpha)$ when changing $h$ or the integrator.
- **Candidate integrators to benchmark in Phase 1:**
  1. `euler_h1`: Forward Euler, $h = 1.0$ ($K = 1$, 1 RHS eval/sample) — current baseline.
  2. `euler_h025`: Forward Euler, $h = 0.25$ ($K = 4$, 4 RHS evals/sample) — work-plan control.
  3. `rk4_h1`: Classical 4th-order Runge-Kutta, $h = 1.0$ ($K = 1$, 4 RHS evals/sample) — continuous-time candidate.

### B. CPU vs. GPU Parallelization Strategy
Because $N = 50$ matrix multiplications are tiny, PyTorch is **loop/dispatch-bound** over sequential steps rather than compute-bound.
1. **Multi-CPU sweeps (recommended when GPUs are scarce):**
   - Run **1 independent job per CPU core** (via Slurm job arrays, GNU `parallel`, or `xargs -P`).
   - **CRITICAL:** Pin threads per process to prevent thread thrashing:
     ```bash
     export OMP_NUM_THREADS=1
     export MKL_NUM_THREADS=1
     export OPENBLAS_NUM_THREADS=1
     export TORCH_NUM_THREADS=1
     ```
     (Also call `torch.set_num_threads(1)` inside the Python entry point.)
2. **Reserve GPUs for:** $N = 128$ (Table I), long sequences ($T = 1176$), or whichever tasks Phase 1 shows are significantly faster on GPU.
3. **Optional speedup:** If the recurrent loop is pure Python, test `@torch.jit.script` on the time loop and verify identical gradients against the uncompiled loop on a 10-step dry run.

---

## 1. Phase 0 — Repository Audit & Mandatory Methodological Checks

**Agent Instructions:** Complete and log all checks in `results/prx_revision/audit/methodological_checks.md` **before** launching any training jobs. Do not silently fix bugs without logging them.

1. **Mackey-Glass split leakage check:**
   - Inspect windowing and train/val/test split code ($L = 50, H \in [1, 50]$).
   - Verify raw samples used for inputs or targets do **not** overlap across splits (including $H_{\max} = 50$).
   - If overlap exists, fix by constructing windows strictly within contiguous segments or inserting a gap $\ge L + H_{\max}$. Log exact sample counts and index boundaries.
2. **Validation-only model selection check:**
   - Audit all training loops (IMDb, sMNIST, MG) to confirm early stopping, checkpoint selection, and hyperparameter tuning use **validation** data only, never test data. Flag and fix any violations.
3. **Integrator implementation & gradient check:**
   - Implement `euler_h025` ($K=4$) and `rk4_h1` cleanly in the model code alongside `euler_h1`.
   - Verify autograd gradients for all three integrators against finite differences on a short sequence ($T = 10, N = 8$).
4. **Clean output structure:**
   - Save all new runs under `results/prx_revision/<phase_or_task>/` with `config.json` (hyperparameters, seed, integrator, $h$, $K$, device, git hash), `metrics.csv`, `checkpoint_best.pt`, `summary.md`, and vector figures (`.pdf`).
   - **Never overwrite existing $h = 1$ checkpoints or logs.**

---

## 2. Phase 1 — Integrator Limits & Compute Cost Benchmark (HARD STOP GATE)

**Goal:** Map the exact parameter ranges where `euler_h1`, `euler_h025`, and `rk4_h1` achieve sufficient numerical accuracy on each task, alongside their wall-clock compute cost on CPU and GPU.

### 1.1 Isolated-Node Validity Maps (Fast, CPU)
Compare `euler_h1`, `euler_h025`, and `rk4_h1` against a gold-standard reference (`rk4` at $h = 0.01$, $T = 2000$):
- **Parameter grid:**
  - $\lambda \in [-0.5, 0.5]$ (step $0.05$, plus exact $\{-0.05, 0.0, +0.05\}$)
  - $\omega \in [0.02, 0.36]$ (step $0.02$, explicitly including $\omega_{\text{IMDb}} = 2\pi/175 \approx 0.036$, $\omega_{\text{MG}} = 0.15$, $\omega_{\text{sMNIST}} = 2\pi/28 \approx 0.224$)
  - $\gamma_{\text{real}} = -0.1$, $\gamma_{\text{imag}} \in \{0.0, 0.1\}$
- **Sufficiency criteria (mark each $(\lambda, \omega)$ point as PASS / FAIL):**
  - Linear decay/growth rate error $|\text{rate} - \lambda| < 0.005$ (or $< 5\%$ relative error for $|\lambda| \ge 0.1$)
  - Rotation frequency error $|\text{rot} - \omega| / \omega < 2\%$
  - Limit-cycle radius error $|r_T - r_{\text{ref}}| < 0.02$ (for $\lambda > 0$) and **no spurious limit cycle** ($r_T < 0.05$ from $|z_0| = 10^{-4}$ at $\lambda = 0$).

### 1.2 Task-Level Coupled Accuracy & Compute Cost Benchmark
For each task (**IMDb** $N=9, T=175$; **MG $H=25$** $N=50, L=50$; **sMNIST** $N=50, T=784$) and each of the 3 integrators (`euler_h1`, `euler_h025`, `rk4_h1`):
1. **Compute cost:** Measure wall-clock seconds per epoch and peak RAM/VRAM on:
   - 1 CPU core (`OMP_NUM_THREADS=1`, `--device cpu`)
   - 1 GPU (`--device cuda`, if available)
2. **Coupled ODE fidelity (1 seed, standard epochs):**
   - Train at the most sensitive regime per task:
     - IMDb: $\lambda = -0.08$
     - MG $H = 25$: $\lambda \in \{-0.05, 0.0\}$
     - sMNIST: $\lambda \in \{-0.05, 0.0, +0.10\}$
   - Freeze the best-validation checkpoint and re-evaluate on the test set using **RK4 at $h = 0.25$ ($K = 4$)** as the continuous-time reference.
   - Record: (a) trained test metric, (b) frozen RK4-$h=0.25$ test metric, (c) metric drop $|\Delta \text{metric}|$ (PASS if $< 1.0\%$), and (d) max relative state error.

### 1.3 Phase 1 Deliverables & HARD STOP
Generate in `results/prx_revision/phase1_integrator_benchmark/`:
1. `integrator_validity_maps.pdf`: 3-panel $(\lambda, \omega)$ validity plot (one per integrator) showing PASS/FAIL regions, error contours, and horizontal dashed lines for $\omega_{\text{IMDb}}, \omega_{\text{MG}}, \omega_{\text{sMNIST}}$.
2. `integrator_compute_cost.pdf`: Bar/scatter plot of epoch time (CPU vs. GPU) and frozen-weight ODE fidelity drop per task and integrator.
3. `integrator_comparison.md`: Summary table of parameter validity ranges, coupled fidelity drops, and estimated total wall-clock hours for Phase 2 under each integrator.

> **HARD STOP FOR AGENT:**  
> **DO NOT PROCEED TO PHASE 2 AUTOMATICALLY.**  
> Present `integrator_comparison.md` and the two PDFs to the user. Wait for the user to explicitly specify `SELECTED_INTEGRATOR` (e.g., `rk4_h1` or `euler_h025`) before launching Phase 2.

---

## 3. Phase 2 — Priority 1 Experiments (Run with `SELECTED_INTEGRATOR`)

Start every new training configuration with **3 independent random seeds** (`seeds = [0, 1, 2]`). Expand to 10 seeds only after Priority 1 is complete.

*Note: Do NOT rerun IMDb or Mackey-Glass $H = 1$ regime sweeps; existing checks already confirm $h = 1$ is converged for them.*

### Priority 1A — Autonomous Dynamics of Trained Networks (No Retraining; CPU)
*Can be run immediately after Phase 0 using existing checkpoints, and repeated on new `SELECTED_INTEGRATOR` checkpoints.*
- **Inputs:** Saved checkpoints for IMDb ($N=9$ or $25$, $\lambda = -0.08, -0.05, 0, 0.1$), sMNIST ($N=50$, $\lambda = -0.05, 0, 0.1$), MG $H=1$ ($\lambda=-0.2$), and MG $H=25$ ($\lambda = -0.1, -0.05, 0, 0.1$).
- **Protocol:** Present 32 test sequences $\rightarrow$ set $u(t) = 0$ (keep $W_{\text{rec}}, b, \tanh$) $\rightarrow$ evolve $T_{\text{auto}} = 1000$ units (both at trained integrator and at RK4 $h = 0.05$). Repeat with $\|\delta z\| = 10^{-3}$ perturbations, isolated-node control ($W_{\text{rec}}=0, b=0$), bias-only ($W_{\text{rec}}=0$), and recurrence-only ($b=0$).
- **Deliverable:** Mean $|z|$, temporal RMS (final 200 units), step residual, dominant FFT frequency, regime label (`fixed point` / `periodic` / `complex`), and phase-plane/amplitude traces in `results/prx_revision/task1_autonomous/`.

### Priority 1B — Numerical Integration Control on sMNIST
- **Fixed:** Original sMNIST ($T=784$), $N=50$, $\omega = 2\pi/28$, $\gamma_{\text{real}} = -0.10$, $\gamma_{\text{imag}} = 0.0$, $\alpha = 0.04$, Table IV training hyperparameters, 3 seeds.
- **Sweep:** $\lambda \in \{-0.10, -0.05, 0.0, +0.05, +0.10\}$, comparing `euler_h1` vs. `SELECTED_INTEGRATOR`.
- **Deliverable:** Accuracy vs. $\lambda$ with isolated-node $\lambda_c$ marked in `results/prx_revision/task3_smnist_step_size/`.

### Priority 1C — Targeted Manuscript-Critical Reruns (with `SELECTED_INTEGRATOR`)
1. **sMNIST Nonlinearity Ablation (Fig. 6b):** $N=50, \lambda=-0.05, \omega=2\pi/28, \gamma_{\text{real}}=-0.1, \gamma_{\text{imag}}=0, \alpha=0.04$, 3 seeds, all 6 Table II variants (`SL`, `SL w/o tanh`, `LO`, `LO w/o tanh`, `DHO`, `DHO w/o tanh`).
2. **Mackey-Glass $H = 25$ 1D $\lambda$-sweep (CPU-friendly):** $N=50, \omega=0.15, \gamma_{\text{real}}=-0.1, \gamma_{\text{imag}}=0, \alpha=0.04$, $\lambda \in \{-0.20, -0.10, -0.05, 0.0, +0.10\}$, 3 seeds.
3. **Table I Headline sMNIST Model:** $N=128$, **$\lambda = +0.10$** (genuinely supercritical), $\omega=2\pi/28, \gamma_{\text{real}}=-0.1, \gamma_{\text{imag}}=0, \alpha=0.04$, 3 seeds.

### Priority 1D — Input Periodicity & Oscillator Frequency on sMNIST (with `SELECTED_INTEGRATOR`)
- **Fixed:** $N=50, \gamma_{\text{real}}=-0.10, \gamma_{\text{imag}}=0.0, \alpha=0.04$, 3 seeds.
- **Regimes:** $\lambda \in \{-0.10, +0.10\}$.
- **Frequencies:** $\omega \in \{0.05, 0.075, 0.10, 0.125, 0.150, 0.175, 0.20, 0.2244, 0.25, 0.275, 0.30, 0.325, 0.35\}$.
- **Conditions (run A–C first; add D only if C shifts the peak):**
  - **A.** Original sMNIST ($T=784, P=28$).
  - **B.** Permuted MNIST (one fixed random permutation across all splits).
  - **C.** Modified periodicity: insert 14 zeros after each row including final row ($T=1176, P=42$).
  - **D.** Length-matched control (conditional): insert 392 zeros irregularly with a fixed pattern, preserving pixel order.
- **Deliverable:** Input power spectra (FFT) + accuracy vs. $\omega$ with vertical lines at $2\pi/28$ and $2\pi/42$ in `results/prx_revision/task2_smnist_periodicity/`.

### Priority 1E — Conditional Gate for 2D Regime Maps (Fig. 4b & 4d)
- **If** Priority 1B & 1C 1D $\lambda$-slices match the $h=1$ qualitative regimes: **SKIP** 2D reruns unless spare compute remains.
- **If** either 1D slice changes qualitatively: rerun **only** that 2D map with `SELECTED_INTEGRATOR` at $\gamma_{\text{imag}} = 0.0$ ($11 \times 11 = 121$ grid points, 1 seed, 25 epochs). Abort individual points on NaN/`|z| > 1e3`.

---

## 4. Phase 3 — Priority 2 Desirable Controls (CPU-Friendly; Run After Phase 2)

1. **Task 4 — IMDb Linear Baselines:** Compare (i) mean pooling of valid embeddings + linear classifier, (ii) 2D non-oscillatory leaky integrator (leak tuned on val), (iii) linear damped oscillator w/o $\tanh$ ($N=1$), (iv) full SL ($N=1$). Report test accuracy (3–10 seeds), padding handling, and parameter counts (with/without embeddings).
2. **Task 5 — Mackey-Glass Forecast Horizon Dependence:** Reuse existing runs first; fill $H \in \{1, 5, 10, 15, 25, 35, 50\}$ using leakage-free splits. Add persistence ($\hat{y} = u(T)$) and linear ridge regression baselines on identical test windows. Deliverable: 3-panel PDF (best val $\lambda$ vs. $H$; $R^2$ vs. $H$ by $N$; linear vs. nonlinear vs. baselines).

---

## 5. Agent Failsafe Rules

- **Fail-fast dry run:** Before any multi-seed sweep, run a 1-epoch dry run (`--epochs 1 --seeds 1`) to verify loss decreases, no NaNs occur, and outputs write cleanly.
- **Blow-up guard:** Abort any run where `torch.isnan(loss)` or `|z|.max() > 1e3`, log `"status": "diverged"` in `metrics.csv`, and continue.
- **OOM guard:** If a GPU run hits CUDA OOM, halve batch size with 2x gradient accumulation (keeping effective batch size 64) and log in `config.json`.
- **Master report:** After Phase 2 completes, write `results/prx_revision/FINAL_REPORT.md` summarizing all tables, figures, and any negative/inconclusive findings before starting Phase 3.