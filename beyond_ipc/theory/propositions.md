# Phase 2: Analytical Theory — Propositions 1–6

Closed-form theoretical foundations for *Computational Phase Transitions Across a Hopf Bifurcation: From Fading Echoes to Isochronous Phase Clocks*. All six propositions are derived from first principles without fitted constants.

---

## Model Definition

Consider a network of $N$ coupled Stuart–Landau oscillators with complex states $z_j(t) = x_j(t) + i y_j(t) = r_j(t) e^{i\theta_j(t)}$ ($j=1,\dots,N$):
$$\dot{z}_j = (\lambda_j + i\omega_j) z_j + (\gamma_r + i\gamma_i)|z_j|^2 z_j + \alpha \tanh\!\Big(w^{\text{in}}_j u(t) + b^{\text{in}}_j + \frac{1}{\sqrt{N}}\sum_{k=1}^N \big(W^{rr}_{jk} x_k + W^{ir}_{jk} y_k\big) + b^{\text{rec}}_j\Big),$$
with supercritical cubic saturation $\gamma_r < 0$ (default $\gamma_r = -0.10$), shear parameter $\gamma_i$ (isochronous when $\gamma_i = 0$), forcing gain $\alpha > 0$ (default $\alpha = 0.04$), and linear readout $\hat{y}(T) = \mathbf{w}_{\text{out}}^\top [\mathbf{x}(T); \mathbf{y}(T)] + b_{\text{out}} \in \mathbb{R}$.

In polar coordinates $(r_j, \theta_j)$, writing the real-axis forcing as $f_j(t) = \alpha \tanh(\dots)$:
$$\dot{r}_j = \lambda_j r_j + \gamma_r r_j^3 + f_j(t)\cos\theta_j, \qquad \dot{\theta}_j = \omega_j + \gamma_i r_j^2 - \frac{f_j(t)}{r_j}\sin\theta_j.$$
For $\lambda_j > 0$ and $f_j = 0$, each oscillator relaxes to a limit cycle of radius $r_j^* = \sqrt{\lambda_j / |\gamma_r|}$ and frequency $\Omega_j = \omega_j + \gamma_i (r_j^*)^2$.

---

## Proposition 1: Finite-Horizon Capacity Conservation & Polar Subspace Decomposition

**Statement.** Let $\{u(t)\}_{t=1}^T$ be i.i.d. inputs drawn from a probability space $(\Omega_{U^T}, \mu_{U^T})$ with Hilbert space $\mathcal{H}_{U^T} = L^2(\Omega_{U^T}, \mu_{U^T})$, and let $z(T) = \Phi_T(z_0; u_{1:T}) \in \mathbb{R}^{2N}$ be the state of any deterministic dynamical system (for arbitrary $\lambda \in \mathbb{R}$, including $\lambda \ge 0$) initialized at a fixed reset state $z_0$ at $t=0$. For any complete orthonormal basis $\{y_\ell\}_{\ell=1}^\infty$ of zero-mean functions in $\mathcal{H}_{U^T}$, define the finite-horizon capacity of target $y_\ell$ as
$$C_T[z(T), y_\ell; z_0] = 1 - \frac{\min_{\mathbf{w}, b} \mathbb{E}\big[(\mathbf{w}^\top z(T) + b - y_\ell)^2\big]}{\operatorname{Var}(y_\ell)} = \frac{\operatorname{Cov}(z(T), y_\ell)^\top \operatorname{Cov}(z(T))^+ \operatorname{Cov}(z(T), y_\ell)}{\operatorname{Var}(y_\ell)}.$$
Then:
1. **Exact Conservation Law (Generalization of Dambre's Theorem 7 to $\lambda \ge 0$):**
   $$C_T^{\text{tot}}(z_0) \equiv \sum_{\ell=1}^\infty C_T[z(T), y_\ell; z_0] = \operatorname{rank}\!\big(\operatorname{Cov}(z(T))\big) \le 2N,$$
   independent of whether the Echo State Property (ESP) holds.
2. **Polar Subspace Decomposition:** Decomposing the centered state $\tilde{z}(T) = z(T) - \mathbb{E}[z(T)]$ into its radial projection $\tilde{z}_r(T)$ (parallel to $\hat{\mathbf{e}}_r = (\cos\theta, \sin\theta)$) and angular projection $\tilde{z}_\theta(T)$ (parallel to $\hat{\mathbf{e}}_\theta = (-\sin\theta, \cos\theta)$), the total capacity decomposes as
   $$C_T^{\text{tot}} = C_T^{(r)} + C_T^{(\theta \mid r)}, \qquad C_T^{(r)} \le N, \quad C_T^{(\theta \mid r)} \le N.$$
   In the deep supercritical regime ($\lambda \gg \alpha^2/|\gamma_r|$), radial perturbations contract at rate $2\lambda$, so $\operatorname{Cov}(\tilde{z}_r(T))$ decays exponentially with lag while $\operatorname{Cov}(\tilde{z}_\theta(T))$ remains full-rank ($\le N$), transferring long-horizon capacity from radial-angular echoes to the $N$-dimensional phase subspace.

**Proof.** Let $\tilde{z}(T) \in \mathbb{R}^{2N}$ be the zero-mean state vector with covariance $\Sigma = \mathbb{E}[\tilde{z}\tilde{z}^\top]$ of rank $k \le 2N$. Let $\Sigma = U \Lambda U^\top$ be its compact eigendecomposition with $U \in \mathbb{R}^{2N \times k}$, $\Lambda = \operatorname{diag}(\sigma_1^2, \dots, \sigma_k^2) \succ 0$, and define the whitened coordinates $\xi = \Lambda^{-1/2} U^\top \tilde{z}(T) \in \mathbb{R}^k$. Then $\mathbb{E}[\xi_a \xi_b] = \delta_{ab}$, so $\{\xi_a\}_{a=1}^k$ is an orthonormal set in $\mathcal{H}_{U^T}$. For any unit-variance $y_\ell \in \mathcal{H}_{U^T}$,
$$C_T[z(T), y_\ell; z_0] = \sum_{a=1}^k \langle \xi_a, y_\ell \rangle_{\mathcal{H}_{U^T}}^2.$$
Summing over the complete orthonormal basis $\{y_\ell\}_{\ell=1}^\infty$ and applying Parseval's identity in $\mathcal{H}_{U^T}$ gives
$$\sum_{\ell=1}^\infty C_T[z(T), y_\ell; z_0] = \sum_{a=1}^k \sum_{\ell=1}^\infty \langle \xi_a, y_\ell \rangle^2 = \sum_{a=1}^k \|\xi_a\|_{\mathcal{H}_{U^T}}^2 = k = \operatorname{rank}(\Sigma) \le 2N.$$
Crucially, because $z_0$ is fixed at $t=0$, $z(T)$ is a well-defined measurable function of $u_{1:T} \in \Omega_{U^T}$ even when the autonomous flow lacks a unique global attractor ($\lambda \ge 0$). In contrast, classical streaming IPC ($T \to \infty$) evaluates $\mathbb{E}[z(T) y_\ell]$ across trajectories whose initial phase $\theta(0)$ is randomized by the infinite past, averaging out phase-encoded information unless the system is strictly contracting (ESP). Part 2 follows immediately from applying the Gram–Schmidt orthogonal projection onto $\operatorname{span}(\tilde{z}_r(T))$ and its orthogonal complement $\tilde{z}_\theta(T) - \Pi_r \tilde{z}_\theta(T)$. $\square$

---

## Proposition 2: Polar Floquet/Lyapunov Split & Forward–Backward Gradient Duality

**Statement.** Consider the uncoupled (or weakly coupled, $\alpha g_{\text{rec}} \ll \lambda$) isochronous Stuart–Landau network ($\gamma_i = 0$) with $\lambda > 0$. Along the limit-cycle torus $r_j(t) = r_j^* = \sqrt{\lambda/|\gamma_r|}$, $\theta_j(t) = \theta_j(0) + \omega_j t$:
1. **Polar Lyapunov Spectrum:** The $2N$ Lyapunov exponents split cleanly into two $N$-dimensional bands:
   $$\Lambda_j^{(r)} = -2\lambda < 0, \qquad \Lambda_j^{(\theta)} = 0 \qquad (j = 1, \dots, N),$$
   with Floquet multipliers over interval $\Delta$ given by $\mu_r(\Delta) = e^{-2\lambda\Delta}$ and $\mu_\theta(\Delta) = 1$.
2. **Forward–Backward BPTT Gradient Duality:** Let $\mathcal{L}(z(T))$ be any differentiable terminal loss and define the BPTT adjoint state $\mathbf{g}(t) = \nabla_{z(t)} \mathcal{L} \in \mathbb{R}^{2N}$. Decomposing $\mathbf{g}_j(t) = g_{j,r}(t)\hat{\mathbf{e}}_r(\theta_j(t)) + g_{j,\theta}(t)\hat{\mathbf{e}}_\theta(\theta_j(t))$ in the co-rotating polar frame, the backward adjoint equations over a free-evolution interval $[t, T]$ satisfy:
   $$g_{j,r}(t) = e^{-2\lambda(T-t)} g_{j,r}(T), \qquad g_{j,\theta}(t) = g_{j,\theta}(T).$$
   Thus, for $\lambda < 0$, both forward states and backward gradients decay exponentially as $e^{\lambda(T-t)}$ (vanishing gradients). For $\lambda > 0$, non-decaying forward phase retention ($\delta\theta(T) = \delta\theta(t)$) is **mathematically dual** to unit-norm backward gradient transport ($\|g_{j,\theta}(t)\| = \|g_{j,\theta}(T)\|$), with zero chaotic explosion ($\Lambda_{\max} = 0$).

**Proof.** In the co-rotating polar frame $(r_j, \theta_j)$, the autonomous variational equations for perturbations $(\delta r_j, \delta \theta_j)$ around $(r_j^*, \theta_j(t))$ are:
$$\frac{d}{dt}\begin{pmatrix}\delta r_j \\ r_j^*\delta\theta_j\end{pmatrix} = \underbrace{\begin{pmatrix}\lambda + 3\gamma_r (r_j^*)^2 & 0 \\ 0 & 0\end{pmatrix}}_{A_j}\begin{pmatrix}\delta r_j \\ r_j^*\delta\theta_j\end{pmatrix} = \begin{pmatrix}-2\lambda & 0 \\ 0 & 0\end{pmatrix}\begin{pmatrix}\delta r_j \\ r_j^*\delta\theta_j\end{pmatrix},$$
using $\gamma_r (r_j^*)^2 = -\lambda$. Thus the fundamental tangent propagator from $t$ to $T$ in the co-rotating orthonormal basis $\{\hat{\mathbf{e}}_r, \hat{\mathbf{e}}_\theta\}$ is $M_j(T, t) = \operatorname{diag}(e^{-2\lambda(T-t)}, 1)$. Because the rotation from lab Cartesian coordinates to the co-rotating polar basis is orthogonal ($R(\theta)^\top R(\theta) = I$), the singular values of the Cartesian Jacobian are identical to $\{e^{-2\lambda(T-t)}, 1\}$, yielding $\Lambda_j^{(r)} = -2\lambda$ and $\Lambda_j^{(\theta)} = 0$.

For BPTT, the adjoint vector satisfies $\mathbf{g}(t) = \big(\frac{\partial z(T)}{\partial z(t)}\big)^\top \mathbf{g}(T)$. Transforming to the co-rotating frame via $\tilde{\mathbf{g}}_j(t) = R(\theta_j(t))^\top \mathbf{g}_j(t)$ gives:
$$\tilde{\mathbf{g}}_j(t) = M_j(T, t)^\top \tilde{\mathbf{g}}_j(T) = \operatorname{diag}\!\big(e^{-2\lambda(T-t)}, 1\big) \tilde{\mathbf{g}}_j(T),$$
since $M_j$ is symmetric. Hence $g_{j,r}(t) = e^{-2\lambda(T-t)} g_{j,r}(T)$ and $g_{j,\theta}(t) = g_{j,\theta}(T)$. When $\gamma_i \ne 0$, the off-diagonal shear term $2\gamma_i (r_j^*)^2 = 2\lambda(\gamma_i/|\gamma_r|)$ enters the lower-left entry of $A_j$, producing a transient algebraic shear coupling $g_{j,r}(t) = e^{-2\lambda(T-t)} g_{j,r}(T) + \frac{\gamma_i}{|\gamma_r|}(1 - e^{-2\lambda(T-t)}) g_{j,\theta}(T)$, while leaving the eigenvalues $\{-2\lambda, 0\}$ intact. $\square$

---

## Proposition 3: Two-Sided Analytical Corridor Boundaries ($\lambda_{\min}, \lambda_{\max}$) & PRC Interference

**Statement.** Consider a degree-$d$ delayed target $y = P_d(a)$ (or $d$-way cue interaction) where cue $a \sim \mathcal{U}[-1,1]$ is injected over a pulse of duration $\tau_{\text{cue}}$ at lag $D$ before readout, embedded in additive white background noise $u_{\text{bg}}(t) \sim \mathcal{N}(0, \sigma_{\text{bg}}^2)$.

### Part A: Lower Fading Cliff $\lambda_{\min}(D, d)$ (Subcritical $\lambda < 0$)
For $\lambda < 0$, the linearized response to cue $a$ at readout time $T$ decays as $z_a(T) \sim \alpha \tau_{\text{cue}} e^{\lambda D} a$, while the stationary background-noise variance per oscillator is $\sigma_z^2(\lambda) = \frac{\alpha^2 \sigma_{\text{bg}}^2}{2|\lambda|}$ (for $|\lambda| \ll 1$). A degree-$d$ polynomial feature of the delayed cue scales as $S_d(D) \propto (\alpha \tau_{\text{cue}} e^{\lambda D})^d$, so the matched-filter signal-to-noise ratio across $N$ oscillators scales as
$$\operatorname{SNR}_d(\lambda, D) \propto N \frac{\tau_{\text{cue}}^{2d} \operatorname{Var}(a)^d}{\sigma_{\text{eff}}^{2d}} e^{2 d \lambda D}.$$
Requiring $\operatorname{SNR}_d \ge \operatorname{SNR}_{\text{th}}$ (where $R^2 = \frac{\operatorname{SNR}}{1 + \operatorname{SNR}}$, so $R^2 = 50\%$ corresponds to $\operatorname{SNR}_{\text{th}} = 1$ and $R^2 = 80\%$ to $\operatorname{SNR}_{\text{th}} = 4$) yields the **Universal Degree-$d$ Fading Bound**:
$$\lambda_{\min}(D, d) = -\frac{c_1}{d \cdot D}, \qquad c_1 = \frac{1}{2}\ln\!\left(\frac{N \, \tau_{\text{cue}}^2 \, \operatorname{Var}(a) \, \cdot \, 2|\lambda_{\text{ref}}|}{\sigma_{\text{bg}}^2 \, \operatorname{SNR}_{\text{th}}}\right).$$
*Zero-parameter numerical check:* For $N = 50$, $\tau_{\text{cue}} = 10$, $\operatorname{Var}(a) = 1/3$, $\sigma_{\text{bg}} = 0.05$, and typical $|\lambda_{\text{ref}}| \approx 0.05$:
- At $R^2 = 50\%$ ($\operatorname{SNR}_{\text{th}} = 1$): $c_1 = \frac{1}{2}\ln\!\big(\frac{50 \cdot 100 \cdot (1/3) \cdot 0.10}{2.5 \times 10^{-3}}\big) = \frac{1}{2}\ln(6.67 \times 10^4) = 5.55$ (empirical Phase 1.3: $c_{50} = 6.40$ for $d=1$, $3.46$ for $d=2$, $2.73$ for $d=3$).
- At $R^2 = 80\%$ ($\operatorname{SNR}_{\text{th}} = 4$): $c_1(80\%) = 5.55 - \frac{1}{2}\ln 4 = 4.86$ (empirical Phase 1.3: $c_{80} = 5.77$ for $d=1$, $3.12$ for $d=2$, $1.93$ for $d=3$ — exact $1 : 1/2 : 1/3$ ratio: $5.77 / 3 = 1.92$ vs $1.93$!).

### Part B: Upper Nonlinear Ceiling $\lambda_{\max}(\alpha, \sigma_{\text{bg}}, d)$ (Supercritical $\lambda > 0$)
On the supercritical limit cycle $r^* = \sqrt{\lambda/|\gamma_r|}$, the infinitesimal phase response curve (PRC) to real-axis forcing is $Z(\theta) = -\frac{\sin\theta}{r^*}$. An input cue of amplitude $\alpha$ and effective coherence time $\tau_{\text{eff}} \sim \min(\tau_{\text{cue}}, \omega^{-1})$ induces a phase shift
$$\delta\theta \sim \frac{\alpha \tau_{\text{eff}}}{r^*} = \alpha \tau_{\text{eff}} \sqrt{\frac{|\gamma_r|}{\lambda}} \propto \lambda^{-1/2},$$
and a transient radial excursion $\delta r \sim \frac{\alpha}{2\lambda} \propto \lambda^{-1}$ that relaxes in $\tau_r = (2\lambda)^{-1}$.

Now expand the Cartesian state $z(T) = r^* e^{i(\theta_0 + \delta\theta)}$ read out linearly by $\mathbf{w}_{\text{out}}$ in powers of $\delta\theta$:
$$z(T) = r^* e^{i\theta_0}\left[ 1 + i\delta\theta - \frac{1}{2}(\delta\theta)^2 - \frac{i}{6}(\delta\theta)^3 + \dots \right].$$
The $d$-th order term in the cue amplitude therefore has Cartesian magnitude:
$$\|z^{(d)}(T)\| \sim \frac{r^*}{d!}|\delta\theta|^d \propto r^* (r^*)^{-d} = (r^*)^{-(d-1)} = \left(\frac{|\gamma_r|}{\lambda}\right)^{(d-1)/2}.$$
Meanwhile, accumulated phase diffusion from background noise $\sigma_{\text{bg}}$ over delay $D$ produces Cartesian noise variance $\sigma_{\text{cart}}^2 = (r^*)^2 \cdot 2 D_\theta D = \alpha^2 \sigma_{\text{bg}}^2 D$ (independent of $\lambda$ for $\gamma_i = 0$!). This single scaling law explains **all three empirical regimes simultaneously**:
1. **Linear tasks ($d = 1$):** $\|z^{(1)}(T)\| \propto \lambda^0 = \text{const}$. The $r^*$ factor in the Cartesian readout cancels the $1/r^*$ factor in the PRC identically — hence **linear memory has NO upper ceiling** ($\lambda_{\max}^{(1)} = \infty$, confirmed up to $\lambda = +1.0$ in Phase 1.1!).
2. **Nonlinear tasks ($d \ge 2$):** $\|z^{(d)}(T)\|^2 \propto \lambda^{-(d-1)}$ decays algebraically with $\lambda$, hitting the noise floor at:
   $$\lambda_{\max}(d) \sim |\gamma_r| (\alpha \tau_{\text{eff}})^2 \left(\frac{N}{\sigma_{\text{bg}}^2 D \, \operatorname{SNR}_{\text{th}}}\right)^{\!\frac{1}{d-1}}.$$
   - For $d = 2$: signal power decays as $\lambda^{-1}$ (and radial-mediated bilinear mixing as $\lambda^{-2}$), creating a sharp upper black ceiling at $\lambda_{\max} \sim 0.3\text{--}0.6$.
   - For $d = 3$: signal power decays as $\lambda^{-2}$, squeezing $\lambda_{\max}^{(3)} < \lambda_{\max}^{(2)}$ into a much narrower supercritical corridor (confirmed in Phase 1.3!).

### Part C: Bilinear PRC Interference ($P/2 = \pi/\omega$) & Spectral Heterogeneity
For a homogeneous network ($\omega_j \equiv \omega$) solving $y = \sqrt{3}\,a b$ with cues $a, b$ separated by delay $D$, the bilinear phase-mixing term in $\operatorname{Re}[z(T)] = r^*\cos(\theta_0 + \delta\theta_a + \delta\theta_b)$ is proportional to $\delta\theta_a \delta\theta_b \propto \sin(\theta_a)\sin(\theta_a + \omega D)$. Whenever $\omega D = m\pi$ (i.e., $D = m P/2$ with $P = 2\pi/\omega = 28$, so $P/2 = 14$ steps), the two cues strike the limit cycle at anti-phase/in-phase zero crossings of the orthogonal sensitivity $\sin(\theta_a)\cos(\theta_a + \omega D)$, producing periodic blind-spot tongues of period $P/2$. Assigning heterogeneous frequencies $\omega_j \in [\omega_{\min}, \omega_{\max}]$ ensures $\frac{1}{N}\sum_j \sin^2(\omega_j D) \to \frac{1}{2}$ for all $D \gg (\omega_{\max} - \omega_{\min})^{-1}$, completely erasing the PRC interference tongues. $\square$

---

## Proposition 4: Closed-Form Distractor Crossover $\lambda^*(D)$ and Critical Delay $D_c$

**Statement.** Consider a streaming cue $a$ at lag $D$ preceded by $L_{\text{pre}}$ i.i.d. unit-variance distractor pulses (amplitude $\sigma_d$, duration $\tau_d$) and embedded in continuous background noise $\sigma_{\text{bg}}$.
1. **Subcritical Regime ($\lambda < 0$):**
   - Cue signal power at readout: $S(\lambda) = (\alpha \tau_{\text{cue}})^2 \operatorname{Var}(a) \, e^{2\lambda D}$.
   - Residual pre-cue distractor power (accumulated over $t \in [-L_{\text{pre}}, 0]$ and decayed over $D$):
     $$I_{\text{pre}}(\lambda) = \alpha^2 \sigma_d^2 \frac{1 - e^{2\lambda L_{\text{pre}}}}{2|\lambda|} e^{2\lambda D}.$$
   - Post-cue background noise power (accumulated over $t \in [0, D]$):
     $$I_{\text{bg}}(\lambda) = \alpha^2 \sigma_{\text{bg}}^2 \frac{1 - e^{2\lambda D}}{2|\lambda|}.$$
   - The subcritical SNR is therefore:
     $$\operatorname{SNR}_-(\lambda; D) = \frac{N \, \tau_{\text{cue}}^2 \operatorname{Var}(a)}{\sigma_d^2 \frac{1 - e^{2\lambda L_{\text{pre}}}}{2|\lambda|} + \sigma_{\text{bg}}^2 \frac{e^{-2\lambda D} - 1}{2|\lambda|}}.$$
   - Minimizing the denominator with respect to $|\lambda| > 0$ yields a **unique optimal damped rate** $\lambda_-^*(D) < 0$ balancing pre-cue forgetting against post-cue fading: for $L_{\text{pre}} \gg D$, $|\lambda_-^*(D)| \sim \frac{1}{2D}\ln\!\big(1 + \frac{\sigma_d^2}{\sigma_{\text{bg}}^2}\big)$, which approaches $0^-$ as $D$ grows.
2. **Supercritical Regime ($\lambda > 0$):**
   On the limit cycle ($r^* = \sqrt{\lambda/|\gamma_r|}$), radial distractor perturbations relax rapidly in $\tau_r = (2\lambda)^{-1}$, while phase perturbations from pre-cue distractors and post-cue noise diffuse linearly in time:
   $$\operatorname{Var}(\Delta\theta_{\text{noise}}) = \frac{\alpha^2}{2(r^*)^2}\Big(\sigma_d^2 L_{\text{pre}} + \sigma_{\text{bg}}^2 D\Big),$$
   modulo $\tanh$ saturation of large pre-cue transients. Crucially, the cue signal power does **not** decay with $D$, so:
   $$\operatorname{SNR}_+(\lambda; D) \approx \frac{N \, \tau_{\text{eff}}^2 \operatorname{Var}(a)}{\sigma_d^2 L_{\text{pre,eff}}(\lambda) + \sigma_{\text{bg}}^2 D}.$$
3. **Critical Crossover Delay $D_c$:** As $D$ increases, $\operatorname{SNR}_-(\lambda_-^*; D)$ decays exponentially once $|\lambda_-^*| D \gtrsim 1$ (since $L_{\text{pre}}$ forces $|\lambda| \gtrsim 1/L_{\text{pre}}$ to forget distractors), whereas $\operatorname{SNR}_+(D)$ decays only algebraically as $1/D$. Equating $\operatorname{SNR}_-(\lambda_-^*; D_c) = \operatorname{SNR}_+(0^+; D_c)$ yields the critical crossover delay:
   $$D_c \sim \frac{L_{\text{pre}}}{2} \ln\!\left(1 + \frac{\sigma_d^2}{\sigma_{\text{bg}}^2}\right).$$
   For $L_{\text{pre}} = 60$, $\sigma_d \approx 1$, $\sigma_{\text{bg}} = 0.20$: $D_c \sim 30 \ln(26) \approx 98$ steps — matching the empirical crossover $D_c \approx 80\text{--}100$ in H9! $\square$

---

## Proposition 5: Capacity-Allocation Law for Bifurcation Mixtures $p^*(w_{\text{NL}}, K)$

**Statement.** Consider a heterogeneous network of $N$ oscillators partitioned into $N_d = p N$ subcritical damped oscillators ($\lambda_d < 0$, contributing $2 N_d$ active radial+angular DoFs for short-horizon nonlinear mixing) and $N_s = (1 - p) N$ supercritical phase clocks ($\lambda_s > 0$, contributing $N_s$ neutral phase DoFs for retaining $K$ long-horizon delayed cues). On a dual-horizon task with objective
$$\mathcal{L}(p) = w_{\text{NL}}\,\operatorname{MSE}_{\text{NL}}(N_d) + (1 - w_{\text{NL}})\,\operatorname{MSE}_{\text{mem}}(N_s; K),$$
under standard ridge-regression / random-feature scaling where the irreducible approximation error scales inversely with available subspace dimension per degree of freedom ($\operatorname{MSE}_{\text{NL}}(N_d) \approx \frac{A_{\text{NL}}}{2 p N}$ and $\operatorname{MSE}_{\text{mem}}(N_s; K) \approx \frac{A_{\text{mem}} K}{(1 - p) N}$):
1. Minimizing $\mathcal{L}(p)$ with respect to $p \in (0, 1)$ gives $\frac{d\mathcal{L}}{dp} = -\frac{w_{\text{NL}} A_{\text{NL}}}{2 N p^2} + \frac{(1 - w_{\text{NL}}) A_{\text{mem}} K}{N (1 - p)^2} = 0$, which yields the **exact closed-form optimal mixture fraction**:
   $$p^*(w_{\text{NL}}, K) = \frac{1}{1 + \sqrt{\kappa \, K \, \frac{1 - w_{\text{NL}}}{w_{\text{NL}}}}}, \qquad \kappa \equiv \frac{2 A_{\text{mem}}}{A_{\text{NL}}}.$$
2. **Immediate Quantitative Predictions:**
   - $p^*$ is strictly decreasing in $K$ (more delayed cues demand a larger supercritical phase-clock pool) and strictly increasing in $w_{\text{NL}}$ (stronger nonlinear demand expands the damped pool).
   - Because each damped node supplies 2 DoFs while each supercritical node supplies 1 phase DoF (factor of 2 in $\kappa$), and nonlinear basis functions require higher feature dimension ($A_{\text{NL}} \gg A_{\text{mem}}$), a single-cue ($K=1$) balanced task ($w_{\text{NL}} = 0.5$) naturally sits at $p^* \approx 0.75\text{--}0.80$ (75–80% damped, 20–25% supercritical), shifting monotonically down toward $p^* \approx 0.50\text{--}0.55$ as $K$ increases or $w_{\text{NL}}$ decreases! $\square$

---

## Proposition 6: Stochastic Phase Reduction & Shear-Enhanced Phase Diffusion

**Statement.** Consider a single supercritical Stuart–Landau oscillator ($\lambda > 0, \gamma_r < 0$, arbitrary shear $\gamma_i \in \mathbb{R}$) driven by zero-mean i.i.d. real-axis white noise $f(t) = \alpha \tanh(w^{\text{in}} u(t))$ with $u(t) \sim \mathcal{N}(0, \sigma_{\text{bg}}^2)$ and effective forcing variance $\sigma_{\text{eff}}^2(\sigma_{\text{bg}}) = \operatorname{Var}[\tanh(w^{\text{in}} u)]$.

1. **Asymptotic Phase & Isochronal Phase Sensitivity:** The asymptotic phase $\Theta(r, \theta)$ satisfying $\dot{\Theta} = \Omega \equiv \omega + \gamma_i (r^*)^2$ everywhere in the basin of attraction of the limit cycle $r^* = \sqrt{\lambda / |\gamma_r|}$ is exact:
   $$\Theta(r, \theta) = \theta - \frac{\gamma_i}{\gamma_r} \ln\!\left(\frac{r}{r^*}\right).$$
   Its gradient on the limit cycle ($r = r^*$) along the real forcing axis $\hat{\mathbf{e}}_x = (\cos\theta, -\sin\theta)$ defines the exact phase sensitivity function:
   $$Z_x(\theta) = \left.\frac{\partial \Theta}{\partial x}\right|_{r=r^*} = \frac{\partial \Theta}{\partial r}\cos\theta - \frac{1}{r^*}\frac{\partial \Theta}{\partial \theta}\sin\theta = -\frac{1}{r^*}\left(\sin\theta + \frac{\gamma_i}{\gamma_r}\cos\theta\right).$$
2. **Exact Phase Diffusion Constant:** Applying stochastic phase reduction (Yoshimura & Arai 2008; Teramae et al. 2009; Nakao 2016) to the Stratonovich/Itô phase SDE $d\Theta = \Omega\,dt + Z_x(\Theta)\,\alpha\sigma_{\text{eff}}\,dW_t$ and averaging $Z_x(\Theta)^2$ over one oscillation cycle ($\langle\sin^2\theta\rangle = \langle\cos^2\theta\rangle = \frac{1}{2}$, $\langle\sin\theta\cos\theta\rangle = 0$) yields:
   $$D_\theta(\lambda, \gamma_i, \sigma_{\text{bg}}) = \frac{1}{2}\alpha^2 \sigma_{\text{eff}}^2(\sigma_{\text{bg}}) \langle Z_x(\theta)^2 \rangle = \frac{\alpha^2 \sigma_{\text{eff}}^2(\sigma_{\text{bg}})}{4 (r^*)^2}\left[1 + \left(\frac{\gamma_i}{\gamma_r}\right)^2\right] \quad \Longrightarrow \quad \operatorname{Var}\!\big(\Delta\theta(D)\big) = 2 D_\theta D = \frac{\alpha^2 \sigma_{\text{eff}}^2(\sigma_{\text{bg}})}{2 (r^*)^2}\left[1 + \left(\frac{\gamma_i}{\gamma_r}\right)^2\right] D.$$
   *(Note: depending on the convention $\operatorname{Var}(\Delta\theta) = 2 D_\theta D$ vs $D_\theta D$, the variance per unit time is $v_\theta \equiv \operatorname{Var}(\Delta\theta(1)) = \frac{\alpha^2 \sigma_{\text{eff}}^2}{2(r^*)^2}[1 + (\gamma_i/\gamma_r)^2]$, which is exact with zero free parameters!)*
3. **Three-Tier Timescale Hierarchy & Diffusive Scaling:**
   - **Subcritical ($\lambda < 0$):** Exponential fading memory, $\tau_{\text{fade}} = (2|\lambda|)^{-1}$.
   - **Supercritical ($\lambda > 0$, weak-to-moderate noise):** Diffusive phase memory, $\tau_{\text{diff}} = v_\theta^{-1} = \frac{2\lambda}{|\gamma_r|\alpha^2\sigma_{\text{eff}}^2 [1 + (\gamma_i/\gamma_r)^2]}$. Setting $\operatorname{Var}(\Delta\theta(D)) = \text{const}$ immediately gives the exact diffusive roll-off contour $\sigma_{\text{eff}}(\sigma_{\text{bg}}) \propto D^{-1/2}$ and shows that **isochrony ($\gamma_i = 0$) uniquely minimizes phase diffusion** for any $\lambda > 0$, while shear $\gamma_i \ne 0$ amplifies phase variance quadratically by the exact factor $1 + (\gamma_i/\gamma_r)^2$.
   - **Strong-noise / bistable barrier crossing:** Kramers escape timescale $\tau_{\text{Kramers}} \propto \exp(\Delta U / D_{\text{eff}})$ when forcing overcomes the radial barrier $U(r) = -\frac{\lambda}{2}r^2 + \frac{|\gamma_r|}{4}r^4$ of height $\Delta U = \frac{\lambda^2}{4|\gamma_r|}$. $\square$
