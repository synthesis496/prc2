# FourPillarCore — Mathematical & Physical Theory

A deterministic, zero-backpropagation dynamical core built from four pillars:
**quasi-periodic Fibonacci timing**, **mirror-symmetry subspace splitting**,
**selective dissipative healing**, and **bounded limit-cycle phase dynamics**.

Unlike conventional reservoir pipelines that stack tapped input delay buffers,
feature standardization, and batch linear regression, `FourPillarCore` keeps
all state evolution inside complex phase dynamics and reads observables
directly from parity residuals and weighted phase coherence.

## 1. Pillar I — Warped Fibonacci Timing & Finite-Area Envelope

### 1.1 Substitution Clock and Knot Jacobians

Symbolic timing starts from the Sturmian morphism:

$$\sigma(A) = AB, \qquad \sigma(B) = A, \qquad \varphi = \frac{1 + \sqrt{5}}{2} \approx 1.6180339887$$

At discrete sample index $t \in \mathbb{Z}_{\ge 0}$, the $t$-th symbol $w_t$ of
the Fibonacci word sets the local golden-ratio scale:

$$s_t = \begin{cases} 1, & w_t = A, \\ \varphi, & w_t = B. \end{cases}$$

Raw Fibonacci intervals $F_n t_0$ ($F_n = 1, 1, 2, 3, 5, 8, 13, \dots$) grow as
$O(\varphi^n)$ and cause phase aliasing under discrete integration. Using
distinct positive knots $K_m \in \{1, 2, 3, 5, 8, \dots\}$
($m = 0, \dots, M_{\text{knot}} - 1$) with scaled positions $\tau_m = K_m t_0$
and widths $\Delta\tau_m = \tau_{m+1} - \tau_m$, the normalized local Jacobian
is:

$$J_t = \frac{\Delta\tau_0}{\Delta\tau_{r(t)}} \in (0, 1], \qquad r(t) = t \bmod (M_{\text{knot}} - 1)$$

Each step updates warped elapsed time $\tau_t$ and piecewise coordinate $u_t$:

$$\Delta t_t = t_0 \, s_t \, J_t, \qquad \tau_{t+1} = \tau_t + \Delta t_t, \qquad u_{t+1} = u_t + J_t$$

### 1.2 Finite-Area Gaussian Pulse Envelope

The impulse comb $T_{\text{Fib}}(t) = \sum_n \delta(t - F_n t_0)$ is
regularized into a finite-area pulse train with width $\sigma > 0$, decay
factor $q \in (0, 1)$ (default $q = \varphi^{-1}$), and truncation order $N$
(`terms = 24`):

$$T_{q,N}(\tau) = \sum_{n=1}^{N} q^n \exp\!\left(-\frac{(\tau - F_n t_0)^2}{\sigma^2}\right)$$

The infinite series satisfies exact $L^1$ and uniform tail bounds:

$$\int_{-\infty}^{\infty} T_q(\tau)\,d\tau = \sqrt{\pi}\,\sigma\,\frac{q}{1 - q}, \qquad \sup_{\tau \in \mathbb{R}} \left|T_q(\tau) - T_{q,N}(\tau)\right| \le \frac{q^{N+1}}{1 - q}$$

During stepping, the envelope modulates incoming perturbations via
$g(\tau) = 1 + T_{q,N}(\tau)$.

## 2. Logarithmic Golden-Ratio Spectrum

Exponential harmonic ladders $\omega_k \propto \varphi^k$ exceed Nyquist
limits quickly (at $k = 8$, $\varphi^8 \approx 46.98$). Block indices
$k \in \{0, \dots, n_{\text{qudits}} - 1\}$ therefore map onto a logarithmic
golden-ratio coordinate with knee scale $k_c > 0$:

$$\theta_\varphi(k) = \frac{\ln(1 + k / k_c)}{\ln \varphi}$$

Each block of internal dimension $d$ shares angular frequency $\omega_k$ and
mode weight $w_k$ (with damping exponent $\alpha > 0$, default $\alpha = 0.35$):

$$\omega_k = \beta \bigl(1 + \theta_\varphi(k)\bigr), \qquad w_k = q_\alpha^k, \qquad q_\alpha = \varphi^{-\alpha}$$

For default $n_{\text{qudits}} = 8$ and $k_c = 1$, $1 + \theta_\varphi(k)$
spans $[1, 1 + \ln 8 / \ln \varphi] \approx [1, 5.32]$, keeping all
$D = n_{\text{qudits}} d$ modes resolved without wrap-around aliasing. Input
weights are complex Gaussians scaled by $\frac{1}{2\sqrt{D}} w_j$.

## 3. Pillar II — Intra-Block Mirror Symmetry & Exact Splitting

Partition state $\psi \in \mathbb{C}^D$ into $n_{\text{qudits}}$ blocks of
size $d$. Within block $b$, define the local index-reversal involution $M$:

$$(M\psi)_{bd + j} = \psi_{bd + (d - 1 - j)}, \qquad j \in \{0, \dots, d - 1\}$$

Since $M$ is a real permutation matrix with $M^2 = I$ and $M^\dagger = M$, the
projectors

$$P_+ = \frac{1}{2}(I + M), \qquad P_- = \frac{1}{2}(I - M)$$

are self-adjoint, idempotent ($P_\pm^2 = P_\pm$), and orthogonal
($P_+ P_- = 0$). Any state $\psi$ splits uniquely into orthogonal subspaces:

$$\psi = \psi_+ + \psi_-, \qquad \psi_\pm = P_\pm \psi, \qquad \langle \psi_+, \psi_- \rangle = 0, \qquad \|\psi\|_2^2 = \|\psi_+\|_2^2 + \|\psi_-\|_2^2$$

Relative to the design note condition $(I + M)|\Psi\rangle = 0$ (which selects
the $-1$ eigenspace $\psi_+ = 0$), `FourPillarCore` treats $\psi_+$
(`psi_sym`) as the coherent carrier branch and $\psi_-$ (`psi_anti`) as the
odd-parity residual channel to be damped out.

## 4. Pillars III & IV — Selective Dissipative Healing & Limit-Cycle Dynamics

Instead of evolving a full $D \times D$ density matrix via the Lindblad master
equation at $O(D^2)$ cost per step, `FourPillarCore` uses an $O(D)$ split-channel
update with $0 \le \gamma_{\text{sym}} < \gamma_{\text{anti}}$:

1. **Coherent phase rotation** across both branches:

   $$\tilde{\psi}_\pm = e^{i \omega \Delta t_t} \odot \psi_\pm$$

2. **Bounded envelope perturbation** split by parity:

   $$\xi_t = \kappa \, g(\tau_{t+1}) \tanh(u_t) \, w_{\text{in}}, \qquad \xi_\pm = P_\pm \xi_t$$

3. **Symmetric radial limit-cycle pull** toward target radius $r_0 > 0$:

   $$r_j = |\tilde{\psi}_{+,j}| + \varepsilon, \qquad r_j^{\star} = \max\!\Bigl(r_0 + e^{-\gamma_{\text{sym}} \Delta t_t}(r_j - r_0), \; 10^{-6}\Bigr)$$

   $$\psi_{+,j}^{(t+1)} = \tilde{\psi}_{+,j} \frac{r_j^{\star}}{r_j} + \Delta t_t \, \xi_{+,j}$$

4. **Fast antisymmetric dissipation** (numerical surrogate for $L_{\text{heal}}$):

   $$\psi_-^{(t+1)} = e^{-\gamma_{\text{anti}} \Delta t_t} \tilde{\psi}_- + \Delta t_t \, \xi_-$$

5. **Recombination**:

   $$\psi^{(t+1)} = \psi_+^{(t+1)} + \psi_-^{(t+1)}$$

When external driving vanishes ($\xi_t = 0$), $\psi_-^{(t)}$ decays as
$O(e^{-\gamma_{\text{anti}} \tau_t})$ while active coordinates in $\psi_+$
relax radially toward $|z| = r_0$ and keep rotating at angular speed $\omega_k$.

## 5. Direct Observables & Parameter Mapping

Each call to `step(u, t_idx)` returns two parameter-free scalar observables:

- **Conservation residual (`residual`)**: $R_t = \|\psi_-^{(t+1)}\|_2$,
  measuring instantaneous energy in the odd-parity subspace.
- **Weighted coherence (`coherence`)**:
  $C_t = \operatorname{Re}\!\left(\sum_{j=0}^{D-1} w_j \psi_{+,j}^{(t+1)}\right) / \left(\sum_{j=0}^{D-1} w_j + \varepsilon\right)$.

| Code parameter | Symbol | Default | Role |
| :--- | :---: | :---: | :--- |
| `t0` | $t_0$ | `0.08` | Base warped step scale |
| `knot_count` | $M_{\text{knot}}$ | `32` | Number of distinct Fibonacci knots |
| `gamma_sym` | $\gamma_{\text{sym}}$ | `0.04` | Symmetric radial pull rate |
| `gamma_anti` | $\gamma_{\text{anti}}$ | `0.45` | Antisymmetric healing decay rate |
| `orbit_radius` | $r_0$ | `1.0` | Target circle radius |
| `k_char` | $k_c$ | `1.0` | Logarithmic spectrum knee scale |
| `damp_exp` | $\alpha$ | `0.35` | Golden-ratio mode weight exponent |
| `input_scale` | $\kappa$ | `0.25` | Perturbation coupling strength |

## 6. Theoretical Scope & Caveats

- **Algebraic vs. statistical separation**: $P_+ P_- = 0$ guarantees subspace
  orthogonality, not statistical independence between signal and sensor noise.
  Noise aligned with $P_+ w_{\text{in}}$ enters the symmetric branch directly.
- **Discrete radial map vs. thermodynamics**: The radial pull replaces
  continuous iteration $T(z) = e^{(a + i\beta)z}$ and does not establish
  thermodynamic zero heat flux ($\Delta Q = 0$).
- **Finite-step stability**: Large $\omega_{\max} t_0$ or high gain $\kappa$
  can cause phase wrap-around or push states off $|z| = r_0$; sweep parameters
  and keep $\gamma_{\text{anti}} / \gamma_{\text{sym}} > 1$ per signal class.


## 7. Non-Invasive Scalp EEG Extension & Research Boundaries

### 7.1 Signal Origin and Frequency Band Mapping

Non-invasive scalp EEG records voltage fluctuations driven mainly by
synchronous postsynaptic potentials of cortical pyramidal neurons, attenuated
and spatially blurred by skull and scalp tissue. Standard spectral bands are
$\delta$ (`0.5–4 Hz`), $\theta$ (`4–8 Hz`), $\alpha$ (`8–12 Hz`), $\beta$
(`13–30 Hz`), and $\gamma$ (`30–80 Hz` and above).

For a uniform sampling rate $f_s$ (typically `250–2,000 Hz` on wearable
acquisition boards), map block frequencies $\omega_k = \beta(1 + \theta_\varphi(k))$
from Section 2 into physical frequency $f_k$ (Hz) by choosing $t_0$ and
$\beta$ so that the effective per-sample rotation stays strictly below the
Nyquist limit:

$$f_k \approx \frac{\omega_k \, \overline{\Delta t}}{2\pi} \, f_s, \qquad \max_k \bigl(\omega_k \, \Delta t_{\max}\bigr) < \pi$$

where $\overline{\Delta t}$ is the mean warped step of `WarpedFibonacciClock`
and $\Delta t_{\max} = t_0 \varphi$.

### 7.2 Homologous Left–Right Hemisphere Mirror Pairing

In single-channel mode, the intra-block reversal $M$ (Section 3) acts on
synthetic index ordering. For multi-channel scalp EEG with even block width
$d = 2m$, populate the two halves of each block with homologous left- and
right-hemisphere channels (for example, `F3`/`F4`, `C3`/`C4`, `P3`/`P4`,
`O1`/`O2` under the 10–20 system):

$$u^{(b)} = \bigl(u_{L,1}^{(b)}, \dots, u_{L,m}^{(b)}, \; u_{R,m}^{(b)}, \dots, u_{R,1}^{(b)}\bigr)$$

Under index reversal $M$, homologous pairs swap directly ($L_j \leftrightarrow R_j$),
giving the projectors $P_\pm = \frac{1}{2}(I \pm M)$ a direct geometric role:

- **Common-mode branch ($\psi_+ = P_+ \psi$)**: retains bilateral activity
  that evolves in phase and comparable amplitude across hemispheres.
- **Inter-hemispheric asymmetry branch ($\psi_- = P_- \psi$)**: captures
  differential amplitude, phase lag, and unilateral disturbances such as
  single-electrode pops or one-sided muscle bursts.

Because $P_+ P_- = 0$ is purely algebraic, bilateral artifacts (such as eye
blinks affecting frontal pairs symmetrically or common-mode mains pickup) still
project onto $\psi_+$ and must be gated separately by amplitude or envelope
thresholds rather than assuming automatic cancellation.

### 7.3 Allowed Research Scope vs. Hard Non-Goals

| Category | In scope (engineering & signal processing) | Out of scope (hard boundary) |
| :--- | :--- | :--- |
| **Primary role** | Front-end quality monitor, artifact gate, and experimental band-trend tracker | Clinical diagnosis, prognosis, or treatment guidance |
| **Outputs** | Contact-quality flags, `residual` spikes, and relative $\alpha$/$\theta$ trend indices | Disease labels, seizure alerts for patient care, or psychiatric scoring |
| **Validation** | Synthetic EEG with injected artifacts and offline public datasets with documented splits | Claims of individual diagnostic accuracy from group-level band shifts |
| **Hardware safety** | Offline files or battery-powered, electrically isolated acquisition hardware | Direct connection to mains-powered or non-isolated USB charging paths |
