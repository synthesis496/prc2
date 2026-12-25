# FourPillarCore — Mathematical Theory and Engineering Scope

`FourPillarCore` is a lightweight, streaming, zero-backpropagation signal-
processing front end. Its present scalar-input implementation evolves a
complex state with warped clock steps, a finite Fibonacci-arrival envelope,
mirror-symmetry splitting, and branch-specific updates. Its possible use as a
non-invasive scalp EEG contact-quality and artifact gate is a research
direction, not an implemented multi-channel interface or a validated
clinical tool. It is not a diagnosis, prognosis, treatment, or general
intelligence model.

Equations below distinguish properties of `reservoir2.py` from proposed
extensions and evaluation protocols. Algebraic identities do not establish
physiological validity or empirical artifact-detection performance.

## 1. Warped Fibonacci clock and finite-area envelope

### 1.1 Clock

Let \(\varphi=(1+\sqrt{5})/2\). The Fibonacci word begins with \(A\) and is
defined by the substitutions \(A\mapsto AB\), \(B\mapsto A\). The clock
generates the symbol at index \(t\) directly, without retaining a word prefix:

\[
w_t=
\begin{cases}
A,&
\left\lfloor\frac{t+2}{\varphi}\right\rfloor-
\left\lfloor\frac{t+1}{\varphi}\right\rfloor=1,\\
B,&\text{otherwise},
\end{cases}
\qquad
s_t=
\begin{cases}
1,&w_t=A,\\
\varphi,&w_t=B.
\end{cases}
\]

The standalone `fibonacci_word` helper remains available; it is not used by
the streaming clock.

Clock knots are the distinct sequence \(K=(1,2,3,5,8,\ldots)\), not the
repeated-start Fibonacci arrival sequence used by the envelope. For
`knot_count` \(=M\ge2\), the implementation forms \(M\) knots \(K_m t_0\),
their \(M-1\) positive gaps, and

\[
J_t=\frac{\Delta\tau_0}{\Delta\tau_{\,t\bmod(M-1)}}.
\]

Since these gaps are nondecreasing, \(0<J_t\le1\). One call to
`WarpedFibonacciClock.step(t_idx)` returns

\[
\Delta t_t=t_0s_tJ_t,\qquad
\tau_{t+1}=\tau_t+\Delta t_t,\qquad
u_{\mathrm{exact},t+1}=u_{\mathrm{exact},t}+J_t.
\]

Here \(\tau\) is elapsed warped time and \(u_{\mathrm{exact}}\) is a separate
accumulated clock coordinate; the latter is returned by the core but is not
used to transform the core's input. For finite positive \(t_0\),
\(0<\Delta t_t\le\varphi t_0\).

### 1.2 Envelope

`FiniteAreaEnvelope` uses arrivals \(F_n t_0\), where \(F_1=F_2=1\) and
\(F_{n+2}=F_{n+1}+F_n\). Its finite \(N\)-term evaluation is

\[
T_{q,N}(\tau)=\sum_{n=1}^{N}q^n
\exp\!\left[-\left(\frac{\tau-F_nt_0}{\sigma}\right)^2\right],
\qquad 0<q<1,\quad \sigma>0.
\]

The core sets \(\sigma=2t_0\) and \(q=\varphi^{-1}\); the standalone envelope
defaults are \(t_0=0.08,\ \sigma=0.16,\ q=\varphi^{-1},\ N=24\). The
perturbation gain is \(g_t=1+T_{q,N}(\tau_{t+1})\), evaluated after the current
clock step.

For the infinite series with the same arrivals and weights, the integral is
\(\sqrt{\pi}\sigma q/(1-q)\), and truncation after \(N\) terms has pointwise
tail at most \(q^{N+1}/(1-q)\). The finite sum's integral is instead

\[
\int_{\mathbb R}T_{q,N}(\tau)\,d\tau
=\sqrt{\pi}\sigma\sum_{n=1}^{N}q^n
=\sqrt{\pi}\sigma\frac{q(1-q^N)}{1-q}.
\]

Accordingly, the code's `max_area` property is the infinite-series area, not
the exact area of its finite evaluation; it is an upper bound on that area.
The tail bound follows from each Gaussian being at most one.

## 2. Logarithmic spectrum and input weights

For block \(k=0,\ldots,n_{\text{qudits}}-1\), the code computes

\[
\theta_\varphi(k)=\frac{\ln(1+k/k_{\text{char}})}{\ln\varphi},\qquad
\omega_k=\beta\bigl(1+\theta_\varphi(k)\bigr),\qquad
q_{\mathrm{mode}}=\varphi^{-\mathrm{damp\_exp}},\qquad
w_k=q_{\mathrm{mode}}^k.
\]

Each \(\omega_k\) and \(w_k\) is repeated \(d\) times, giving
\(D=n_{\text{qudits}}d\) coordinates. `log_phi_spectrum` defaults are
\(\beta=\varphi,\ k_{\text{char}}=1,\ \mathrm{damp\_exp}=0.35\). In the
core, independent complex standard-normal samples are multiplied by

\[
(w_{\mathrm{in}})_j=\frac{0.5}{\sqrt D}\,w_j z_j,
\qquad z_j\sim\mathcal N(0,1)+i\mathcal N(0,1),
\]

using the seeded NumPy generator. These are random input weights, not a
channel-specific EEG spatial model. The implementation does not validate
that \(k_{\text{char}}>0\) or \(\beta>0\); the positive-frequency and
stability interpretations below assume both.

## 3. Mirror symmetry and exact projectors

Partition \(\psi\in\mathbb C^D\) into blocks of width \(d\). Within each
block, the mirror permutation reverses coordinate order:

\[
(M\psi)_{bd+j}=\psi_{bd+(d-1-j)},\qquad 0\le j<d.
\]

It satisfies \(M^2=I\) and \(M^\dagger=M\). The orthogonal projectors are

\[
P_+=\frac{I+M}{2},\qquad P_-=\frac{I-M}{2},\qquad
\psi_+=P_+\psi,\quad\psi_-=P_-\psi.
\]

Thus \(\psi=\psi_++\psi_-\), \(P_+P_-=0\), and
\(\|\psi\|_2^2=\|\psi_+\|_2^2+\|\psi_-\|_2^2\). The implementation's
`psi_sym` is \(\psi_+\) and `psi_anti` is \(\psi_-\). In particular,
\((I+M)\psi=0\) selects the antisymmetric eigenspace and means
\(\psi_+=0\); it does not mean that \(\psi_-=0\).

## 4. Implemented core step

`FourPillarCore.step(u, t_idx)` accepts one finite scalar \(u\). Let
\(\kappa=\texttt{input\_scale}\). First it advances the clock and envelope,
then splits the current state and rotates each branch coordinate-wise:

\[
\widetilde\psi_\pm
=\exp(i\omega\,\Delta t_t)\odot\psi_\pm.
\]

The actual scalar drive and its parity components are

\[
\xi_t=\kappa g_t\tanh(u)\,w_{\mathrm{in}},\qquad
\xi_\pm=P_\pm\xi_t.
\]

The `tanh` argument is the sample passed to `step`, not
\(u_{\mathrm{exact}}\). The symmetric update, including the implementation's
numerical stabilizers, is

\[
m_j=|\widetilde\psi_{+,j}|+10^{-12},\qquad
r_j^\star=\max\!\left(
r_0+e^{-\gamma_{\mathrm{sym}}\Delta t_t}(m_j-r_0),\,10^{-6}\right),
\]

\[
\psi_{+,j}^{\,\mathrm{new}}
=\widetilde\psi_{+,j}\frac{r_j^\star}{m_j}
+\Delta t_t\,\xi_{+,j}.
\]

The antisymmetric update and state recombination are

\[
\psi_-^{\,\mathrm{new}}
=e^{-\gamma_{\mathrm{anti}}\Delta t_t}\widetilde\psi_-
+\Delta t_t\,\xi_-,
\qquad
\psi^{\,\mathrm{new}}=\psi_+^{\,\mathrm{new}}+\psi_-^{\,\mathrm{new}}.
\]

These equations apply in the order shown: drive is added after the radial
map, so the driven symmetric magnitude need not equal \(r_0\).

The returned `residual` is
\(R_t=\|\psi_-^{\,\mathrm{new}}\|_2\), and `coherence` is

\[
C_t=
\frac{\operatorname{Re}\!\left(
\sum_{j=0}^{D-1}w_j\psi_{+,j}^{\,\mathrm{new}}\right)}
{\sum_{j=0}^{D-1}w_j+10^{-12}}.
\]

The returned `dt` and `u_exact` are the clock values for this call. The
`conservation_residual()` method instead measures the antisymmetric norm of
the current state before a step. Neither observable has been established as a
clinical or physiological quantity.

## 5. Defaults and implementation limits

| Parameter | Symbol | `FourPillarCore` default | Implementation detail |
| :--- | :---: | :---: | :--- |
| `n_qudits` | \(n_{\text{qudits}}\) | `8` | Number of blocks |
| `d` | \(d\) | `4` | Coordinates per block; \(D=32\) by default |
| `t0` | \(t_0\) | `0.08` | Must be finite and positive for the clock |
| `knot_count` | \(M\) | `32` | Clock requires \(M\ge2\) |
| `gamma_sym` | \(\gamma_{\text{sym}}\) | `0.04` | Nonnegative radial pull rate |
| `gamma_anti` | \(\gamma_{\text{anti}}\) | `0.45` | Nonnegative odd-branch decay rate |
| `orbit_radius` | \(r_0\) | `1.0` | Must be positive |
| `beta` | \(\beta\) | \(\varphi\) | Base angular frequency parameter |
| `k_char` | \(k_{\text{char}}\) | `1.0` | Log-spectrum knee; must be positive for stated interpretation |
| `damp_exp` | \(\mathrm{damp\_exp}\) | `0.35` | Sets \(q_{\mathrm{mode}}\) |
| `input_scale` | \(\kappa\) | `0.25` | Scalar drive coupling |
| `seed` | — | `42` | Initializes fixed input weights and initial state |
| Envelope `sigma` | \(\sigma\) | \(2t_0=0.16\) | Core overrides standalone default from `t0` |
| Envelope `q` | \(q\) | \(\varphi^{-1}\) | Core envelope decay |
| Envelope `terms` | \(N\) | `24` | Finite arrival count |
| Clock `word_block` | — | `4096` | Retained for constructor compatibility; no longer used for symbol generation |

The code checks `n_qudits` and `d` are at least one before converting them to
integers; it does not require integer-typed arguments. It checks nonnegative
damping rates and positive orbit radius, but does not check the ordering
\(\gamma_{\text{sym}}<\gamma_{\text{anti}}\). That ordering holds for the
defaults and expresses intended selective damping, not a constructor
invariant. The direct Sturmian symbol calculation uses \(O(1)\) memory per
index and does not retain earlier symbols. The clock retains its fixed
Jacobian array, so repeated `step` calls have memory independent of stream
length (for fixed `knot_count`); its numerical state and array work are
\(O(D)\) for fixed clock and envelope sizes. `run` still collects every
output, so its retained output list grows with stream length.

## 6. Step stability, sampling, and monotonic decay

For \(k_{\text{char}}>0\), \(\beta>0\), and \(n_{\text{qudits}}\ge1\), the
largest block angular rate is

\[
\omega_{\max}=\beta\left(
1+\frac{\ln(1+(n_{\text{qudits}}-1)/k_{\text{char}})}{\ln\varphi}
\right).
\]

Combining it with \(\Delta t_t\le\varphi t_0\) gives the sufficient
all-samples phase-increment condition

\[
\varphi t_0\beta\left(
1+\frac{\ln(1+(n_{\text{qudits}}-1)/k_{\text{char}})}{\ln\varphi}
\right)<\pi.
\tag{1}
\]

For negative \(\beta\), replace \(\beta\) by \(|\beta|\) when bounding phase
magnitude. Condition (1) keeps every modeled per-step rotation below
\(\pi\); it is a sufficient sampling/aliasing bound, not a guarantee of
accurate EEG band separation.

At uniform acquisition rate \(f_s\), if one warped step is interpreted as
one acquired sample, its equivalent instantaneous frequency is

\[
f_{k,t}^{\mathrm{eq}}=\frac{\omega_k\Delta t_t}{2\pi}f_s.
\]

Then (1) implies \(|f_{k,t}^{\mathrm{eq}}|<f_s/2\), including rates in the
stated `250–2,000 Hz` range. The clock uses dimensionless per-sample warped
increments; this equation alone does not calibrate those increments to
seconds or establish a fixed physical frequency. To target a physical
maximum \(f_{\mathrm{target}}<f_s/2\) under this interpretation, the stronger
sufficient bound is

\[
\varphi t_0|\beta|\left(
1+\frac{\ln(1+(n_{\text{qudits}}-1)/k_{\text{char}})}{\ln\varphi}
\right)
\le \frac{2\pi f_{\mathrm{target}}}{f_s}.
\tag{2}
\]

Thus rates from 250 to 2,000 Hz require a sampling-rate-specific calibration
if the goal is a fixed band in hertz. For the defaults,
\(\omega_{\max}\varphi t_0\) is approximately \(1.12<\pi\), so the sufficient
per-sample bound holds; that numerical check does not validate EEG
frequency mapping.

With zero drive, the exact odd-branch norm update is

\[
\|\psi_-^{\,\mathrm{new}}\|_2
=e^{-\gamma_{\mathrm{anti}}\Delta t_t}\|\psi_-\|_2.
\]

Since \(\Delta t_t>0\), it is non-increasing for the code-allowed
\(\gamma_{\mathrm{anti}}\ge0\), and strictly decreasing when
\(\gamma_{\mathrm{anti}}>0\) and the branch is nonzero. The phase rotation
does not change this norm. For the ideal radial map without the code's
\(10^{-12}\) magnitude offset and \(10^{-6}\) floor, radial error contracts
by \(e^{-\gamma_{\mathrm{sym}}\Delta t_t}\); the implemented stabilizers and
floor make that ideal statement approximate near zero. The inequality
\(0\le\gamma_{\mathrm{sym}}<\gamma_{\mathrm{anti}}\) is a design choice for
faster odd-branch decay, not required for odd-branch monotonicity.

## 7. Scalp EEG interface

### 7.1 Paired homologous channels

`FourPillarCore.step(u, t_idx)` remains the backward-compatible scalar API.
The implemented EEG constructor
`FourPillarCore.for_paired_channels(channel_pairs, sampling_rate_hz, ...)`
adds `step_channels(x_t, t_idx)`. For \(m\) left/right pairs it uses one block
with \(n_{\text{qudits}}=1,\ d=2m\). The flat input order is

\[
x_t=
(x_{L,1},\ldots,x_{L,m},x_{R,m},\ldots,x_{R,1}),
\]

for `channel_pairs=[(L1,R1),...,(Lm,Rm)]`. Thus the documented four pairs
F3/F4, C3/C4, P3/P4, O1/O2 use a single \(d=8\) block; custom layouts must
also have an even number of unique channel names. This single-block layout
makes the existing reversal \(M\) swap each homolog directly without
inventing a second channel-pairing permutation. Under \(M\), each \(L_j\)
maps to \(R_j\), and each \(R_j\) maps to \(L_j\).

The vector drive uses an identity diagonal channel map \(W=I\):

\[
\xi_t=\kappa g_t\tanh(x_t),\qquad MW=WM.
\]

The map is implemented as an immutable all-ones diagonal weight vector rather
than a dense matrix, so it commutes exactly with \(M\) and uses \(O(D)\)
storage. Since elementwise `tanh` also commutes with coordinate permutation,
\(Mx_t=x_t\) implies \(M\xi_t=\xi_t\) and \(P_-\xi_t=0\). The constructor
starts each coordinate at radius \(r_0\) with mirror-paired phase, in the even
subspace; with this input and one block's common frequency, symmetric inputs
preserve zero odd state up to floating-point arithmetic. The factory
calibrates \(t_0\) using
`calibrate_t0_for_sampling_rate` and Equation (2). The requested target is
strictly below Nyquist (default \(0.45f_s\)); this is a sufficient discrete
phase bound, not a physiological band-separation calibration.

Both scalar `step` and vector `step_channels` results include

\[
A_t=\texttt{radial\_excursion}
=\left\|\,|\psi_+^{\,\mathrm{new}}|-r_0\mathbf 1\,\right\|_2.
\]

This \(O(D)\) statistic can flag even-branch magnitude excursions alongside
\(R_t=\texttt{residual}\); it is not guaranteed to detect every bilateral
artifact and requires empirically chosen thresholds.

### 7.2 Bilateral/common-mode blind spot

For any symmetric disturbance \(a\) satisfying \(Ma=a\), its odd projection
vanishes exactly:

\[
P_-a=\frac{I-M}{2}a=0,\qquad P_+a=a.
\tag{4}
\]

Under the implemented equivariant input map, a channel vector with
\(Mx_t=x_t\) therefore contributes no odd-branch drive. Symmetric eye blinks
or common-mode mains pickup can occupy the even branch and are not canceled
by mirror subtraction. Equation (4) concerns the disturbance's projected contribution:
it does not imply the returned `residual` is zero if the state already has
odd energy. With symmetric initial state and only symmetric drive, the
commuting rotations and scalar odd-branch decay preserve zero odd state.
The current scalar random-weight input does not establish this property for
real EEG channels.

The implemented `radial_excursion` uses the even branch already computed and
requires only \(O(D)\) work and no history. It can respond to bilateral
amplitude excursions that leave \(R_t\) small, but an artifact that does not
move state magnitude may evade \(A_t\). Thresholds and sensitivity must be
established empirically.

## 8. Falsifiable streaming baseline protocol

`eeg_pipeline.py benchmark` implements a deterministic generated multi-session
protocol. Calibration session seeds and held-out session seeds are disjoint.
Calibration data contain only clean synthetic samples; thresholds are frozen
before held-out streams are processed. Candidate scores \(R_t\) and \(A_t\)
are evaluated separately against the causal moving z-score and causal
first-order high-pass/low-pass cascade with exponentially weighted RMS.
The latter is an intentionally lightweight fixed-order baseline, not a
claimed clinical EEG filter.

For clarity, let \(x_{c,t}\) be channel \(c\), \(\mu_{c,t}\) and \(v_{c,t}\)
its causal exponentially weighted mean and variance, and \(b_{c,t}\) the
output of a causal fixed-order bandpass filter. For the implemented cascade,
with \(a_L=e^{-2\pi(1\,\mathrm{Hz})/f_s}\) and
\(a_H=e^{-2\pi(40\,\mathrm{Hz})/f_s}\), the high-pass and low-pass states are

\[
h_{c,t}=a_L(h_{c,t-1}+x_{c,t}-x_{c,t-1}),\qquad
b_{c,t}=(1-a_H)h_{c,t}+a_Hb_{c,t-1}.
\]

Define baseline scores

\[
\mu_{c,t}=\lambda\mu_{c,t-1}+(1-\lambda)x_{c,t},\qquad
v_{c,t}=\lambda v_{c,t-1}+(1-\lambda)(x_{c,t}-\mu_{c,t})^2,
\]

\[
S_t^{z}=\max_c\frac{|x_{c,t}-\mu_{c,t}|}{\sqrt{v_{c,t}}+\epsilon},
\qquad
S_t^{\mathrm{RMS}}=\max_c\sqrt{q_{c,t}},
\qquad
q_{c,t}=\lambda q_{c,t-1}+(1-\lambda)b_{c,t}^2,
\]

with fixed \(\epsilon>0\) and \(0<\lambda<1\). The implementation uses
\(\lambda=0.98\), \(\epsilon=10^{-8}\), and a 1–40 Hz first-order filter
cascade. On calibration clean data, each score threshold is the higher
empirical \(1-a\) quantile estimated from a fixed-capacity (20,000 sample)
reservoir. This makes calibration working memory bounded and the quantile
approximate; the implemented detector alarms for \(S_t>\vartheta\), and the
estimated false-alarm rate need not equal \(a\). Thresholds are frozen before
evaluation. The benchmark reports false alarms per clean
second, event sensitivity, and first-detection delay separately for unilateral
and bilateral synthetic events, per held-out session. This generated protocol
is a code-path check, not evidence of real-recording performance. On labeled
recordings, calibration and evaluation must use disjoint subjects or
sessions, with labels available only to the evaluator; do not tune thresholds
on held-out data. No performance advantage is assumed.

For each fixed channel count \(D\), the gate, both baselines, CSV/TSV reader,
and optional EDF reader use \(O(D)\) sample state and \(O(D)\) work per
sample, independent of stream length. Calibration uses bounded reservoir
state per score. Count method state, not optional output traces.

`eeg_pipeline.py file` streams numeric CSV/TSV data using only the standard
library plus NumPy. EDF support lazily uses optional MNE and reads one sample
at a time. The CLI requires explicit homologous `--pairs`, CSV/TSV
`--sampling-rate`, and user-supplied residual/radial thresholds. It emits
JSON-lines records with `clean`, `unilateral`, `bilateral`, or `mixed`
classification, separate flags, a coarse good/review contact-quality
summary, scores, per-sample processing latency, and running throughput.
These threshold classifications are operator-configured engineering flags,
not validated contact diagnoses.

## 9. Caveats and scope boundary

The project is limited to engineering research on non-invasive scalp EEG
contact-quality monitoring, artifact gating, and experimental signal
tracking. Scalp EEG reflects volume-conducted electrical activity with
spatial blurring; parity is an imposed channel-order symmetry, not a proven
physiological decomposition. Orthogonality \(P_+P_-=0\) is algebraic and does
not imply statistical independence or separation of signal and sensor noise.
Likewise, the discrete radial map is not a thermodynamic model and does not
establish zero heat flux. Sampling bounds are sufficient algebraic conditions
under stated assumptions, while artifact sensitivity, threshold stability,
frequency interpretation, and generalization require measurements. Do not
use or describe this front end as a clinical diagnosis, prognosis, or
treatment system.
