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
