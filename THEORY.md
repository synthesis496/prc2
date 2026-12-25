FourPillarCore Theory
Bilingual specification linking the four-pillar design notes to the runtime math in FourPillarCore. Unlike backpropagation networks that tune large weight sets, input streams perturb a fixed dynamical system with golden-ratio timing and mirror splitting. [1]
1. Warped Clock (WarpedFibonacciClock)
The substitution rule maps A -> AB and B -> A (A = 1, B = \(\varphi = (1 + \sqrt{5}) / 2\)) to create a quasi-periodic pulse sequence. Local Jacobians \(J_k = \Delta t_0 / \Delta t_k\) from distinct Fibonacci knots rescale each step as \(\Delta t_{\text{warp}} = t_0 s_t J_k\), preventing exponential interval blow-up. [1]
2. Bounded Envelope (FiniteAreaEnvelope)
Instead of raw impulses, N Gaussian pulses centered at \(F_{n}t_{0}\) with width σ and weights \(q^{n}\) (0 < q < 1) form a smooth modulation gain \(1 + T_q(\tau)\). Its total area stays below \(\sqrt{\pi}\,\sigma\,q/(1 - q)\), and omitting terms past N leaves an error bounded by \(q^{N+1}/(1 - q)\). [1]
3. Logarithmic Spectrum (log_phi_spectrum)
Block index \(k \in \{0, \dots, n_{\text{qudits}} - 1\}\) maps to \(\theta_\varphi(k) = \ln(1 + k / k_c) / \ln \varphi\). Assigning \(\omega_k = \beta(1 + \theta_\varphi(k))\) and \(w_k = q^k\) (\(q = \varphi^{-\alpha}\)) spreads timescales (แยกหลายสเกลเวลา) while avoiding high-mode phase aliasing.
4. Symmetry Split and Orbit Readout (FourPillarCore)
An intra-block index reversal M (M² = I) replaces the symbolic mirror folding notes and splits state ψ into orthogonal parts: [1]
\(\psi _{\text{sym}}=\tfrac{1}{2}(\psi +M\psi ),\qquad \psi _{\text{anti}}=\tfrac{1}{2}(\psi -M\psi )\)
Symmetric branch (psi_sym): rotates at \(\omega_k \Delta t_{\text{warp}}\) while pulling radius toward r₀ at rate \(\gamma _{\text{sym}}\) .
Antisymmetric branch (psi_anti): damps faster at \(\gamma_{\text{anti}} > \gamma_{\text{sym}}\), serving as a numerical stand-in for the Lindblad healing operator.
Direct outputs: residual tracks \(\Vert{}\psi_{\text{anti}}\Vert{}_2\) (inspired by the note's cancellation law) and coherence reads the weighted inner product of \(\psi _{\text{sym}}\) without input delay buffers or regression weights. [1]
5. Scope and Limits
Block reversal enforces algebraic orthogonality only; real sensor noise can still project onto \(\psi _{\text{sym}}\).
Orbit stability is numerical rather than a proof of zero heat flow (Δ Q = 0), so t0, input_scale, gamma_sym, and gamma_anti need sweep checks per signal family. 
