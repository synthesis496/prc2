import math
import numpy as np

PHI = (1.0 + np.sqrt(5.0)) / 2.0


def distinct_fib_knots(count):
    if count < 1:
        raise ValueError("count must be positive")
    if count == 1:
        return np.asarray([1.0], dtype=np.float64)
    knots = [1.0, 2.0]
    while len(knots) < count:
        knots.append(knots[-1] + knots[-2])
    return np.asarray(knots, dtype=np.float64)


def fibonacci_word(n, chars=("A", "B")):
    if n < 0:
        raise ValueError("n must be non-negative")
    if n == 0:
        return ""
    a, b = chars
    word = a
    while len(word) < n:
        word = "".join((a + b) if ch == a else a for ch in word)[:n]
    return word


def _fibonacci_symbol(t):
    return (
        "A"
        if math.floor((t + 2) / PHI) - math.floor((t + 1) / PHI) == 1
        else "B"
    )


def log_phi_spectrum(n_qudits, d, beta=PHI, k_char=1.0, damp_exp=0.35):
    k = np.arange(n_qudits, dtype=np.float64)
    theta_phi = np.log1p(k / k_char) / np.log(PHI)
    omega_block = beta * (1.0 + theta_phi)
    q = PHI ** (-damp_exp)
    weights_block = q ** k
    return np.repeat(omega_block, d), np.repeat(weights_block, d)


class WarpedFibonacciClock:
    def __init__(self, t0=0.08, knot_count=32, word_block=4096):
        if not np.isfinite(t0) or t0 <= 0.0:
            raise ValueError("t0 must be finite and positive")
        if knot_count < 2:
            raise ValueError("knot_count must be at least 2")
        self.t0 = float(t0)
        self.word_block = int(word_block)
        knots = distinct_fib_knots(knot_count) * self.t0
        gaps = np.diff(knots)
        self.jacobians = gaps[0] / gaps
        self.u_exact = 0.0
        self.tau_elapsed = 0.0

    def reset(self):
        self.u_exact = 0.0
        self.tau_elapsed = 0.0

    def step(self, t_idx):
        if t_idx < 0:
            raise ValueError("t_idx must be non-negative")
        scale = 1.0 if _fibonacci_symbol(t_idx) == "A" else PHI
        jac = self.jacobians[t_idx % len(self.jacobians)]
        dt_warped = self.t0 * scale * jac
        self.tau_elapsed += dt_warped
        self.u_exact += jac
        return dt_warped, self.u_exact


class FiniteAreaEnvelope:
    def __init__(self, t0=0.08, sigma=0.16, q=PHI ** -1, terms=24):
        if not (0.0 < q < 1.0):
            raise ValueError("q must lie in (0, 1)")
        if not np.isfinite(sigma) or sigma <= 0.0:
            raise ValueError("sigma must be finite and positive")
        self.t0 = float(t0)
        self.sigma = float(sigma)
        self.q = float(q)
        n = np.arange(1, terms + 1, dtype=np.float64)
        fib = np.empty(terms, dtype=np.float64)
        fib[0] = 1.0
        if terms > 1:
            fib[1] = 1.0
        for i in range(2, terms):
            fib[i] = fib[i - 1] + fib[i - 2]
        self.arrivals = fib * self.t0
        self.weights = self.q ** n

    @property
    def max_area(self):
        return np.sqrt(np.pi) * self.sigma * (self.q / (1.0 - self.q))

    @property
    def truncation_bound(self):
        return (self.q ** (len(self.weights) + 1)) / (1.0 - self.q)

    def evaluate(self, t):
        diff = (float(t) - self.arrivals) / self.sigma
        return float(np.dot(self.weights, np.exp(-(diff * diff))))


class FourPillarCore:
    def __init__(
        self,
        n_qudits=8,
        d=4,
        t0=0.08,
        gamma_sym=0.04,
        gamma_anti=0.45,
        orbit_radius=1.0,
        beta=PHI,
        k_char=1.0,
        damp_exp=0.35,
        input_scale=0.25,
        knot_count=32,
        seed=42,
    ):
        if n_qudits < 1 or d < 1:
            raise ValueError("n_qudits and d must be positive integers")
        if gamma_sym < 0.0 or gamma_anti < 0.0:
            raise ValueError("damping rates must be non-negative")
        if orbit_radius <= 0.0:
            raise ValueError("orbit_radius must be positive")

        self.n_qudits = int(n_qudits)
        self.d = int(d)
        self.dim = self.n_qudits * self.d
        self.gamma_sym = float(gamma_sym)
        self.gamma_anti = float(gamma_anti)
        self.orbit_radius = float(orbit_radius)
        self.input_scale = float(input_scale)

        indices = np.arange(self.dim)
        starts = (indices // self.d) * self.d
        self._fold_indices = starts + self.d - 1 - (indices - starts)

        self.clock = WarpedFibonacciClock(t0=t0, knot_count=knot_count)
        self.envelope = FiniteAreaEnvelope(t0=t0, sigma=2.0 * t0, q=PHI ** -1)
        self.omega, self.mode_weights = log_phi_spectrum(
            self.n_qudits,
            self.d,
            beta=beta,
            k_char=k_char,
            damp_exp=damp_exp,
        )

        rng = np.random.default_rng(seed)
        raw_w = rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)
        self.w_in = raw_w * (0.5 / np.sqrt(self.dim)) * self.mode_weights

        psi0 = rng.standard_normal(self.dim) + 1j * rng.standard_normal(self.dim)
        self._psi0 = (psi0 / (np.linalg.norm(psi0) + 1e-12)) * self.orbit_radius
        self.psi = self._psi0.copy()

    def reset(self):
        self.clock.reset()
        self.psi = self._psi0.copy()

    def mirror(self, state):
        return state[self._fold_indices]

    def split_symmetry(self, state):
        mirrored = self.mirror(state)
        return 0.5 * (state + mirrored), 0.5 * (state - mirrored)

    def conservation_residual(self):
        _, psi_anti = self.split_symmetry(self.psi)
        return float(np.linalg.norm(psi_anti))

    def step(self, u, t_idx):
        val = float(u)
        if not np.isfinite(val):
            raise ValueError("u must be finite")

        dt, u_exact = self.clock.step(t_idx)
        env_gain = 1.0 + self.envelope.evaluate(self.clock.tau_elapsed)
        psi_sym, psi_anti = self.split_symmetry(self.psi)

        rotor = np.exp(1j * self.omega * dt)
        psi_sym = psi_sym * rotor
        psi_anti = psi_anti * rotor

        drive = self.input_scale * env_gain * np.tanh(val) * self.w_in
        drive_sym, drive_anti = self.split_symmetry(drive)

        mag = np.abs(psi_sym) + 1e-12
        radial = np.exp(-self.gamma_sym * dt) * (mag - self.orbit_radius)
        target_mag = np.maximum(self.orbit_radius + radial, 1e-6)
        psi_sym = psi_sym * (target_mag / mag) + dt * drive_sym
        psi_anti = np.exp(-self.gamma_anti * dt) * psi_anti + dt * drive_anti

        self.psi = psi_sym + psi_anti
        residual = float(np.linalg.norm(psi_anti))
        coherence = float(np.real(np.vdot(self.mode_weights, psi_sym)) / (np.sum(self.mode_weights) + 1e-12))

        return {
            "psi_sym": psi_sym,
            "psi_anti": psi_anti,
            "residual": residual,
            "coherence": coherence,
            "dt": dt,
            "u_exact": u_exact,
        }

    def run(self, stream):
        outputs = []
        for idx, sample in enumerate(stream):
            outputs.append(self.step(sample, idx))
        return outputs
