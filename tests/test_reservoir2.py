import numpy as np
from reservoir2 import (
    FiniteAreaEnvelope,
    FourPillarCore,
    PHI,
    WarpedFibonacciClock,
    _fibonacci_symbol,
    fibonacci_word,
)


def test_sturmian_clock_symbols_match_fibonacci_word_prefix():
    word = fibonacci_word(5000)
    clock = WarpedFibonacciClock()
    for idx, symbol in enumerate(word):
        assert _fibonacci_symbol(idx) == symbol
        scale = 1.0 if symbol == "A" else PHI
        jac = clock.jacobians[idx % len(clock.jacobians)]
        dt, _ = clock.step(idx)
        assert dt == clock.t0 * scale * jac


def test_clock_memory_does_not_grow_with_step_count():
    clock = WarpedFibonacciClock()
    attributes = set(vars(clock))
    jacobian_count = len(clock.jacobians)

    for idx in range(100_000):
        clock.step(idx)

    assert set(vars(clock)) == attributes
    assert len(clock.jacobians) == jacobian_count
    assert not hasattr(clock, "_word")


def test_warped_clock_steps_are_positive_and_monotonic():
    clock = WarpedFibonacciClock(t0=0.08, knot_count=32)
    prev_u = clock.u_exact
    prev_tau = clock.tau_elapsed
    for idx in range(64):
        dt, u_exact = clock.step(idx)
        assert dt > 0.0
        assert u_exact > prev_u
        assert clock.tau_elapsed > prev_tau
        prev_u = u_exact
        prev_tau = clock.tau_elapsed


def test_symmetry_split_orthogonality_and_involution():
    core = FourPillarCore(n_qudits=8, d=4, seed=42)
    assert np.allclose(core.mirror(core.mirror(core.psi)), core.psi)
    psi_sym, psi_anti = core.split_symmetry(core.psi)
    assert abs(np.vdot(psi_sym, psi_anti)) < 1e-12
    assert np.allclose(psi_sym + psi_anti, core.psi)


def test_envelope_area_and_tail_bounds():
    env = FiniteAreaEnvelope(t0=0.08, sigma=0.16, terms=24)
    assert env.evaluate(0.08) <= env.q / (1.0 - env.q)
    assert env.max_area > 0.0
    assert env.truncation_bound < 1e-4


def test_unforced_antisymmetric_branch_decays():
    core = FourPillarCore(n_qudits=8, d=4, gamma_sym=0.04, gamma_anti=0.45, seed=7)
    initial_residual = core.conservation_residual()
    for idx in range(100):
        out = core.step(0.0, idx)
    assert out["residual"] < initial_residual


def test_run_produces_finite_outputs():
    core = FourPillarCore()
    signal = np.sin(np.linspace(0.0, 4.0 * np.pi, 200))
    out = core.run(signal)
    assert len(out) == 200
    assert all(np.isfinite(row["residual"]) for row in out)
    assert all(np.isfinite(row["coherence"]) for row in out)
