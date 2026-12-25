import json

import numpy as np
import pytest

from eeg_pipeline import (
    BandpassRMS,
    EWMovingZScore,
    GateThresholds,
    open_recording,
    run_synthetic_benchmark,
    stream_gate,
)
from reservoir2 import FourPillarCore, PHI, calibrate_t0_for_sampling_rate


PAIR_LAYOUT = [("F3", "F4"), ("C3", "C4"), ("P3", "P4"), ("O1", "O2")]


def test_paired_channel_identity_map_commutes_with_mirror():
    core = FourPillarCore.for_paired_channels(PAIR_LAYOUT, sampling_rate_hz=250)
    vector = np.arange(core.dim, dtype=np.float64)
    mapped = core.channel_input_weights * vector
    assert np.allclose(core.mirror(mapped), core.channel_input_weights * core.mirror(vector))
    assert core.channel_names == ("F3", "C3", "P3", "O1", "O2", "P4", "C4", "F4")
    assert core.dim == 8
    assert not core.channel_input_weights.flags.writeable


def test_symmetric_channel_input_does_not_excitate_odd_branch():
    core = FourPillarCore.for_paired_channels(PAIR_LAYOUT, sampling_rate_hz=250)
    symmetric_sample = np.asarray([0.3, -0.1, 0.2, 0.4, 0.4, 0.2, -0.1, 0.3])
    assert np.allclose(core.mirror(core.psi), core.psi)
    for index in range(10):
        output = core.step_channels(symmetric_sample, index)
        assert output["residual"] == pytest.approx(0.0, abs=1e-14)
    assert core.conservation_residual() == pytest.approx(0.0, abs=1e-14)


def test_bilateral_excursion_statistic_responds_without_odd_residual():
    core = FourPillarCore.for_paired_channels(PAIR_LAYOUT, sampling_rate_hz=250)
    core._psi0 = np.ones(core.dim, dtype=np.complex128)
    core.psi = core._psi0.copy()
    quiet = core.step_channels(np.zeros(core.dim), 0)
    bilateral = core.step_channels(np.full(core.dim, 8.0), 1)
    assert bilateral["residual"] == pytest.approx(0.0, abs=1e-14)
    assert bilateral["radial_excursion"] > quiet["radial_excursion"]


def test_sampling_rate_calibration_respects_equation_two():
    fs = 2000.0
    target = 0.45 * fs
    t0 = calibrate_t0_for_sampling_rate(fs, target, n_qudits=8)
    omega_max = PHI * (
        1 + np.log1p(7) / np.log(PHI)
    )
    assert PHI * t0 * omega_max <= 2 * np.pi * target / fs
    with pytest.raises(ValueError):
        calibrate_t0_for_sampling_rate(249)
    with pytest.raises(ValueError):
        calibrate_t0_for_sampling_rate(250, 125)


def test_channel_stream_state_does_not_grow_with_samples():
    core = FourPillarCore.for_paired_channels(PAIR_LAYOUT, sampling_rate_hz=250)
    attributes = set(vars(core))
    for index in range(10_000):
        core.step_channels(np.zeros(core.dim), index)
    assert set(vars(core)) == attributes
    assert not hasattr(core.clock, "_word")


def test_numeric_csv_adapter_and_structured_gate_events(tmp_path):
    path = tmp_path / "recording.csv"
    path.write_text(
        "F3,C3,P3,O1,O2,P4,C4,F4\n"
        "0,0,0,0,0,0,0,0\n"
        "0.1,0.2,0.3,0.4,0.4,0.3,0.2,0.1\n"
    )
    recording = open_recording(path, 250, [
        "F3", "C3", "P3", "O1", "O2", "P4", "C4", "F4"
    ])
    assert recording.channel_names[0] == "F3"
    assert recording.sampling_rate_hz == 250
    core = FourPillarCore.for_paired_channels(PAIR_LAYOUT, 250)
    events = list(stream_gate(core, recording, GateThresholds(1e6, 1e6)))
    assert len(events) == 2
    assert events[0].classification == "clean"
    assert events[0].contact_quality == "good"
    assert events[0].latency_ms >= 0
    assert events[0].throughput_samples_per_second > 0
    assert json.loads(json.dumps(events[0].__dict__))["sample_index"] == 0


def test_streaming_baselines_keep_fixed_per_channel_state():
    zscore = EWMovingZScore(8)
    rms = BandpassRMS(8, 250)
    z_shapes = (zscore.mean.shape, zscore.variance.shape)
    rms_shapes = (
        rms.previous_input.shape,
        rms.highpass_state.shape,
        rms.lowpass_state.shape,
        rms.power.shape,
    )
    for index in range(1000):
        sample = np.full(8, np.sin(index / 10.0))
        assert np.isfinite(zscore.update(sample))
        assert np.isfinite(rms.update(sample))
    assert (zscore.mean.shape, zscore.variance.shape) == z_shapes
    assert (
        rms.previous_input.shape,
        rms.highpass_state.shape,
        rms.lowpass_state.shape,
        rms.power.shape,
    ) == rms_shapes


def test_benchmark_uses_disjoint_sessions_and_reports_each_method():
    report = run_synthetic_benchmark(
        sampling_rate_hz=250,
        seconds_per_session=3,
        calibration_sessions=2,
        heldout_sessions=2,
        false_alarm_target=0.05,
        seed=3,
    )
    protocol = report["protocol"]
    assert set(protocol["calibration_sessions"]).isdisjoint(protocol["heldout_sessions"])
    assert protocol["thresholds_from_clean_calibration_only"]
    assert all(
        rate <= protocol["false_alarm_target"]
        for rate in protocol["estimated_calibration_false_alarm_rates"].values()
    )
    for session in report["sessions"]:
        assert session["synthetic"]
        assert set(session["methods"]) == {
            "residual", "radial_excursion", "ew_z", "bandpass_rms"
        }
        for metrics in session["methods"].values():
            assert metrics["false_alarms_per_clean_second"] >= 0
            assert set(metrics["event_sensitivity"]) == {"unilateral", "bilateral"}
            assert 0 <= metrics["event_sensitivity"]["unilateral"] <= 1
            assert 0 <= metrics["event_sensitivity"]["bilateral"] <= 1
