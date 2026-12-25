"""Streaming EEG readers, gate-event output, baselines, and benchmark CLI.

The numeric CSV/TSV reader is standard-library-only. EDF support imports MNE
only when an EDF file is opened. No recording samples are accumulated.
"""

import argparse
import csv
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from reservoir2 import FourPillarCore


@dataclass(frozen=True)
class NumericRecording:
    channel_names: tuple
    sampling_rate_hz: float
    samples: Iterator[np.ndarray]


def _float_row(row):
    try:
        return [float(value) for value in row]
    except ValueError:
        return None


def open_recording(path, sampling_rate_hz=None, channels=None):
    """Open CSV/TSV or EDF and return metadata plus a one-sample iterator."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".csv", ".tsv", ".txt"):
        delimiter = "\t" if suffix == ".tsv" else ","
        with path.open("r", newline="", encoding="utf-8-sig") as stream:
            reader = csv.reader(stream, delimiter=delimiter)
            first = next(reader, None)
            if first is None:
                raise ValueError("recording file is empty")
            first_values = _float_row(first)
            if first_values is None:
                names = tuple(cell.strip() for cell in first)
                first_data = None
            else:
                if not np.all(np.isfinite(first_values)):
                    raise ValueError("non-finite sample at row 1")
                names = tuple(f"ch{idx}" for idx in range(len(first_values)))
                first_data = first_values
        if sampling_rate_hz is None or not np.isfinite(sampling_rate_hz) or sampling_rate_hz <= 0:
            raise ValueError("CSV/TSV input requires a positive sampling_rate_hz")
        selected = _select_channels(names, channels)

        def csv_samples():
            with path.open("r", newline="", encoding="utf-8-sig") as stream:
                reader = csv.reader(stream, delimiter=delimiter)
                if first_data is None:
                    next(reader, None)
                else:
                    yield np.asarray(first_data, dtype=np.float64)[list(selected)]
                for row_number, row in enumerate(reader, start=2):
                    values = _float_row(row)
                    if values is None or len(values) != len(names):
                        raise ValueError(f"invalid numeric row {row_number}")
                    sample = np.asarray(values, dtype=np.float64)[list(selected)]
                    if not np.all(np.isfinite(sample)):
                        raise ValueError(f"non-finite sample at row {row_number}")
                    yield sample

        return NumericRecording(
            tuple(names[idx] for idx in selected), float(sampling_rate_hz), csv_samples()
        )

    if suffix == ".edf":
        try:
            import mne
        except ImportError as exc:
            raise RuntimeError("EDF reading requires the optional 'mne' package") from exc
        raw = mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR")
        names = tuple(raw.ch_names)
        selected = _select_channels(names, channels)
        fs = float(raw.info["sfreq"])

        def edf_samples():
            try:
                for index in range(raw.n_times):
                    yield raw.get_data(picks=list(selected), start=index, stop=index + 1)[:, 0]
            finally:
                raw.close()

        return NumericRecording(
            tuple(names[idx] for idx in selected), fs, edf_samples()
        )
    raise ValueError("supported recording formats are CSV, TSV, and EDF")


def _select_channels(names, requested):
    if requested is None:
        return tuple(range(len(names)))
    lookup = {name.casefold(): idx for idx, name in enumerate(names)}
    missing = [name for name in requested if name.casefold() not in lookup]
    if missing:
        raise ValueError(f"recording is missing channels: {', '.join(missing)}")
    return tuple(lookup[name.casefold()] for name in requested)


@dataclass(frozen=True)
class GateThresholds:
    residual: float
    radial_excursion: float


@dataclass(frozen=True)
class GateEvent:
    sample_index: int
    classification: str
    unilateral_flag: bool
    bilateral_flag: bool
    contact_quality: str
    residual: float
    radial_excursion: float
    coherence: float
    latency_ms: float
    throughput_samples_per_second: float


def stream_gate(core, recording, thresholds):
    """Yield JSON-friendly per-sample gate records without retaining history."""
    start = time.perf_counter()
    for index, sample in enumerate(recording.samples):
        sample_start = time.perf_counter()
        result = core.step_channels(sample, index)
        unilateral = result["residual"] > thresholds.residual
        bilateral = result["radial_excursion"] > thresholds.radial_excursion
        if unilateral and bilateral:
            classification = "mixed"
        elif unilateral:
            classification = "unilateral"
        elif bilateral:
            classification = "bilateral"
        else:
            classification = "clean"
        now = time.perf_counter()
        elapsed = max(now - start, 1e-12)
        latency_ms = (now - sample_start) * 1000.0
        throughput = (index + 1) / elapsed
        yield GateEvent(
            sample_index=index,
            classification=classification,
            unilateral_flag=unilateral,
            bilateral_flag=bilateral,
            contact_quality="review" if classification != "clean" else "good",
            residual=result["residual"],
            radial_excursion=result["radial_excursion"],
            coherence=result["coherence"],
            latency_ms=latency_ms,
            throughput_samples_per_second=throughput,
        )


class EWMovingZScore:
    """Causal exponentially weighted per-channel z-score, O(D) state."""

    def __init__(self, channels, smoothing=0.98, epsilon=1e-8):
        if not 0.0 < smoothing < 1.0:
            raise ValueError("smoothing must lie in (0, 1)")
        self.smoothing = float(smoothing)
        self.epsilon = float(epsilon)
        self.mean = np.zeros(channels)
        self.variance = np.zeros(channels)
        self.initialized = False

    def update(self, sample):
        sample = np.asarray(sample, dtype=np.float64)
        if not self.initialized:
            self.mean[:] = sample
            self.initialized = True
            return 0.0
        delta = sample - self.mean
        self.mean += (1.0 - self.smoothing) * delta
        residual = sample - self.mean
        self.variance = (
            self.smoothing * self.variance
            + (1.0 - self.smoothing) * residual * residual
        )
        return float(
            np.max(np.abs(residual) / (np.sqrt(self.variance) + self.epsilon))
        )


class BandpassRMS:
    """Causal first-order high/low-pass cascade and EW RMS, O(D) state."""

    def __init__(self, channels, sampling_rate_hz, low_hz=1.0, high_hz=40.0,
                 smoothing=0.98):
        fs = float(sampling_rate_hz)
        if not 0.0 < low_hz < high_hz < fs / 2.0:
            raise ValueError("band edges must satisfy 0 < low < high < Nyquist")
        if not 0.0 < smoothing < 1.0:
            raise ValueError("smoothing must lie in (0, 1)")
        self.hp_alpha = math.exp(-2.0 * math.pi * low_hz / fs)
        self.lp_alpha = math.exp(-2.0 * math.pi * high_hz / fs)
        self.smoothing = float(smoothing)
        self.previous_input = np.zeros(channels)
        self.highpass_state = np.zeros(channels)
        self.lowpass_state = np.zeros(channels)
        self.power = np.zeros(channels)

    def update(self, sample):
        sample = np.asarray(sample, dtype=np.float64)
        highpass = self.hp_alpha * (
            self.highpass_state + sample - self.previous_input
        )
        self.previous_input[:] = sample
        self.highpass_state[:] = highpass
        lowpass = (1.0 - self.lp_alpha) * highpass + self.lp_alpha * self.lowpass_state
        self.lowpass_state[:] = lowpass
        self.power = (
            self.smoothing * self.power
            + (1.0 - self.smoothing) * lowpass * lowpass
        )
        return float(np.max(np.sqrt(self.power)))


class BoundedQuantile:
    """Fixed-capacity reservoir sample for approximate streaming quantiles."""

    def __init__(self, capacity=20_000, seed=0):
        self.capacity = int(capacity)
        if self.capacity < 1:
            raise ValueError("capacity must be positive")
        self.values = []
        self.count = 0
        self.random = random.Random(seed)

    def add(self, value):
        self.count += 1
        if len(self.values) < self.capacity:
            self.values.append(float(value))
        else:
            index = self.random.randrange(self.count)
            if index < self.capacity:
                self.values[index] = float(value)

    def threshold(self, false_alarm_target):
        if not 0.0 < false_alarm_target < 1.0 or not self.values:
            raise ValueError("target must lie in (0, 1) and calibration must be nonempty")
        return float(np.quantile(self.values, 1.0 - false_alarm_target, method="higher"))

    def exceedance_rate(self, threshold):
        if not self.values:
            raise ValueError("calibration must be nonempty")
        return sum(value > threshold for value in self.values) / len(self.values)


def _synthetic_session(seed, samples, fs, labeled):
    rng = np.random.default_rng(seed)
    pair_count = 4
    phase = rng.uniform(0.0, 2.0 * np.pi, pair_count)
    event_specs = []
    if labeled:
        event_specs = [
            (int(samples * 0.20), int(samples * 0.26), "bilateral", "blink", 0),
            (int(samples * 0.42), int(samples * 0.42) + 1, "unilateral", "pop", 0),
            (int(samples * 0.62), int(samples * 0.66), "unilateral", "muscle", 0),
        ]
    for index in range(samples):
        time_s = index / fs
        paired = 0.02 * rng.standard_normal(pair_count)
        paired += 0.15 * np.sin(2.0 * np.pi * 10.0 * time_s + phase)
        signal = np.concatenate((paired, paired[::-1]))
        label = "clean"
        for start, end, kind, fault_type, pair_index in event_specs:
            if start <= index < end:
                label = kind
                if fault_type == "pop":
                    signal[pair_index] += 1.5
                elif fault_type == "muscle":
                    signal[pair_index] += 0.6
                elif fault_type == "blink":
                    signal[0] += 0.8
                    signal[-1] += 0.8
        yield signal, label


def _make_model(fs):
    return FourPillarCore.for_paired_channels(
        [("F3", "F4"), ("C3", "C4"), ("P3", "P4"), ("O1", "O2")],
        sampling_rate_hz=fs,
    )


def run_synthetic_benchmark(
    sampling_rate_hz=250.0,
    seconds_per_session=8,
    calibration_sessions=3,
    heldout_sessions=3,
    false_alarm_target=0.01,
    seed=17,
):
    """Calibrate on clean synthetic sessions and evaluate disjoint sessions."""
    fs = float(sampling_rate_hz)
    if not 250.0 <= fs <= 2000.0 or seconds_per_session < 3:
        raise ValueError("sampling rate must be 250..2000 Hz and sessions >= 3 seconds")
    if calibration_sessions < 1 or heldout_sessions < 1:
        raise ValueError("at least one calibration and held-out session are required")
    sample_count = int(seconds_per_session * fs)
    calibration_scores = {
        key: BoundedQuantile(seed=seed + offset)
        for offset, key in enumerate(("residual", "radial_excursion", "ew_z", "bandpass_rms"))
    }
    for session_index in range(calibration_sessions):
        core = _make_model(fs)
        zscore = EWMovingZScore(8)
        rms = BandpassRMS(8, fs)
        for index, (signal, _) in enumerate(
            _synthetic_session(seed + session_index, sample_count, fs, False)
        ):
            result = core.step_channels(signal, index)
            calibration_scores["residual"].add(result["residual"])
            calibration_scores["radial_excursion"].add(result["radial_excursion"])
            calibration_scores["ew_z"].add(zscore.update(signal))
            calibration_scores["bandpass_rms"].add(rms.update(signal))
    thresholds = {
        key: values.threshold(false_alarm_target)
        for key, values in calibration_scores.items()
    }
    calibration_exceedance_rates = {
        key: values.exceedance_rate(thresholds[key])
        for key, values in calibration_scores.items()
    }
    reports = []
    for session_index in range(heldout_sessions):
        name = f"heldout-session-{session_index + 1}"
        core = _make_model(fs)
        # Both core-derived statistics come from the same state transition.
        baseline_detectors = {
            "ew_z": EWMovingZScore(8),
            "bandpass_rms": BandpassRMS(8, fs),
        }
        per_method = {
            key: {
                "false_alarms": 0,
                "last_alarm": False,
                "event_detected": {"unilateral": 0, "bilateral": 0},
                "event_delays": {"unilateral": [], "bilateral": []},
                "seen_events": set(),
            }
            for key in ("residual", "radial_excursion", "ew_z", "bandpass_rms")
        }
        event_specs = [
            (int(sample_count * 0.20), int(sample_count * 0.26), "bilateral", "blink"),
            (int(sample_count * 0.42), int(sample_count * 0.42) + 1, "unilateral", "pop"),
            (int(sample_count * 0.62), int(sample_count * 0.66), "unilateral", "muscle"),
        ]
        event_totals = {
            kind: sum(1 for _, _, event_kind, _ in event_specs if event_kind == kind)
            for kind in ("unilateral", "bilateral")
        }
        clean_count = 0
        for index, (signal, label) in enumerate(
            _synthetic_session(seed + 100_000 + session_index, sample_count, fs, True)
        ):
            # One core update supplies both candidate values.
            core_output = core.step_channels(signal, index)
            scores = {
                "residual": core_output["residual"],
                "radial_excursion": core_output["radial_excursion"],
                "ew_z": baseline_detectors["ew_z"].update(signal),
                "bandpass_rms": baseline_detectors["bandpass_rms"].update(signal),
            }
            if label == "clean":
                clean_count += 1
            for key, score in scores.items():
                alarm = score > thresholds[key]
                stats = per_method[key]
                if label == "clean" and alarm and not stats["last_alarm"]:
                    stats["false_alarms"] += 1
                stats["last_alarm"] = alarm
                event = next(
                    ((start, end, kind, event_type)
                     for start, end, kind, event_type in event_specs
                     if start <= index < end),
                    None,
                )
                if event is not None:
                    start, _, kind, event_type = event
                    marker = (event_type, start)
                    if alarm and marker not in stats["seen_events"]:
                        stats["seen_events"].add(marker)
                        stats["event_detected"][kind] += 1
                        stats["event_delays"][kind].append((index - start) / fs)
        report = {"session": name, "synthetic": True,
                  "clean_seconds": clean_count / fs, "methods": {}}
        for key, stats in per_method.items():
            report["methods"][key] = {
                "false_alarms_per_clean_second": stats["false_alarms"] / max(clean_count / fs, 1e-12),
                "event_sensitivity": {
                    kind: stats["event_detected"][kind] / event_totals[kind]
                    for kind in ("unilateral", "bilateral")
                },
                "mean_detection_delay_seconds": {
                    kind: (
                        float(np.mean(stats["event_delays"][kind]))
                        if stats["event_delays"][kind] else None
                    )
                    for kind in ("unilateral", "bilateral")
                },
            }
        reports.append(report)
    return {
        "protocol": {
            "type": "synthetic-multi-session",
            "calibration_sessions": [f"calibration-session-{i + 1}" for i in range(calibration_sessions)],
            "heldout_sessions": [report["session"] for report in reports],
            "false_alarm_target": false_alarm_target,
            "thresholds_from_clean_calibration_only": thresholds,
            "estimated_calibration_false_alarm_rates": calibration_exceedance_rates,
            "threshold_quantile": "bounded reservoir sample; higher empirical quantile",
            "events": [
                "unilateral electrode pop",
                "one-sided muscle burst",
                "bilateral symmetric blink",
            ],
            "warning": "Synthetic results are protocol checks, not EEG performance evidence.",
        },
        "sessions": reports,
    }


def _parse_pairs(value):
    pairs = []
    for token in value.split(","):
        sides = token.split(":")
        if len(sides) != 2 or not all(sides):
            raise argparse.ArgumentTypeError("pairs use LEFT:RIGHT,LEFT:RIGHT syntax")
        pairs.append(tuple(sides))
    return pairs


def main(argv=None):
    parser = argparse.ArgumentParser(description="Streaming scalp EEG quality/artifact gate")
    commands = parser.add_subparsers(dest="command", required=True)
    file_parser = commands.add_parser("file", help="stream a CSV, TSV, or EDF recording")
    file_parser.add_argument("path")
    file_parser.add_argument("--pairs", required=True, type=_parse_pairs)
    file_parser.add_argument("--sampling-rate", type=float)
    file_parser.add_argument("--residual-threshold", type=float, required=True)
    file_parser.add_argument("--radial-threshold", type=float, required=True)
    bench_parser = commands.add_parser("benchmark", help="run generated multi-session protocol")
    bench_parser.add_argument("--sampling-rate", type=float, default=250.0)
    bench_parser.add_argument("--seconds", type=int, default=8)
    bench_parser.add_argument("--calibration-sessions", type=int, default=3)
    bench_parser.add_argument("--heldout-sessions", type=int, default=3)
    bench_parser.add_argument("--false-alarm-target", type=float, default=0.01)
    args = parser.parse_args(argv)
    if args.command == "benchmark":
        print(json.dumps(run_synthetic_benchmark(
            args.sampling_rate, args.seconds, args.calibration_sessions,
            args.heldout_sessions, args.false_alarm_target,
        ), indent=2))
        return 0

    names = tuple(pair[0] for pair in args.pairs) + tuple(
        pair[1] for pair in reversed(args.pairs)
    )
    recording = open_recording(args.path, args.sampling_rate, names)
    core = FourPillarCore.for_paired_channels(
        args.pairs, recording.sampling_rate_hz
    )
    thresholds = GateThresholds(args.residual_threshold, args.radial_threshold)
    for event in stream_gate(core, recording, thresholds):
        print(json.dumps(asdict(event), separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
