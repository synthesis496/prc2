# FourPillarCore

FourPillarCore is a lightweight, streaming signal-processing front end for
non-invasive scalp EEG contact-quality and artifact gating. It is not a
clinical diagnosis, prognosis, or treatment tool.

## Streaming paired-channel gate

Install NumPy, then stream a headered CSV/TSV file with explicitly paired
homologous channels and operator-selected thresholds:

```sh
PYTHONPATH=. python -m eeg_pipeline file recording.csv \
  --pairs F3:F4,C3:C4,P3:P4,O1:O2 \
  --sampling-rate 250 \
  --residual-threshold 0.1 \
  --radial-threshold 0.2
```

The channel vector order is all left channels followed by right channels in
reverse pair order, so the within-block reversal swaps homologous electrodes.
CSV/TSV input is read one numeric sample at a time. EDF is supported through
optional lazy MNE support; provide the same `--pairs` and explicit thresholds.
Output is JSON Lines with separate unilateral/bilateral flags, a coarse
good/review contact-quality indicator, gate scores, and processing
latency/throughput. Thresholds are not clinically validated.

Run the generated disjoint-session benchmark protocol with:

```sh
PYTHONPATH=. python -m eeg_pipeline benchmark --sampling-rate 250
```

Benchmark results are synthetic protocol checks, not EEG performance
evidence. The benchmark reports candidate and baseline outcomes per held-out
session, including false alarms per clean second, sensitivity, and detection
delay for unilateral and bilateral event classes. See [`THEORY.md`](THEORY.md)
for the model equations, limits, and evaluation assumptions.
