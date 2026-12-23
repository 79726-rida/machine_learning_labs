# Lab 9: Benchmarking and Acceleration Concepts

## 1. Benchmark protocol (task 1)

Written before any measurement: [`protocol.md`](protocol.md). Summary:
workload = single-sample inference of the Lab 7/8 `BaselineCNN` on a real
Fashion-MNIST test image; warm-up 10, repetitions 100, seed 42; laptop
plugged in, other apps closed; same protocol parameters reused for every
later task so only one variable changes at a time. Hardware logged once
(`results/hardware.txt`, via `src/log_hardware.py`): MacBook Air, Apple M1
(4 performance + 4 efficiency cores), 8 GB unified memory.

## 2. Single-sample latency percentiles and cold start (task 2)

`src/latency_percentiles.py` times 100 single-sample forward passes after a
10-call warm-up (`results/latency_samples.csv`,
`results/latency_percentiles.csv`), and separately times the first 15 calls
with **no** warm-up discarded (`results/latency_cold_start.csv`) to show
what the warm-up step in the protocol is removing.

| p50 | p95 | p99 |
|---|---|---|
| 0.221 ms | 0.561 ms | 0.619 ms |

![Latency histogram and cold-start effect](results/latency_histogram.png)

**Cold-start effect**: the very first call takes **12.79 ms** — about **58x**
the steady-state p50 — while the mean of the next 9 calls (still before the
warm-up cutoff) is already down to 1.53 ms, and calls after warm-up settle
at ~0.23 ms. This is consistent with one-time costs that only the first
forward pass pays: lazy allocation of intermediate tensors, populating CPU
caches with the model's weights, and PyTorch's internal thread-pool/kernel
dispatch warming up. Discarding 10 warm-up calls (protocol task 1) is enough
here — by call 2 latency is already within noise of the steady state.
