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

## 3. Throughput vs. batch size (task 3)

`src/throughput_batch.py` measures median latency and derived throughput
(`batch_size / median_latency`) at each batch size, same warm-up/repetition
protocol (`results/throughput_batch.csv`).

| batch size | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|---|---|
| throughput (img/s) | 4494 | 3625 | 3920 | 5647 | **2881** | 3807 | 4822 | 6311 |

![Throughput vs batch size](results/throughput_batch.png)

This is **not** the textbook monotonic-then-plateau curve, and it isn't
measurement noise either — re-running the whole sweep reproduces the same
shape (throughput at batch 16 lands at 2814 img/s the second time, within
2.5% of the first run's 2881, and every other batch size is similarly
close). Throughput does end up higher at the largest batch sizes (6311
img/s at 128 vs. 4494 at batch 1 — overhead per call amortizes as expected),
but batches 2-32 don't improve monotonically, with a reproducible dip at
batch 16. The honest read is that "where it stops improving" isn't a single
clean knee here: below batch 64, per-batch-size effects on this small CPU
(cache residency of intermediate activations, how PyTorch's CPU kernels
chunk work across threads at different tensor sizes) dominate over the
expected amortization trend, and only batches of 64+ reliably beat
batch-1 throughput on this hardware.

## 4. CPU thread-count scaling (task 4)

`src/thread_scaling.py` sweeps `torch.set_num_threads(n)` for
n in [1, 2, 4, 8] (this machine has 8 logical cores total, so `max` = 8,
already in the list). Measured at both batch 1 (the protocol's workload)
and batch 128 (added because a single image is too small to show any
threading effect at all — documented deviation from the strict
single-sample protocol) — `results/thread_scaling_batch1.csv`,
`results/thread_scaling_batch128.csv`.

![Thread scaling vs ideal linear speedup](results/thread_scaling.png)

Neither workload gets anywhere near ideal linear speedup, and **both peak
around 4 threads, then get worse at 8**: batch 128 goes 40.1ms (1 thread) →
30.3ms (4 threads, 1.33x) → 33.6ms (8 threads, back down to 1.20x). This
lines up exactly with the hardware: `hardware.txt` logs this M1 as 4
performance + 4 efficiency cores, not 8 homogeneous cores — the 1→4 thread
range is using performance cores and getting real (if sublinear) benefit,
while going to 8 threads pulls in the slower efficiency cores and adds
thread-coordination overhead, so throughput regresses instead of improving
further. Batch 1 barely moves at any thread count (0.35ms → 0.22ms, far
short of even the 2x mark), because a 28x28 single image is too small for
a conv kernel to usefully split across multiple threads — the parallelism
overhead and the problem both stay roughly the same size as threads
increase, so there's nothing for extra threads to speed up.
