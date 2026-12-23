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

## 5. Roofline-style classification (task 5)

`src/roofline.py` times `A @ B` for square matrices of size
[128, 256, 512, 1024, 2048] (achieved FLOP/s = 2n^3/time, max threads) and
a large element-wise add on two 50M-element float32 vectors (achieved
bandwidth = 3*4*N/time -- read a, read b, write c). CPU peak lookup
(`results/roofline_peaks.csv`):

- **Memory bandwidth**: 68.26 GB/s, from the documented spec (LPDDR4X-4266
  on a 128-bit bus: 4.266e9 transfers/s x 16 bytes).
- **Compute**: Apple doesn't publish a CPU FLOP/s number. A first estimate
  from the documented core config alone (4 performance cores x ~3.2 GHz x
  ~32 NEON FLOPs/cycle/core, a commonly cited third-party figure) gives
  ~410 GFLOP/s -- but every matmul measurement below *exceeds that*, because
  on macOS `torch`'s CPU matmul goes through Accelerate's BLAS, which
  offloads to the AMX matrix coprocessor rather than plain NEON. Revised
  peak used: ~2000 GFLOP/s (third-party reverse-engineered AMX estimate).
  Neither number is a vendor spec, and the mismatch between them is itself
  the point: "look up CPU peak" doesn't have a clean answer on hardware
  that doesn't publish it.

| n | achieved GFLOP/s | % of peak | intensity (FLOPs/byte) | classification |
|---|---|---|---|---|
| 128 | 729 | 36% | 21.3 | memory-bound |
| 256 | 1097 | 55% | 42.7 | compute-bound |
| 512 | 1315 | 66% | 85.3 | compute-bound |
| 1024 | 1176 | 59% | 170.7 | compute-bound |
| 2048 | 906 | 45% | 341.3 | compute-bound |

| workload | achieved GB/s | % of peak | intensity (FLOPs/byte) | classification |
|---|---|---|---|---|
| element-wise add (N=50M) | 42.8 | 63% | 0.083 | memory-bound |

![Roofline: matmul achieved FLOP/s vs peak](results/roofline.png)

Classification uses the standard roofline test: arithmetic intensity vs.
the ridge point (peak_compute / peak_bandwidth = 2000/68.26 ~= **29.3
FLOPs/byte**). Matmul's intensity is `n/6` under a naive (no-cache-reuse)
memory-traffic estimate, so it crosses the ridge between n=128 (21.3,
just below) and n=256 (42.7, above) -- consistent with the measured %-of-peak
rising from 36% to 55-66% in that same range, then falling off again at
n=1024/2048 as the matrices stop fitting in cache and real (not naive)
memory traffic grows. The element-wise add's intensity (0.083 FLOPs/byte,
one add per 12 bytes moved) is nearly 3 orders of magnitude below the ridge
-- unambiguously memory-bound, which also matches why it only reaches 63%
of the memory bandwidth peak rather than more: a single elementwise op
still carries per-call dispatch overhead that a pure bandwidth number
doesn't capture.

## 6. Energy and carbon estimate (task 6)

`src/energy_carbon.py` wraps one training run (`BaselineCNN`, 1 epoch over
the full 55k-image training set) and one inference run (a single pass over
the 10k-image test set, batch 128) in CodeCarbon's `OfflineEmissionsTracker`
(`results/emissions_training.csv`, `results/emissions_inference.csv`,
summarized in `results/energy_carbon_summary.csv`).

| run | wall time | energy | CO2eq |
|---|---|---|---|
| training (1 epoch) | 31.4 s | 0.070 Wh | 0.044 g |
| inference (full test set) | 2.0 s | 0.004 Wh | 0.003 g |

**Why these are estimates, not measurements**: CodeCarbon on this machine
can't read a hardware power counter (no Intel RAPL on Apple Silicon, and
no `sudo` for `powermetrics`), so it falls back to a fixed constant power
draw per component (5 W CPU, 3 W RAM here, visible in the raw CSVs) instead
of sampling actual instantaneous power. On top of that, the offline tracker
was given a fixed country code (Poland) rather than looking up this
machine's real location, and converts energy to CO2 using that country's
*average* grid carbon intensity, not the actual generation mix at the time
of the run. So both numbers are: (wall time) x (a constant, not measured,
power draw) x (a national average, not local, carbon intensity) -- useful
for relative comparisons (training here costs ~16x the energy of one
inference pass, matching the ~16x wall-time ratio, since the power model is
time-based) but not a precise real-world carbon figure.

## 7. PyTorch vs. ONNX Runtime (task 7)

`src/pytorch_vs_onnx.py` runs the exact single-sample protocol (warm-up 10,
100 reps, seed 42) against the same input, once through the eager PyTorch
model and once through ONNX Runtime loading Lab 8's `baseline.onnx`
(`results/pytorch_vs_onnx.csv`).

| runtime | p50 | p95 | mean | std |
|---|---|---|---|---|
| PyTorch (eager) | 0.312 ms | 0.561 ms | 0.345 ms | 0.087 ms |
| ONNX Runtime | 0.280 ms | 0.339 ms | 0.229 ms | 0.094 ms |

Mean difference (PyTorch - ONNX) = **0.116 ms**. Pooled run-to-run standard
deviation across both runtimes = **0.091 ms**. Since 0.116 ms > 0.091 ms,
**the difference exceeds run-to-run variation** -- ONNX Runtime is
genuinely faster here, not just noise, and the gap also shows up in a
tighter p95 (0.339 ms vs. 0.561 ms), suggesting ONNX Runtime's graph is
also more consistent call-to-call, not just faster on average.

## Conclusions

Writing the protocol first (task 1) and reusing its warm-up/repetition/seed
settings everywhere else made the later tasks comparable instead of each
picking its own ad-hoc setup. The biggest lesson across tasks 3-5 is that
this hardware doesn't behave like a textbook model: throughput vs. batch
size is reproducibly non-monotonic rather than a clean saturating curve,
thread scaling peaks at 4 threads and gets *worse* at 8 because the M1's
performance/efficiency cores aren't interchangeable, and even "look up the
CPU's peak FLOP/s" has no single right answer on hardware whose matrix
coprocessor isn't officially documented -- the measured numbers themselves
were what exposed that the first, NEON-only peak estimate was wrong. Task 6
is a reminder that CodeCarbon's numbers are only as good as the power model
behind them (a constant wattage, not a live reading, on this machine).
Task 7 is the one case where more rigor flips the earlier Lab 8 conclusion
("ONNX and PyTorch were about the same") into a statistically supported
one: with full distributions instead of one timed call, ONNX Runtime's
speed advantage here is larger than the run-to-run noise.
