"""Task 2: single-sample latency percentiles, histogram, cold-start effects."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import RESULTS_DIR, REPETITIONS, SEED, WARMUP, load_baseline, time_calls
from data import get_dataloaders


def percentile(times_ms, p):
    return float(np.percentile(times_ms, p))


if __name__ == "__main__":
    torch.manual_seed(SEED)
    model = load_baseline()
    _, _, test_loader = get_dataloaders(seed=SEED)
    sample, _ = next(iter(test_loader))
    sample = sample[:1]

    # Cold-start: time the first N calls with NO warm-up discarded, so we can
    # see the effect the protocol's warm-up step is designed to remove.
    cold_times = []
    with torch.no_grad():
        for _ in range(WARMUP + 5):
            import time
            t0 = time.perf_counter()
            model(sample)
            t1 = time.perf_counter()
            cold_times.append((t1 - t0) * 1000)

    # Protocol-correct measurement: warm-up discarded, then REPETITIONS timed calls.
    def call():
        with torch.no_grad():
            model(sample)

    times_s = time_calls(call, warmup=WARMUP, repetitions=REPETITIONS)
    times_ms = [t * 1000 for t in times_s]

    p50, p95, p99 = percentile(times_ms, 50), percentile(times_ms, 95), percentile(times_ms, 99)
    print(f"p50={p50:.4f}ms p95={p95:.4f}ms p99={p99:.4f}ms")
    print(f"first call (cold): {cold_times[0]:.4f}ms, mean of calls 1-{WARMUP}: "
          f"{np.mean(cold_times[:WARMUP]):.4f}ms, mean of calls after warm-up: "
          f"{np.mean(cold_times[WARMUP:]):.4f}ms")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    with open(f"{RESULTS_DIR}/latency_samples.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["call_index", "latency_ms"])
        for i, t in enumerate(times_ms):
            writer.writerow([i, t])

    with open(f"{RESULTS_DIR}/latency_cold_start.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["call_index", "latency_ms"])
        for i, t in enumerate(cold_times):
            writer.writerow([i, t])

    with open(f"{RESULTS_DIR}/latency_percentiles.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["p50_ms", "p95_ms", "p99_ms"])
        writer.writerow([p50, p95, p99])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(times_ms, bins=30)
    for p, val in [("p50", p50), ("p95", p95), ("p99", p99)]:
        axes[0].axvline(val, linestyle="--", label=f"{p}={val:.3f}ms")
    axes[0].set_xlabel("latency (ms)")
    axes[0].set_ylabel("count")
    axes[0].set_title(f"Single-sample latency ({REPETITIONS} calls, warm-up discarded)")
    axes[0].legend()

    axes[1].plot(range(len(cold_times)), cold_times, marker="o")
    axes[1].axvline(WARMUP - 0.5, color="red", linestyle="--", label="warm-up cutoff")
    axes[1].set_xlabel("call index (no warm-up discarded)")
    axes[1].set_ylabel("latency (ms)")
    axes[1].set_title("Cold-start effect")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/latency_histogram.png", dpi=150)
