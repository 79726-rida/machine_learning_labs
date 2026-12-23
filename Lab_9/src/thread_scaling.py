"""Task 4: CPU thread-count scaling vs. ideal linear speedup.

Measured at both batch 1 (the protocol's exact workload) and batch 128 --
batch 1 is included for protocol consistency, but a single tiny image is too
small to show thread-parallelism benefit, so batch 128 is added to actually
exercise it (documented deviation from the strict single-sample protocol).
"""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import RESULTS_DIR, REPETITIONS, SEED, WARMUP, load_baseline, time_calls
from data import get_dataloaders

MAX_THREADS = os.cpu_count()
THREAD_COUNTS = sorted(set([1, 2, 4, 8, MAX_THREADS]))
THREAD_COUNTS = [t for t in THREAD_COUNTS if t <= MAX_THREADS]


def sweep(model, batch):
    def call():
        with torch.no_grad():
            model(batch)

    rows = []
    for n in THREAD_COUNTS:
        torch.set_num_threads(n)
        times_s = time_calls(call, warmup=WARMUP, repetitions=REPETITIONS)
        median_s = sorted(times_s)[len(times_s) // 2]
        rows.append({"threads": n, "median_latency_ms": median_s * 1000})
        print(f"batch={batch.shape[0]} threads={n}: {median_s * 1000:.4f} ms")
    return rows


if __name__ == "__main__":
    torch.manual_seed(SEED)
    model = load_baseline()
    _, _, test_loader = get_dataloaders(seed=SEED, batch_size=128)
    full_batch, _ = next(iter(test_loader))

    rows_b1 = sweep(model, full_batch[:1])
    rows_b128 = sweep(model, full_batch[:128])

    os.makedirs(RESULTS_DIR, exist_ok=True)
    for name, rows in [("thread_scaling_batch1", rows_b1), ("thread_scaling_batch128", rows_b128)]:
        base = rows[0]["median_latency_ms"]
        for r in rows:
            r["speedup"] = base / r["median_latency_ms"]
            r["ideal_speedup"] = r["threads"] / rows[0]["threads"]
        with open(f"{RESULTS_DIR}/{name}.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["threads", "median_latency_ms", "speedup", "ideal_speedup"])
            writer.writeheader()
            writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (name, rows) in zip(axes, [("batch=1", rows_b1), ("batch=128", rows_b128)]):
        threads = [r["threads"] for r in rows]
        ax.plot(threads, [r["speedup"] for r in rows], marker="o", label="measured speedup")
        ax.plot(threads, [r["ideal_speedup"] for r in rows], linestyle="--", label="ideal linear")
        ax.set_xlabel("threads")
        ax.set_ylabel("speedup vs. 1 thread")
        ax.set_title(f"Thread scaling ({name})")
        ax.legend()
    fig.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/thread_scaling.png", dpi=150)
