"""Task 3: throughput vs. batch size."""
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import RESULTS_DIR, REPETITIONS, SEED, WARMUP, load_baseline, time_calls
from data import get_dataloaders

BATCH_SIZES = [1, 2, 4, 8, 16, 32, 64, 128]

if __name__ == "__main__":
    torch.manual_seed(SEED)
    model = load_baseline()
    _, _, test_loader = get_dataloaders(seed=SEED, batch_size=max(BATCH_SIZES))
    full_batch, _ = next(iter(test_loader))

    rows = []
    for bs in BATCH_SIZES:
        batch = full_batch[:bs]

        def call(batch=batch):
            with torch.no_grad():
                model(batch)

        times_s = time_calls(call, warmup=WARMUP, repetitions=REPETITIONS)
        median_s = sorted(times_s)[len(times_s) // 2]
        throughput = bs / median_s
        rows.append({"batch_size": bs, "median_latency_ms": median_s * 1000,
                      "throughput_img_per_s": throughput})
        print(rows[-1])

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(f"{RESULTS_DIR}/throughput_batch.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["batch_size", "median_latency_ms", "throughput_img_per_s"])
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([r["batch_size"] for r in rows], [r["throughput_img_per_s"] for r in rows], marker="o")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("batch size")
    ax.set_ylabel("throughput (images/s)")
    ax.set_title("Throughput vs. batch size")
    ax.set_xticks(BATCH_SIZES)
    ax.set_xticklabels(BATCH_SIZES)
    fig.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/throughput_batch.png", dpi=150)
