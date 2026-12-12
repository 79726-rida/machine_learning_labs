import csv
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import get_dataloaders
from models import build_model
from pipeline import build_optimizer, set_seed
from run_training import load_config

NUM_WORKERS_LIST = [0, 1, 2, 4, 8]


def time_one_epoch(cfg, num_workers):
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, _, _ = get_dataloaders(
        data_dir=cfg["data"]["dir"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=num_workers,
        seed=cfg["seed"],
    )
    model = build_model(cfg["model"]["name"]).to(device)
    optimizer = build_optimizer(model, cfg["training"])
    criterion = nn.CrossEntropyLoss()

    n_samples = 0
    t0 = time.perf_counter()
    for x, y in train_loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        n_samples += x.size(0)
    elapsed = time.perf_counter() - t0

    return elapsed, n_samples / elapsed


if __name__ == "__main__":
    cfg = load_config("config.yaml")

    rows = []
    for nw in NUM_WORKERS_LIST:
        elapsed, throughput = time_one_epoch(cfg, nw)
        rows.append({"num_workers": nw, "epoch_time_s": round(elapsed, 3),
                     "throughput_samples_s": round(throughput, 1)})
        print(f"num_workers={nw}: epoch_time={elapsed:.2f}s throughput={throughput:.1f} samples/s")

    with open("results/num_workers_throughput.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["num_workers", "epoch_time_s", "throughput_samples_s"])
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r["num_workers"] for r in rows], [r["throughput_samples_s"] for r in rows], marker="o")
    ax.set_xlabel("num_workers")
    ax.set_ylabel("throughput (samples/s)")
    ax.set_title("Data loading throughput vs num_workers")
    fig.tight_layout()
    fig.savefig("results/num_workers_throughput.png", dpi=150)
