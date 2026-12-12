import csv
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import psutil
import torch
import torch.nn as nn

from data import get_dataloaders
from models import build_model
from pipeline import build_optimizer, evaluate, set_seed
from run_training import load_config

BATCH_SIZES = [32, 64, 128, 256, 512]
EPOCHS = 5


def run_one(cfg, batch_size):
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader, _ = get_dataloaders(
        data_dir=cfg["data"]["dir"],
        batch_size=batch_size,
        num_workers=cfg["data"]["num_workers"],
        seed=cfg["seed"],
    )
    model = build_model(cfg["model"]["name"]).to(device)
    optimizer = build_optimizer(model, cfg["training"])
    criterion = nn.CrossEntropyLoss()

    process = psutil.Process()
    baseline_rss = process.memory_info().rss
    peak_rss = baseline_rss

    n_samples = 0
    t0 = time.perf_counter()
    for _ in range(EPOCHS):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            n_samples += x.size(0)
            peak_rss = max(peak_rss, process.memory_info().rss)
    elapsed = time.perf_counter() - t0

    val_acc = evaluate(model, val_loader, device)
    return {
        "batch_size": batch_size,
        "throughput_samples_s": round(n_samples / elapsed, 1),
        "peak_mem_delta_mb": round((peak_rss - baseline_rss) / (1024 ** 2), 2),
        "val_acc_after_5_epochs": round(val_acc, 4),
    }


if __name__ == "__main__":
    cfg = load_config("config.yaml")

    rows = []
    for bs in BATCH_SIZES:
        row = run_one(cfg, bs)
        rows.append(row)
        print(row)

    with open("results/batch_size_study.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot([r["batch_size"] for r in rows], [r["throughput_samples_s"] for r in rows], marker="o")
    ax1.set_xlabel("batch size")
    ax1.set_ylabel("throughput (samples/s)")
    ax2.plot([r["batch_size"] for r in rows], [r["val_acc_after_5_epochs"] for r in rows], marker="o", color="orange")
    ax2.set_xlabel("batch size")
    ax2.set_ylabel("val_acc after 5 epochs")
    fig.tight_layout()
    fig.savefig("results/batch_size_study.png", dpi=150)
