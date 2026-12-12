import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import get_dataloaders
from models import build_model
from pipeline import build_optimizer, evaluate, set_seed, train_one_epoch
from run_training import load_config

EPOCHS = 5


def run(cfg, batch_size, accum_steps):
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

    history = []
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, accum_steps=accum_steps)
        val_acc = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
    return history


if __name__ == "__main__":
    cfg = load_config("config.yaml")

    print("baseline: batch_size=256, accum_steps=1")
    baseline = run(cfg, batch_size=256, accum_steps=1)

    print("accumulation: batch_size=64, accum_steps=4 (effective batch 256)")
    accumulated = run(cfg, batch_size=64, accum_steps=4)

    rows = []
    for h in baseline:
        rows.append({"config": "batch_256", **h})
    for h in accumulated:
        rows.append({"config": "batch_64_accum_4", **h})

    with open("results/grad_accum_check.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config", "epoch", "train_loss", "val_acc"])
        writer.writeheader()
        writer.writerows(rows)

    final_diff = abs(baseline[-1]["val_acc"] - accumulated[-1]["val_acc"])
    print(f"final val_acc: batch_256={baseline[-1]['val_acc']:.4f} "
          f"batch_64_accum_4={accumulated[-1]['val_acc']:.4f} diff={final_diff:.4f}")

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([h["epoch"] for h in baseline], [h["val_acc"] for h in baseline], marker="o", label="batch_256")
    ax.plot([h["epoch"] for h in accumulated], [h["val_acc"] for h in accumulated], marker="s",
            label="batch_64_accum_4")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val_acc")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/grad_accum_check.png", dpi=150)
