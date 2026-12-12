import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import get_dataloaders
from models import build_model
from pipeline import build_optimizer, evaluate, save_checkpoint, load_checkpoint, set_seed, train_one_epoch
from run_training import load_config

EPOCHS = 5
INTERRUPT_AT = 3
CKPT_PATH = "results/checkpoints/resume_check.pt"


def fresh_setup(cfg, device):
    set_seed(cfg["seed"])
    train_loader, val_loader, _ = get_dataloaders(
        data_dir=cfg["data"]["dir"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        seed=cfg["seed"],
    )
    model = build_model(cfg["model"]["name"]).to(device)
    optimizer = build_optimizer(model, cfg["training"])
    return train_loader, val_loader, model, optimizer


def train_epochs(model, optimizer, train_loader, val_loader, criterion, device, start, end):
    history = []
    for epoch in range(start, end + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_acc = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})
        print(f"  epoch {epoch}: train_loss={train_loss:.4f} val_acc={val_acc:.4f}")
    return history


if __name__ == "__main__":
    cfg = load_config("config.yaml")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    criterion = nn.CrossEntropyLoss()

    print("uninterrupted baseline")
    train_loader, val_loader, model, optimizer = fresh_setup(cfg, device)
    baseline_history = train_epochs(model, optimizer, train_loader, val_loader, criterion, device, 1, EPOCHS)

    print(f"\nphase 1: train epochs 1-{INTERRUPT_AT}, then interrupt")
    train_loader, val_loader, model, optimizer = fresh_setup(cfg, device)
    history = train_epochs(model, optimizer, train_loader, val_loader, criterion, device, 1, INTERRUPT_AT)
    save_checkpoint(CKPT_PATH, model, optimizer, INTERRUPT_AT)

    print("\nsimulating process restart: rebuilding model/optimizer/dataloaders from scratch")
    del model, optimizer, train_loader, val_loader
    train_loader, val_loader, model, optimizer = fresh_setup(cfg, device)
    resumed_epoch = load_checkpoint(CKPT_PATH, model, optimizer, device=device)
    print(f"restored checkpoint at epoch {resumed_epoch}")

    print(f"\nphase 2: resume training epochs {INTERRUPT_AT + 1}-{EPOCHS}")
    history += train_epochs(model, optimizer, train_loader, val_loader, criterion, device, INTERRUPT_AT + 1, EPOCHS)

    rows = []
    for h in baseline_history:
        rows.append({"config": "uninterrupted", **h})
    for h in history:
        rows.append({"config": "interrupted_resumed", **h})

    with open("results/resume_check.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config", "epoch", "train_loss", "val_acc"])
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([h["epoch"] for h in baseline_history], [h["val_acc"] for h in baseline_history],
            marker="o", label="uninterrupted")
    ax.plot([h["epoch"] for h in history], [h["val_acc"] for h in history],
            marker="s", label="interrupted + resumed")
    ax.axvline(INTERRUPT_AT + 0.5, linestyle="--", color="gray", label="interrupt/resume point")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val_acc")
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/resume_check.png", dpi=150)
