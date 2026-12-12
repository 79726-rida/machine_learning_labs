import copy
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from data import get_dataloaders
from models import build_model
from pipeline import build_optimizer, build_scheduler, evaluate, set_seed, train_one_epoch
from run_training import load_config

EPOCHS = 10


def run_training(cfg, train_cfg):
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader, _ = get_dataloaders(
        data_dir=cfg["data"]["dir"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        seed=cfg["seed"],
    )
    model = build_model(cfg["model"]["name"]).to(device)
    optimizer = build_optimizer(model, train_cfg)
    scheduler = build_scheduler(optimizer, train_cfg)
    criterion = nn.CrossEntropyLoss()

    history = []
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_acc = evaluate(model, val_loader, device)
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(train_loss)
            else:
                scheduler.step()
        history.append({"epoch": epoch, "train_loss": train_loss, "val_acc": val_acc})

    return history


def save_and_plot(results, csv_path, png_path, xlabel="epoch", ylabel="val_acc"):
    rows = []
    fig, ax = plt.subplots(figsize=(7, 5))
    for name, history in results.items():
        for h in history:
            rows.append({"config": name, **h})
        ax.plot([h["epoch"] for h in history], [h["val_acc"] for h in history], marker="o", label=name)

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["config", "epoch", "train_loss", "val_acc"])
        writer.writeheader()
        writer.writerows(rows)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    fig.savefig(png_path, dpi=150)


if __name__ == "__main__":
    cfg = load_config("config.yaml")

    scheduler_results = {}
    for sched in ["StepLR", "CosineAnnealingLR", "ReduceLROnPlateau"]:
        train_cfg = copy.deepcopy(cfg["training"])
        train_cfg["optimizer"] = "adam"
        train_cfg["lr"] = 0.001
        train_cfg["scheduler"] = sched
        train_cfg["epochs"] = EPOCHS
        print(f"scheduler={sched}")
        scheduler_results[sched] = run_training(cfg, train_cfg)

    save_and_plot(scheduler_results, "results/lr_schedule_study.csv", "results/lr_schedule_study.png")

    optimizer_results = {}
    for name, opt_cfg in [("SGD+momentum", {"optimizer": "sgd", "lr": 0.01, "momentum": 0.9}),
                          ("Adam", {"optimizer": "adam", "lr": 0.001})]:
        train_cfg = copy.deepcopy(cfg["training"])
        train_cfg.update(opt_cfg)
        train_cfg["scheduler"] = "none"
        train_cfg["epochs"] = EPOCHS
        print(f"optimizer={name}")
        optimizer_results[name] = run_training(cfg, train_cfg)

    save_and_plot(optimizer_results, "results/optimizer_study.csv", "results/optimizer_study.png")
