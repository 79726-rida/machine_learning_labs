import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_optimizer(model, train_cfg):
    name = train_cfg["optimizer"].lower()
    lr = train_cfg["lr"]
    if name == "adam":
        return optim.Adam(model.parameters(), lr=lr)
    if name == "sgd":
        return optim.SGD(model.parameters(), lr=lr, momentum=train_cfg.get("momentum", 0.9))
    raise ValueError(f"unsupported optimizer: {name}")


def build_scheduler(optimizer, train_cfg):
    name = train_cfg.get("scheduler", "none").lower()
    if name == "none":
        return None
    if name == "steplr":
        return optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)
    if name == "cosineannealinglr":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg["epochs"])
    if name == "reducelronplateau":
        return optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=1)
    raise ValueError(f"unsupported scheduler: {name}")


def train_one_epoch(model, loader, optimizer, criterion, device, accum_steps=1):
    model.train()
    running_loss, n_batches = 0.0, 0
    optimizer.zero_grad()
    for i, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        loss = criterion(model(x), y) / accum_steps
        loss.backward()
        if (i + 1) % accum_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
        running_loss += loss.item() * accum_steps
        n_batches += 1
    return running_loss / n_batches


def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    return correct / total


def save_checkpoint(path, model, optimizer, epoch, scheduler=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    if scheduler is not None:
        state["scheduler_state_dict"] = scheduler.state_dict()
    torch.save(state, path)


def load_checkpoint(path, model, optimizer, scheduler=None, device="cpu"):
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model_state_dict"])
    optimizer.load_state_dict(state["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in state:
        scheduler.load_state_dict(state["scheduler_state_dict"])
    return state["epoch"]


def flatten_config(cfg, prefix=""):
    flat = {}
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            flat.update(flatten_config(v, prefix=f"{key}."))
        else:
            flat[key] = v
    return flat
