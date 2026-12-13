"""Individual project milestone: train the project's baseline model and
record its metrics (same CNN/training recipe as Lab 3/6, standalone here)."""
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from data import get_dataloaders
from model import CNN, count_parameters

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
SEED = 42
EPOCHS = 5
LR = 1e-3


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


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


def median_single_sample_latency(model, sample, device, n_runs=100):
    model.eval()
    sample = sample.to(device)
    with torch.no_grad():
        model(sample)  # warm-up
    times = []
    with torch.no_grad():
        for _ in range(n_runs):
            t0 = time.perf_counter()
            model(sample)
            t1 = time.perf_counter()
            times.append(t1 - t0)
    times.sort()
    return times[len(times) // 2]


if __name__ == "__main__":
    set_seed(SEED)
    device = "cpu"
    train_loader, val_loader, test_loader = get_dataloaders(seed=SEED)

    model = CNN().to(device)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        running_loss, n_batches = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            n_batches += 1
        val_acc = evaluate(model, val_loader, device)
        print(f"epoch {epoch}/{EPOCHS}: train_loss={running_loss / n_batches:.4f} val_acc={val_acc:.4f}")

    test_acc = evaluate(model, test_loader, device)
    params = count_parameters(model)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    ckpt_path = f"{RESULTS_DIR}/baseline.pt"
    torch.save(model.state_dict(), ckpt_path)
    size_bytes = os.path.getsize(ckpt_path)

    sample, _ = next(iter(test_loader))
    latency_ms = median_single_sample_latency(model, sample[:1], device) * 1000

    metrics = {
        "model": "CNN (Lab 3/6 architecture)",
        "dataset": "Fashion-MNIST",
        "test_acc": round(test_acc, 4),
        "params": params,
        "size_bytes": size_bytes,
        "latency_ms": round(latency_ms, 4),
        "epochs": EPOCHS,
        "seed": SEED,
    }
    with open(f"{RESULTS_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print(metrics)
