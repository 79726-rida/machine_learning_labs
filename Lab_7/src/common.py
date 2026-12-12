import os
import time

import torch

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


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


def train(model, train_loader, val_loader, device, epochs, lr=1e-3, log_prefix=""):
    import torch.nn as nn
    import torch.optim as optim

    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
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
        print(f"{log_prefix}epoch {epoch}/{epochs}: train_loss={running_loss / n_batches:.4f} val_acc={val_acc:.4f}")

    return model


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


def dense_state_dict_size_bytes(model, path):
    torch.save(model.state_dict(), path)
    return os.path.getsize(path)
