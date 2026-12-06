"""Task 5: train a tiny 2 -> 8 -> 1 sigmoid MLP (BCE loss) on make_moons
with the scratch `Value` engine, and an architecturally identical PyTorch
model started from the exact same weights, then compare training speed
(median of 5 full training runs each).
"""

import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import make_moons

from engine import Value
from mlp import MLP, bce_loss

N_SAMPLES = 200
NOISE = 0.2
SEED = 42
EPOCHS = 60
LR = 0.5
N_RUNS = 5


def load_data():
    X, y = make_moons(n_samples=N_SAMPLES, noise=NOISE, random_state=SEED)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, y.astype(np.float64)


def init_weights(rng):
    w1 = rng.normal(0, 0.5, size=(8, 2)).tolist()
    b1 = np.zeros(8).tolist()
    w2 = rng.normal(0, 0.5, size=(1, 8)).tolist()
    b2 = np.zeros(1).tolist()
    return w1, b1, w2, b2


def train_engine(X, y, w1, b1, w2, b2):
    model = MLP(w1, b1, w2, b2)
    params = model.parameters()
    losses = []
    for epoch in range(EPOCHS):
        total_loss = Value(0.0)
        for xi, yi in zip(X, y):
            pred = model(xi.tolist())
            total_loss = total_loss + bce_loss(pred, float(yi))
        mean_loss = total_loss * (1.0 / len(X))
        for p in params:
            p.grad = 0.0
        mean_loss.backward()
        for p in params:
            p.data -= LR * p.grad
        losses.append(mean_loss.data)

    correct = 0
    for xi, yi in zip(X, y):
        pred = model(xi.tolist())
        correct += int((pred.data > 0.5) == bool(yi))
    accuracy = correct / len(X)
    return losses, accuracy


class TorchMLP(nn.Module):
    def __init__(self, w1, b1, w2, b2):
        super().__init__()
        self.fc1 = nn.Linear(2, 8)
        self.fc2 = nn.Linear(8, 1)
        with torch.no_grad():
            self.fc1.weight.copy_(torch.tensor(w1, dtype=torch.float32))
            self.fc1.bias.copy_(torch.tensor(b1, dtype=torch.float32))
            self.fc2.weight.copy_(torch.tensor(w2, dtype=torch.float32))
            self.fc2.bias.copy_(torch.tensor(b2, dtype=torch.float32))

    def forward(self, x):
        x = torch.sigmoid(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x


def train_pytorch(X, y, w1, b1, w2, b2):
    model = TorchMLP(w1, b1, w2, b2)
    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
    loss_fn = nn.BCELoss()
    losses = []
    for epoch in range(EPOCHS):
        pred = model(X_t)
        loss = loss_fn(pred, y_t)
        model.zero_grad()
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p -= LR * p.grad
        losses.append(loss.item())

    with torch.no_grad():
        pred = model(X_t)
        accuracy = ((pred > 0.5).float() == y_t).float().mean().item()
    return losses, accuracy


def main():
    X, y = load_data()
    rng = np.random.default_rng(0)
    w1, b1, w2, b2 = init_weights(rng)

    engine_times = []
    pytorch_times = []
    engine_losses = pytorch_losses = None
    engine_acc = pytorch_acc = None

    for run in range(N_RUNS):
        t0 = time.perf_counter()
        engine_losses, engine_acc = train_engine(X, y, w1, b1, w2, b2)
        t1 = time.perf_counter()
        engine_times.append(t1 - t0)

        t0 = time.perf_counter()
        pytorch_losses, pytorch_acc = train_pytorch(X, y, w1, b1, w2, b2)
        t1 = time.perf_counter()
        pytorch_times.append(t1 - t0)

    median_engine = float(np.median(engine_times))
    median_pytorch = float(np.median(pytorch_times))

    with open("results/moons_timing.csv", "w") as f:
        f.write("run,engine_seconds,pytorch_seconds\n")
        for i in range(N_RUNS):
            f.write(f"{i},{engine_times[i]:.6f},{pytorch_times[i]:.6f}\n")

    summary = []
    summary.append(f"EPOCHS={EPOCHS}, LR={LR}, N_SAMPLES={N_SAMPLES}, N_RUNS={N_RUNS}")
    summary.append(f"engine final loss  = {engine_losses[-1]:.6f}, final train accuracy = {engine_acc:.4f}")
    summary.append(f"pytorch final loss = {pytorch_losses[-1]:.6f}, final train accuracy = {pytorch_acc:.4f}")
    summary.append("")
    summary.append(f"median training time, engine  = {median_engine:.4f} s")
    summary.append(f"median training time, pytorch = {median_pytorch:.4f} s")
    summary.append(f"pytorch speedup over engine    = {median_engine / median_pytorch:.1f}x")
    summary.append("")
    summary.append(f"per-run engine times (s):  {[round(t, 4) for t in engine_times]}")
    summary.append(f"per-run pytorch times (s): {[round(t, 4) for t in pytorch_times]}")

    report = "\n".join(summary)
    print(report)
    with open("results/moons_training_summary.txt", "w") as f:
        f.write(report + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(6, 4))
        plt.plot(engine_losses, label="scratch engine")
        plt.plot(pytorch_losses, label="pytorch", linestyle="--")
        plt.xlabel("epoch")
        plt.ylabel("mean BCE loss")
        plt.title("make_moons training loss: scratch engine vs PyTorch")
        plt.legend()
        plt.tight_layout()
        plt.savefig("results/moons_loss_curve.png", dpi=150)
    except ImportError:
        pass


if __name__ == "__main__":
    main()
