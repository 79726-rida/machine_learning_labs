import csv
import os

import torch
import torch.nn as nn
import torch.optim as optim

from data import get_dataloaders
from models import build_models

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
EPOCHS = 5
LR = 1e-3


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


def train_model(model, train_loader, val_loader, device, epochs=EPOCHS, lr=LR):
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history = []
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
        history.append({"epoch": epoch, "train_loss": running_loss / n_batches, "val_acc": val_acc})
        print(f"  epoch {epoch}: train_loss={running_loss / n_batches:.4f} val_acc={val_acc:.4f}")

    return history


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    torch.manual_seed(42)
    train_loader, val_loader, test_loader = get_dataloaders()
    models = build_models()

    all_history = []
    test_accuracies = []
    for name, model in models.items():
        print(f"training {name}")
        history = train_model(model, train_loader, val_loader, device)
        for h in history:
            all_history.append({"model": name, **h})

        test_acc = evaluate(model, test_loader, device)
        test_accuracies.append({"model": name, "test_accuracy": test_acc})
        print(f"{name}: test_accuracy={test_acc:.4f}")

        torch.save(model.state_dict(), os.path.join(RESULTS_DIR, f"model_{name}.pt"))

    with open(os.path.join(RESULTS_DIR, "training_curves.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "epoch", "train_loss", "val_acc"])
        writer.writeheader()
        writer.writerows(all_history)

    with open(os.path.join(RESULTS_DIR, "test_accuracy.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "test_accuracy"])
        writer.writeheader()
        writer.writerows(test_accuracies)

    return test_accuracies


if __name__ == "__main__":
    run()
