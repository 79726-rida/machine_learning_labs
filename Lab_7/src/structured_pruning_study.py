import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data import get_dataloaders
from models import BaselineCNN
from common import RESULTS_DIR, evaluate, train
from pruning import apply_structured_prune, compute_sparsity, load_baseline_copy
from train_baseline import SEED, set_seed

FILTER_FRACTIONS = [0.10, 0.25, 0.50]
FINE_TUNE_EPOCHS = 3
FINE_TUNE_LR = 1e-4


if __name__ == "__main__":
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, test_loader = get_dataloaders(seed=SEED)
    baseline_ckpt = f"{RESULTS_DIR}/baseline.pt"

    rows = []

    model = load_baseline_copy(baseline_ckpt, BaselineCNN).to(device)
    test_acc = evaluate(model, test_loader, device)
    rows.append({"filter_fraction": 0.0, "actual_sparsity": 0.0, "test_acc": round(test_acc, 4)})
    print(rows[-1])

    for frac in FILTER_FRACTIONS:
        model = load_baseline_copy(baseline_ckpt, BaselineCNN).to(device)
        apply_structured_prune(model, frac)
        train(model, train_loader, val_loader, device, FINE_TUNE_EPOCHS, lr=FINE_TUNE_LR,
              log_prefix=f"structured frac={frac}: ")

        actual_sparsity = compute_sparsity(model)
        test_acc = evaluate(model, test_loader, device)
        rows.append({"filter_fraction": frac, "actual_sparsity": round(actual_sparsity, 4),
                     "test_acc": round(test_acc, 4)})
        print(rows[-1])

    with open(f"{RESULTS_DIR}/structured_pruning.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["filter_fraction", "actual_sparsity", "test_acc"])
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot([r["filter_fraction"] for r in rows], [r["test_acc"] for r in rows], marker="o")
    ax.set_xlabel("filter removal fraction")
    ax.set_ylabel("test accuracy")
    ax.set_title("Structured pruning (L2 filter removal): accuracy vs sparsity")
    fig.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/structured_pruning.png", dpi=150)
