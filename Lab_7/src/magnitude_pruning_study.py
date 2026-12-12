import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from data import get_dataloaders
from models import BaselineCNN
from common import RESULTS_DIR, evaluate, train
from pruning import apply_global_magnitude_prune, apply_layerwise_magnitude_prune, \
    compute_sparsity, load_baseline_copy
from train_baseline import SEED, set_seed

SPARSITY_TARGETS = [0, 0.25, 0.5, 0.75, 0.9, 0.95]
FINE_TUNE_EPOCHS = 3
FINE_TUNE_LR = 1e-4

METHODS = {
    "global": apply_global_magnitude_prune,
    "layerwise": apply_layerwise_magnitude_prune,
}


def run_one(baseline_ckpt, device, train_loader, val_loader, test_loader, method_name, prune_fn, amount):
    model = load_baseline_copy(baseline_ckpt, BaselineCNN).to(device)

    if amount > 0:
        prune_fn(model, amount)
        train(model, train_loader, val_loader, device, FINE_TUNE_EPOCHS, lr=FINE_TUNE_LR,
              log_prefix=f"{method_name} sparsity={amount}: ")

    actual_sparsity = compute_sparsity(model)
    test_acc = evaluate(model, test_loader, device)

    ckpt_dir = f"{RESULTS_DIR}/pruned_models"
    os.makedirs(ckpt_dir, exist_ok=True)
    torch.save(model.state_dict(), f"{ckpt_dir}/{method_name}_{amount}.pt")

    return actual_sparsity, test_acc


if __name__ == "__main__":
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader, test_loader = get_dataloaders(seed=SEED)
    baseline_ckpt = f"{RESULTS_DIR}/baseline.pt"

    rows = []
    for method_name, prune_fn in METHODS.items():
        for target in SPARSITY_TARGETS:
            actual_sparsity, test_acc = run_one(
                baseline_ckpt, device, train_loader, val_loader, test_loader, method_name, prune_fn, target
            )
            rows.append({"method": method_name, "sparsity_target": target,
                         "actual_sparsity": round(actual_sparsity, 4), "test_acc": round(test_acc, 4)})
            print(rows[-1])

    with open(f"{RESULTS_DIR}/magnitude_pruning.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "sparsity_target", "actual_sparsity", "test_acc"])
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 5))
    for method_name in METHODS:
        sub = [r for r in rows if r["method"] == method_name]
        ax.plot([r["sparsity_target"] for r in sub], [r["test_acc"] for r in sub], marker="o", label=method_name)
    ax.set_xlabel("sparsity target")
    ax.set_ylabel("test accuracy")
    ax.set_title("Magnitude pruning: accuracy vs sparsity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/magnitude_pruning.png", dpi=150)
