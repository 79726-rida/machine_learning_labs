import csv
import random

import numpy as np
import torch

from data import get_dataloaders
from models import BaselineCNN, count_parameters
from common import RESULTS_DIR, evaluate, train, median_single_sample_latency, dense_state_dict_size_bytes

SEED = 42
EPOCHS = 12


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


if __name__ == "__main__":
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, val_loader, test_loader = get_dataloaders(seed=SEED)
    model = BaselineCNN()
    model = train(model, train_loader, val_loader, device, EPOCHS, log_prefix="baseline: ")

    test_acc = evaluate(model, test_loader, device)
    n_params = count_parameters(model)

    ckpt_path = f"{RESULTS_DIR}/baseline.pt"
    size_bytes = dense_state_dict_size_bytes(model, ckpt_path)

    sample, _ = next(iter(test_loader))
    sample = sample[:1]
    latency_s = median_single_sample_latency(model, sample, device)

    print(f"test_acc={test_acc:.4f} params={n_params} size_bytes={size_bytes} "
          f"latency_ms={latency_s * 1000:.3f}")

    with open(f"{RESULTS_DIR}/baseline_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "test_acc", "params", "size_bytes", "latency_ms"])
        writer.writerow(["baseline", round(test_acc, 4), n_params, size_bytes, round(latency_s * 1000, 4)])
