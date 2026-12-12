import csv
import os

import numpy as np
import scipy.sparse
import torch

from data import get_dataloaders
from models import BaselineCNN
from common import RESULTS_DIR, median_single_sample_latency
from train_baseline import SEED, set_seed

SPARSITY_LEVELS = [0, 0.25, 0.5, 0.75, 0.9, 0.95]


def consolidate_pruned_state_dict(raw_state_dict):
    # fine-tuning with the prune mask fixed keeps "weight_orig"/"weight_mask" instead of "weight"
    orig_keys = {k[: -len("_orig")] for k in raw_state_dict if k.endswith("_orig")}
    state_dict = dict(raw_state_dict)
    for key in orig_keys:
        state_dict[key] = state_dict.pop(f"{key}_orig") * state_dict.pop(f"{key}_mask")
    return state_dict


def sparse_size_bytes(state_dict, tmp_path):
    total = 0
    for name, tensor in state_dict.items():
        if "weight" not in name or tensor.dim() < 2:
            continue
        mat = tensor.detach().cpu().numpy().reshape(tensor.shape[0], -1)
        sparse_mat = scipy.sparse.csr_matrix(mat)
        scipy.sparse.save_npz(tmp_path, sparse_mat)
        total += os.path.getsize(tmp_path + ".npz")
        os.remove(tmp_path + ".npz")
    return total


if __name__ == "__main__":
    set_seed(SEED)
    device = "cpu"  # CPU dense-kernel latency is the point of this comparison
    _, _, test_loader = get_dataloaders(seed=SEED)
    sample, _ = next(iter(test_loader))
    sample = sample[:1]

    rows = []
    for amount in SPARSITY_LEVELS:
        ckpt_path = f"{RESULTS_DIR}/pruned_models/global_{amount}.pt"
        model = BaselineCNN().to(device)
        raw_state_dict = torch.load(ckpt_path, map_location=device)
        clean_state_dict = consolidate_pruned_state_dict(raw_state_dict)
        model.load_state_dict(clean_state_dict)

        dense_tmp_path = f"{RESULTS_DIR}/_tmp_dense.pt"
        torch.save(clean_state_dict, dense_tmp_path)
        dense_bytes = os.path.getsize(dense_tmp_path)
        os.remove(dense_tmp_path)
        sparse_bytes = sparse_size_bytes(clean_state_dict, f"{RESULTS_DIR}/_tmp_sparse")
        latency_ms = median_single_sample_latency(model, sample, device) * 1000

        rows.append({
            "sparsity": amount,
            "dense_size_bytes": dense_bytes,
            "sparse_size_bytes": sparse_bytes,
            "latency_ms": round(latency_ms, 4),
        })
        print(rows[-1])

    with open(f"{RESULTS_DIR}/latency_size.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sparsity", "dense_size_bytes", "sparse_size_bytes", "latency_ms"])
        writer.writeheader()
        writer.writerows(rows)
