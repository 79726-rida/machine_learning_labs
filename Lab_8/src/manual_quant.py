import csv
import os

import numpy as np
import torch

from common import RESULTS_DIR
from models import BaselineCNN

BITS = [8, 4, 2]
LAYER_NAME = "classifier.1.weight"  # Linear(1152, 768), the biggest weight matrix


def quantize_tensor(W, bits, per_channel):
    """Symmetric quantization, zero-point 0. Per-tensor: one scale for all of W.
    Per-channel: one scale per output row (dim 0), broadcast back."""
    qmax = 2 ** (bits - 1) - 1  # 127 for 8-bit, 7 for 4-bit, 1 for 2-bit

    if per_channel:
        max_abs = W.abs().amax(dim=tuple(range(1, W.dim())), keepdim=True)
    else:
        max_abs = W.abs().max()

    scale = max_abs.clamp(min=1e-12) / qmax
    W_int = torch.clamp(torch.round(W / scale), -qmax, qmax)
    W_dequant = W_int * scale
    return W_int, W_dequant, scale


def mse(a, b):
    return torch.mean((a - b) ** 2).item()


if __name__ == "__main__":
    model = BaselineCNN()
    model.load_state_dict(torch.load("../Lab_7/results/baseline.pt", map_location="cpu"))
    W = dict(model.named_parameters())[LAYER_NAME].detach()

    rows = []
    for bits in BITS:
        for per_channel in (False, True):
            _, W_dequant, scale = quantize_tensor(W, bits, per_channel)
            rows.append({
                "layer": LAYER_NAME,
                "bits": bits,
                "scaling": "per_channel" if per_channel else "per_tensor",
                "mse": mse(W, W_dequant),
            })
            print(rows[-1])

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(f"{RESULTS_DIR}/manual_quant_error.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["layer", "bits", "scaling", "mse"])
        writer.writeheader()
        writer.writerows(rows)
