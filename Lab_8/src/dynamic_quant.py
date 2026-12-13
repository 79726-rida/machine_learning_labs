import csv
import os

import torch
import torch.nn as nn
import torch.ao.quantization as tq

from data import get_dataloaders
from models import BaselineCNN
from common import RESULTS_DIR, evaluate, dense_state_dict_size_bytes, median_single_sample_latency

BACKEND = "qnnpack"  # fbgemm for Intel/AMD, qnnpack for Apple Silicon (this machine is arm64)

if __name__ == "__main__":
    torch.backends.quantized.engine = BACKEND

    _, _, test_loader = get_dataloaders(seed=42)
    sample, _ = next(iter(test_loader))
    sample = sample[:1]

    model = BaselineCNN()
    model.load_state_dict(torch.load("../Lab_7/results/baseline.pt", map_location="cpu"))
    model.eval()

    quant_model = tq.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)

    test_acc = evaluate(quant_model, test_loader, "cpu")
    size_bytes = dense_state_dict_size_bytes(quant_model, f"{RESULTS_DIR}/_tmp_dynamic_quant.pt")
    os.remove(f"{RESULTS_DIR}/_tmp_dynamic_quant.pt")
    latency_ms = median_single_sample_latency(quant_model, sample, "cpu") * 1000

    row = {
        "backend": BACKEND,
        "test_acc": round(test_acc, 4),
        "size_bytes": size_bytes,
        "latency_ms": round(latency_ms, 4),
    }
    print(row)

    with open(f"{RESULTS_DIR}/dynamic_quant.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["backend", "test_acc", "size_bytes", "latency_ms"])
        writer.writeheader()
        writer.writerow(row)
