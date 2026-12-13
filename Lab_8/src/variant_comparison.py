import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.ao.quantization as tq

from data import get_dataloaders
from models import BaselineCNN, StudentCNN
from common import RESULTS_DIR, evaluate, dense_state_dict_size_bytes, median_single_sample_latency

BACKEND = "qnnpack"


def consolidate_pruned_state_dict(raw_state_dict):
    # fine-tuning with the prune mask fixed keeps "weight_orig"/"weight_mask" instead of "weight"
    orig_keys = {k[: -len("_orig")] for k in raw_state_dict if k.endswith("_orig")}
    state_dict = dict(raw_state_dict)
    for key in orig_keys:
        state_dict[key] = state_dict.pop(f"{key}_orig") * state_dict.pop(f"{key}_mask")
    return state_dict


def measure(model, test_loader, sample, tmp_name):
    model.eval()
    test_acc = evaluate(model, test_loader, "cpu")
    size_bytes = dense_state_dict_size_bytes(model, f"{RESULTS_DIR}/{tmp_name}")
    os.remove(f"{RESULTS_DIR}/{tmp_name}")
    latency_ms = median_single_sample_latency(model, sample, "cpu") * 1000
    return round(test_acc, 4), size_bytes, round(latency_ms, 4)


if __name__ == "__main__":
    torch.backends.quantized.engine = BACKEND
    _, _, test_loader = get_dataloaders(seed=42)
    sample, _ = next(iter(test_loader))
    sample = sample[:1]

    rows = []

    # baseline
    baseline = BaselineCNN()
    baseline.load_state_dict(torch.load("../Lab_7/results/baseline.pt", map_location="cpu"))
    acc, size_b, lat = measure(baseline, test_loader, sample, "_tmp_baseline.pt")
    rows.append({"variant": "baseline", "test_acc": acc, "size_bytes": size_b, "latency_ms": lat})

    # pruned (global magnitude, 75% sparsity, fine-tuned - best accuracy/sparsity point from Lab 7)
    pruned = BaselineCNN()
    raw = torch.load("../Lab_7/results/pruned_models/global_0.75.pt", map_location="cpu")
    pruned.load_state_dict(consolidate_pruned_state_dict(raw))
    acc, size_b, lat = measure(pruned, test_loader, sample, "_tmp_pruned.pt")
    rows.append({"variant": "pruned", "test_acc": acc, "size_bytes": size_b, "latency_ms": lat})

    # distilled student
    distilled = StudentCNN()
    distilled.load_state_dict(torch.load("../Lab_7/results/student_distilled.pt", map_location="cpu"))
    acc, size_b, lat = measure(distilled, test_loader, sample, "_tmp_distilled.pt")
    rows.append({"variant": "distilled", "test_acc": acc, "size_bytes": size_b, "latency_ms": lat})

    # dynamic quant (of baseline)
    dynamic_quant = tq.quantize_dynamic(baseline, {nn.Linear}, dtype=torch.qint8)
    acc, size_b, lat = measure(dynamic_quant, test_loader, sample, "_tmp_dynamic.pt")
    rows.append({"variant": "dynamic_quant", "test_acc": acc, "size_bytes": size_b, "latency_ms": lat})

    # static quant (of baseline) - reuse the already-measured task 3 result directly
    with open(f"{RESULTS_DIR}/static_quant.csv") as f:
        static_row = next(csv.DictReader(f))
    rows.append({"variant": "static_quant", "test_acc": float(static_row["test_acc"]),
                 "size_bytes": int(static_row["size_bytes"]), "latency_ms": float(static_row["latency_ms"])})

    # pruned + quant (dynamic quant applied to the pruned checkpoint)
    pruned_quant = tq.quantize_dynamic(pruned, {nn.Linear}, dtype=torch.qint8)
    acc, size_b, lat = measure(pruned_quant, test_loader, sample, "_tmp_pruned_quant.pt")
    rows.append({"variant": "pruned+quant", "test_acc": acc, "size_bytes": size_b, "latency_ms": lat})

    # distilled + quant (dynamic quant applied to the distilled student)
    distilled_quant = tq.quantize_dynamic(distilled, {nn.Linear}, dtype=torch.qint8)
    acc, size_b, lat = measure(distilled_quant, test_loader, sample, "_tmp_distilled_quant.pt")
    rows.append({"variant": "distilled+quant", "test_acc": acc, "size_bytes": size_b, "latency_ms": lat})

    for r in rows:
        print(r)

    with open(f"{RESULTS_DIR}/variant_comparison.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["variant", "test_acc", "size_bytes", "latency_ms"])
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for r in rows:
        axes[0].scatter(r["latency_ms"], r["test_acc"])
        axes[0].annotate(r["variant"], (r["latency_ms"], r["test_acc"]), fontsize=8)
        axes[1].scatter(r["size_bytes"] / 1024, r["test_acc"])
        axes[1].annotate(r["variant"], (r["size_bytes"] / 1024, r["test_acc"]), fontsize=8)
    axes[0].set_xlabel("latency (ms)")
    axes[0].set_ylabel("test accuracy")
    axes[0].set_title("Accuracy vs latency")
    axes[1].set_xlabel("size (KB)")
    axes[1].set_ylabel("test accuracy")
    axes[1].set_title("Accuracy vs size")
    fig.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/variant_comparison.png", dpi=150)
