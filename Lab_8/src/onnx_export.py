import csv
import time

import numpy as np
import onnxruntime as ort
import torch

from data import get_dataloaders
from models import BaselineCNN
from common import RESULTS_DIR

ONNX_PATH = f"{RESULTS_DIR}/baseline.onnx"
TOLERANCE = 1e-4
N_LATENCY_RUNS = 100

if __name__ == "__main__":
    _, _, test_loader = get_dataloaders(seed=42)
    batch, _ = next(iter(test_loader))

    model = BaselineCNN()
    model.load_state_dict(torch.load("../Lab_7/results/baseline.pt", map_location="cpu"))
    model.eval()

    torch.onnx.export(
        model, batch[:1], ONNX_PATH,
        input_names=["input"], output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=13,
    )

    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])

    with torch.no_grad():
        torch_out = model(batch).numpy()
    onnx_out = session.run(["output"], {"input": batch.numpy()})[0]

    max_abs_diff = float(np.abs(torch_out - onnx_out).max())
    matches = max_abs_diff < TOLERANCE

    sample = batch[:1].numpy()
    session.run(["output"], {"input": sample})  # warm-up
    times = []
    for _ in range(N_LATENCY_RUNS):
        t0 = time.perf_counter()
        session.run(["output"], {"input": sample})
        t1 = time.perf_counter()
        times.append(t1 - t0)
    times.sort()
    latency_ms = times[len(times) // 2] * 1000

    row = {
        "max_abs_diff": max_abs_diff,
        "tolerance": TOLERANCE,
        "matches": matches,
        "onnxruntime_latency_ms": round(latency_ms, 4),
    }
    print(row)

    with open(f"{RESULTS_DIR}/onnx_validation.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["max_abs_diff", "tolerance", "matches", "onnxruntime_latency_ms"])
        writer.writeheader()
        writer.writerow(row)
