"""Task 7: PyTorch vs ONNX Runtime, same protocol, statistically honest comparison."""
import csv
import os

import numpy as np
import onnxruntime as ort
import torch

from common import RESULTS_DIR, REPETITIONS, SEED, WARMUP, load_baseline, time_calls
from data import get_dataloaders

ONNX_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "Lab_8", "results", "baseline.onnx")


def summarize(times_ms):
    arr = np.array(times_ms)
    return {
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std()),
    }


if __name__ == "__main__":
    torch.manual_seed(SEED)
    model = load_baseline()
    _, _, test_loader = get_dataloaders(seed=SEED)
    sample, _ = next(iter(test_loader))
    sample = sample[:1]

    def pt_call():
        with torch.no_grad():
            model(sample)

    pt_times_ms = [t * 1000 for t in time_calls(pt_call, warmup=WARMUP, repetitions=REPETITIONS)]

    session = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    sample_np = sample.numpy()

    def ort_call():
        session.run(None, {input_name: sample_np})

    ort_times_ms = [t * 1000 for t in time_calls(ort_call, warmup=WARMUP, repetitions=REPETITIONS)]

    pt_stats = summarize(pt_times_ms)
    ort_stats = summarize(ort_times_ms)
    diff = pt_stats["mean_ms"] - ort_stats["mean_ms"]
    # pooled run-to-run variation: combined standard deviation of both runtimes
    pooled_std = float(np.sqrt((np.array(pt_times_ms).std() ** 2 + np.array(ort_times_ms).std() ** 2) / 2))
    exceeds_noise = abs(diff) > pooled_std

    print("pytorch:", pt_stats)
    print("onnxruntime:", ort_stats)
    print(f"mean diff (pytorch - onnx): {diff:.4f} ms, pooled std (run-to-run noise): {pooled_std:.4f} ms")
    print(f"difference exceeds run-to-run variation: {exceeds_noise}")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(f"{RESULTS_DIR}/pytorch_vs_onnx.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["runtime", "p50_ms", "p95_ms", "mean_ms", "std_ms"])
        writer.writerow(["pytorch", pt_stats["p50_ms"], pt_stats["p95_ms"], pt_stats["mean_ms"], pt_stats["std_ms"]])
        writer.writerow(["onnxruntime", ort_stats["p50_ms"], ort_stats["p95_ms"], ort_stats["mean_ms"], ort_stats["std_ms"]])
        writer.writerow([])
        writer.writerow(["mean_diff_ms", "pooled_std_ms", "exceeds_run_to_run_variation"])
        writer.writerow([diff, pooled_std, exceeds_noise])
