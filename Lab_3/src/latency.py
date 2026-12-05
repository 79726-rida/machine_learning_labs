import statistics
import time

import torch


@torch.no_grad()
def measure_latency(model, batch_size, num_runs, warmup=10, device="cpu"):
    model = model.to(device).eval()
    x = torch.randn(batch_size, 1, 28, 28, device=device)

    for _ in range(warmup):
        model(x)

    times = []
    for _ in range(num_runs):
        start = time.perf_counter()
        model(x)
        times.append(time.perf_counter() - start)

    return statistics.median(times)


def measure_all(model, device="cpu"):
    return {
        "latency_batch1_s": measure_latency(model, batch_size=1, num_runs=100, device=device),
        "latency_batch128_s": measure_latency(model, batch_size=128, num_runs=20, device=device),
    }
