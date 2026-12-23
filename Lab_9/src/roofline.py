"""Task 5: roofline-style classification.

CPU peak (Apple M1, base model, this machine):
- Memory bandwidth: LPDDR4X-4266 on a 128-bit (16-byte) bus ->
  4.266e9 transfers/s * 16 bytes = 68.26 GB/s. This is a documented spec
  (memory type + bus width are public), not a measurement.
- Compute: Apple does not publish a CPU FLOP/s figure. A first estimate
  from documented core config alone (4 performance cores, ~3.2 GHz, ~32
  NEON FP32 FLOPs/cycle/core from third-party microarchitecture writeups)
  gives ~410 GFLOP/s -- but the matmul measurements below *exceed* that at
  every size, because torch's CPU matmul on macOS goes through Accelerate's
  BLAS, which offloads to the M1's AMX matrix coprocessor rather than
  plain NEON. AMX throughput isn't officially published either; using a
  commonly cited third-party reverse-engineered estimate (~2 TFLOP/s FP32)
  as the revised peak. Both numbers are estimates with real uncertainty,
  not vendor specs -- the mismatch between the two is itself evidence for
  why CPU "peak FLOP/s" has to be stated with its assumptions on hardware
  that doesn't publish it.
"""
import csv
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from common import RESULTS_DIR, SEED

MATMUL_SIZES = [128, 256, 512, 1024, 2048]
ADD_N = 50_000_000  # 200MB per float32 array -> well past L2/L3, memory-bound by construction
N_REPS = 20

PEAK_MEMORY_BW_GBPS = 68.26
PEAK_COMPUTE_GFLOPS = 2000.0  # AMX-inclusive estimate, see module docstring
PEAK_COMPUTE_GFLOPS_NEON_ONLY = 410.0  # naive estimate, kept for comparison


def time_op(fn, n_reps=N_REPS, warmup=3):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n_reps):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return sorted(times)[len(times) // 2]


if __name__ == "__main__":
    torch.manual_seed(SEED)
    torch.set_num_threads(os.cpu_count())

    matmul_rows = []
    for n in MATMUL_SIZES:
        A = torch.randn(n, n)
        B = torch.randn(n, n)

        def call(A=A, B=B):
            A @ B

        t = time_op(call)
        flops = 2 * n ** 3
        achieved_gflops = flops / t / 1e9
        # naive upper-bound memory traffic estimate (ignores cache reuse): read A, read B, write C
        bytes_moved = 3 * 4 * n ** 2
        intensity = flops / bytes_moved
        ridge = PEAK_COMPUTE_GFLOPS * 1e9 / (PEAK_MEMORY_BW_GBPS * 1e9)
        matmul_rows.append({
            "n": n, "time_s": t, "achieved_gflops": achieved_gflops,
            "pct_of_peak_compute": 100 * achieved_gflops / PEAK_COMPUTE_GFLOPS,
            "arithmetic_intensity_flops_per_byte": intensity,
            "classification": "compute-bound" if intensity > ridge else "memory-bound",
        })
        print(matmul_rows[-1])

    a = torch.randn(ADD_N)
    b = torch.randn(ADD_N)

    def add_call(a=a, b=b):
        a + b

    t_add = time_op(add_call)
    bytes_moved = 3 * 4 * ADD_N  # read a, read b, write c; 4 bytes/float32
    achieved_gbps = bytes_moved / t_add / 1e9
    add_flops = ADD_N  # one add per element
    add_intensity = add_flops / bytes_moved
    ridge = PEAK_COMPUTE_GFLOPS * 1e9 / (PEAK_MEMORY_BW_GBPS * 1e9)
    add_row = {
        "N": ADD_N, "time_s": t_add, "achieved_gbps": achieved_gbps,
        "pct_of_peak_bandwidth": 100 * achieved_gbps / PEAK_MEMORY_BW_GBPS,
        "arithmetic_intensity_flops_per_byte": add_intensity,
        "classification": "compute-bound" if add_intensity > ridge else "memory-bound",
    }
    print(add_row)
    print(f"ridge point (peak_compute/peak_bandwidth) = {ridge:.2f} FLOPs/byte")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(f"{RESULTS_DIR}/roofline_matmul.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["n", "time_s", "achieved_gflops", "pct_of_peak_compute",
                                                "arithmetic_intensity_flops_per_byte", "classification"])
        writer.writeheader()
        writer.writerows(matmul_rows)

    with open(f"{RESULTS_DIR}/roofline_memory.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["N", "time_s", "achieved_gbps", "pct_of_peak_bandwidth",
                                                "arithmetic_intensity_flops_per_byte", "classification"])
        writer.writeheader()
        writer.writerow(add_row)

    with open(f"{RESULTS_DIR}/roofline_peaks.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["peak_compute_gflops", "peak_memory_bw_gbps", "ridge_point_flops_per_byte"])
        writer.writerow([PEAK_COMPUTE_GFLOPS, PEAK_MEMORY_BW_GBPS, ridge])

    fig, ax = plt.subplots(figsize=(7, 5))
    ns = [r["n"] for r in matmul_rows]
    ax.plot(ns, [r["achieved_gflops"] for r in matmul_rows], marker="o", label="matmul (achieved GFLOP/s)")
    ax.axhline(PEAK_COMPUTE_GFLOPS, linestyle="--", color="gray", label=f"peak compute ({PEAK_COMPUTE_GFLOPS:.0f} GFLOP/s, est.)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(ns)
    ax.set_xticklabels(ns)
    ax.set_xlabel("matrix size n")
    ax.set_ylabel("GFLOP/s")
    ax.set_title("Roofline: matmul achieved FLOP/s vs. estimated peak")
    ax.legend()
    fig.tight_layout()
    fig.savefig(f"{RESULTS_DIR}/roofline.png", dpi=150)
