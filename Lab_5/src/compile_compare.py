"""Task 6: inspect a PyTorch model's computation graph, compare eager vs
compiled/traced execution after warm-up, and measure the cost of
operating on a non-contiguous tensor view.
"""

import time

import numpy as np
import torch
import torch.nn as nn
import torch.fx


class SmallNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(64, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


def dump_autograd_graph(path):
    torch.manual_seed(0)
    model = SmallNet()
    x = torch.randn(4, 64, requires_grad=True)
    out = model(x).sum()

    lines = [f"output requires_grad={out.requires_grad}, grad_fn={out.grad_fn}"]

    def walk(fn, depth=0, seen=None):
        if seen is None:
            seen = set()
        if fn is None or id(fn) in seen or depth > 12:
            return
        seen.add(id(fn))
        lines.append("  " * depth + repr(fn))
        for next_fn, _ in getattr(fn, "next_functions", []):
            walk(next_fn, depth + 1, seen)

    walk(out.grad_fn)

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    return lines


def dump_fx_graph(path):
    model = SmallNet()
    traced = torch.fx.symbolic_trace(model)
    with open(path, "w") as f:
        f.write(str(traced.graph) + "\n")
        f.write("\n--- readable code ---\n")
        f.write(traced.code)


def time_forward(model, x, n_iters, warmup):
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        times = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            model(x)
            times.append(time.perf_counter() - t0)
    return times


def eager_vs_compiled(batch_size=256, n_iters=50, warmup=10):
    torch.manual_seed(0)
    model = SmallNet().eval()
    x = torch.randn(batch_size, 64)

    eager_times = time_forward(model, x, n_iters, warmup)

    backend_used = "torch.compile"
    try:
        compiled_model = torch.compile(model)
        compiled_times = time_forward(compiled_model, x, n_iters, warmup)
    except Exception as exc:  # pragma: no cover - environment dependent
        backend_used = f"torch.jit.trace (torch.compile failed: {exc!r})"
        traced_model = torch.jit.trace(model, x)
        compiled_times = time_forward(traced_model, x, n_iters, warmup)

    return backend_used, eager_times, compiled_times


def contiguity_cost(n=2048, n_iters=30, warmup=5):
    torch.manual_seed(0)
    base = torch.randn(n, n)
    contig = base
    noncontig = base.t()

    info = {
        "contig_is_contiguous": contig.is_contiguous(),
        "noncontig_is_contiguous": noncontig.is_contiguous(),
        "contig_shape": tuple(contig.shape),
        "noncontig_shape": tuple(noncontig.shape),
        "contig_stride": tuple(contig.stride()),
        "noncontig_stride": tuple(noncontig.stride()),
        "dtype": str(contig.dtype),
    }

    for _ in range(warmup):
        contig.sum(dim=1)
        noncontig.sum(dim=1)

    contig_times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        contig.sum(dim=1)
        contig_times.append(time.perf_counter() - t0)

    noncontig_times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        noncontig.sum(dim=1)
        noncontig_times.append(time.perf_counter() - t0)

    return info, contig_times, noncontig_times


def main():
    dump_autograd_graph("results/torch_autograd_graph.txt")
    dump_fx_graph("results/torch_fx_graph.txt")

    backend_used, eager_times, compiled_times = eager_vs_compiled()
    median_eager = float(np.median(eager_times))
    median_compiled = float(np.median(compiled_times))

    info, contig_times, noncontig_times = contiguity_cost()
    median_contig = float(np.median(contig_times))
    median_noncontig = float(np.median(noncontig_times))

    lines = []
    lines.append("=== Eager vs compiled/traced (SmallNet forward, batch=256) ===")
    lines.append(f"backend used for 'compiled' path: {backend_used}")
    lines.append(f"median eager time (s)    = {median_eager:.6e}")
    lines.append(f"median compiled time (s) = {median_compiled:.6e}")
    lines.append(f"speedup (eager / compiled) = {median_eager / median_compiled:.2f}x")
    lines.append("")
    lines.append("=== Tensor shape / dtype / contiguity ===")
    for k, v in info.items():
        lines.append(f"{k}: {v}")
    lines.append("")
    lines.append(f"median time, sum(dim=1) on contiguous tensor     = {median_contig:.6e} s")
    lines.append(f"median time, sum(dim=1) on non-contiguous tensor = {median_noncontig:.6e} s")
    lines.append(f"non-contiguous / contiguous ratio = {median_noncontig / median_contig:.2f}x")

    report = "\n".join(lines)
    print(report)
    with open("results/compile_and_contiguity.txt", "w") as f:
        f.write(report + "\n")

    with open("results/compile_timing.csv", "w") as f:
        f.write("run,eager_seconds,compiled_seconds\n")
        for i, (a, b) in enumerate(zip(eager_times, compiled_times)):
            f.write(f"{i},{a:.8f},{b:.8f}\n")

    with open("results/contiguity_timing.csv", "w") as f:
        f.write("run,contiguous_seconds,noncontiguous_seconds\n")
        for i, (a, b) in enumerate(zip(contig_times, noncontig_times)):
            f.write(f"{i},{a:.8f},{b:.8f}\n")


if __name__ == "__main__":
    main()
