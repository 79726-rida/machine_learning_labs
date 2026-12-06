"""Task 4: verify the engine's gradients against PyTorch autograd and
numerical (central-difference) gradients on ((a*b + c)**2).relu().sum().

`a`, `b`, `c` are each a batch of N independent scalars; summing the
per-element loss over the batch before calling `.backward()` is what
makes gradient accumulation (rather than overwriting) actually observable.
"""

import random

import torch

from engine import Value

random.seed(42)
N = 8
EPS = 1e-6

a_vals = [random.uniform(-2, 2) for _ in range(N)]
b_vals = [random.uniform(-2, 2) for _ in range(N)]
c_vals = [random.uniform(-2, 2) for _ in range(N)]


def forward_engine(a_list, b_list, c_list):
    terms = []
    for a, b, c in zip(a_list, b_list, c_list):
        terms.append(((a * b + c) ** 2).relu())
    total = terms[0]
    for t in terms[1:]:
        total = total + t
    return total


def engine_grads():
    a_nodes = [Value(v) for v in a_vals]
    b_nodes = [Value(v) for v in b_vals]
    c_nodes = [Value(v) for v in c_vals]
    loss = forward_engine(a_nodes, b_nodes, c_nodes)
    loss.backward()
    grads = {
        "a": [n.grad for n in a_nodes],
        "b": [n.grad for n in b_nodes],
        "c": [n.grad for n in c_nodes],
    }
    return loss.data, grads


def pytorch_grads():
    a = torch.tensor(a_vals, dtype=torch.float64, requires_grad=True)
    b = torch.tensor(b_vals, dtype=torch.float64, requires_grad=True)
    c = torch.tensor(c_vals, dtype=torch.float64, requires_grad=True)
    loss = ((a * b + c) ** 2).relu().sum()
    loss.backward()
    grads = {
        "a": a.grad.tolist(),
        "b": b.grad.tolist(),
        "c": c.grad.tolist(),
    }
    return loss.item(), grads


def numerical_grads(eps=1e-5):
    def scalar_forward(a_list, b_list, c_list):
        total = 0.0
        for a, b, c in zip(a_list, b_list, c_list):
            y = (a * b + c) ** 2
            total += max(y, 0.0)
        return total

    grads = {"a": [], "b": [], "c": []}
    for name, values in (("a", a_vals), ("b", b_vals), ("c", c_vals)):
        for i in range(N):
            plus = list(values)
            minus = list(values)
            plus[i] += eps
            minus[i] -= eps
            args = {"a": a_vals, "b": b_vals, "c": c_vals}
            args[name] = plus
            f_plus = scalar_forward(args["a"], args["b"], args["c"])
            args[name] = minus
            f_minus = scalar_forward(args["a"], args["b"], args["c"])
            grads[name].append((f_plus - f_minus) / (2 * eps))
    return grads


def max_abs_diff(grads_a, grads_b):
    worst = 0.0
    for key in grads_a:
        for x, y in zip(grads_a[key], grads_b[key]):
            worst = max(worst, abs(x - y))
    return worst


def main():
    engine_loss, g_engine = engine_grads()
    torch_loss, g_torch = pytorch_grads()
    g_numerical = numerical_grads()

    diff_vs_torch = max_abs_diff(g_engine, g_torch)
    diff_vs_numerical = max_abs_diff(g_engine, g_numerical)

    lines = []
    lines.append(f"N = {N} scalar triples, seed = 42")
    lines.append(f"engine loss  = {engine_loss:.10f}")
    lines.append(f"pytorch loss = {torch_loss:.10f}")
    lines.append(f"loss abs diff (engine vs pytorch) = {abs(engine_loss - torch_loss):.2e}")
    lines.append("")
    lines.append(f"max abs grad diff, engine vs PyTorch autograd   = {diff_vs_torch:.2e}")
    lines.append(f"max abs grad diff, engine vs numerical gradient = {diff_vs_numerical:.2e}")
    lines.append(f"threshold = {EPS:.0e}")
    lines.append(f"PASS vs PyTorch:   {diff_vs_torch < EPS}")
    lines.append(f"PASS vs numerical: {diff_vs_numerical < EPS}")
    lines.append("")
    lines.append("Per-element gradients:")
    header = f"{'i':>2} | {'a':>8} {'b':>8} {'c':>8} | {'engine.a':>10} {'engine.b':>10} {'engine.c':>10} | {'torch.a':>10} {'torch.b':>10} {'torch.c':>10}"
    lines.append(header)
    for i in range(N):
        lines.append(
            f"{i:>2} | {a_vals[i]:>8.4f} {b_vals[i]:>8.4f} {c_vals[i]:>8.4f} | "
            f"{g_engine['a'][i]:>10.6f} {g_engine['b'][i]:>10.6f} {g_engine['c'][i]:>10.6f} | "
            f"{g_torch['a'][i]:>10.6f} {g_torch['b'][i]:>10.6f} {g_torch['c'][i]:>10.6f}"
        )

    report = "\n".join(lines)
    print(report)
    with open("results/gradient_check.txt", "w") as f:
        f.write(report + "\n")


if __name__ == "__main__":
    main()
