import csv
import os

import matplotlib.pyplot as plt

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def load_csv(name):
    with open(os.path.join(RESULTS_DIR, name)) as f:
        return list(csv.DictReader(f))


def run():
    cost_rows = {r["model"]: r for r in load_csv("params_flops.csv")}
    acc_rows = {r["model"]: r for r in load_csv("test_accuracy.csv")}
    names = list(cost_rows.keys())

    params = [float(cost_rows[n]["params"]) for n in names]
    lat_b1_ms = [float(cost_rows[n]["latency_batch1_s"]) * 1000 for n in names]
    acc = [float(acc_rows[n]["test_accuracy"]) for n in names]

    fig, ax = plt.subplots(figsize=(6, 5))
    for n, p, a in zip(names, params, acc):
        ax.scatter(p, a, s=80)
        ax.annotate(n, (p, a), textcoords="offset points", xytext=(6, 6))
    ax.set_xlabel("Parameters")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy vs. parameter count")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "accuracy_vs_params.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    for n, l, a in zip(names, lat_b1_ms, acc):
        ax.scatter(l, a, s=80)
        ax.annotate(n, (l, a), textcoords="offset points", xytext=(6, 6))
    ax.set_xlabel("Batch-1 inference latency (ms)")
    ax.set_ylabel("Test accuracy")
    ax.set_title("Accuracy vs. latency")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "accuracy_vs_latency.png"), dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run()
