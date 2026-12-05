import csv
import os

import torch
from thop import profile
from torchinfo import summary

import flops
from latency import measure_all
from models import build_models

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def run():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    models = build_models()
    dummy = torch.randn(1, 1, 28, 28)

    rows = []
    summaries_txt = []
    for name, model in models.items():
        model.eval()

        info = summary(model, input_data=dummy, verbose=0)
        summaries_txt.append(f"=== {name} ===\n{info}\n")
        params_torchinfo = info.total_params

        macs, params_thop = profile(model, inputs=(dummy,), verbose=False)
        flops_thop = macs * 2

        flops_hand, _ = flops.HAND_FLOPS[name]()

        lat = measure_all(model)

        rows.append(
            {
                "model": name,
                "params": count_params(model),
                "params_torchinfo": params_torchinfo,
                "flops_hand": flops_hand,
                "flops_thop": flops_thop,
                "gap_pct": 100.0 * (flops_thop - flops_hand) / flops_hand,
                **lat,
            }
        )
        print(f"{name}: params={count_params(model)} hand_flops={flops_hand} thop_flops={flops_thop:.0f}")

    with open(os.path.join(RESULTS_DIR, "params_flops.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open(os.path.join(RESULTS_DIR, "torchinfo_summaries.txt"), "w") as f:
        f.write("\n".join(summaries_txt))

    with open(os.path.join(RESULTS_DIR, "single_layer_flops.csv"), "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer", "hand_flops"])
        for name, val in flops.SINGLE_LAYER_EXAMPLES.items():
            writer.writerow([name, val])

    return rows


if __name__ == "__main__":
    run()
