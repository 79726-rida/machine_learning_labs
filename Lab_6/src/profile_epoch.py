import csv
import time

import torch
import torch.nn as nn
from torch.profiler import profile, record_function, ProfilerActivity

from data import get_dataloaders
from models import build_model
from pipeline import build_optimizer, set_seed
from run_training import load_config

LABELS = ["data_loading", "forward", "backward", "optimizer_step"]
TRACE_STEPS = 10


def build_run(cfg):
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_loader, _, _ = get_dataloaders(
        data_dir=cfg["data"]["dir"],
        batch_size=cfg["data"]["batch_size"],
        num_workers=cfg["data"]["num_workers"],
        seed=cfg["seed"],
    )
    model = build_model(cfg["model"]["name"]).to(device)
    optimizer = build_optimizer(model, cfg["training"])
    criterion = nn.CrossEntropyLoss()
    return train_loader, model, optimizer, criterion, device


def wall_clock_breakdown(cfg):
    train_loader, model, optimizer, criterion, device = build_run(cfg)

    totals = {label: 0.0 for label in LABELS}
    for x, y in train_loader:
        t0 = time.perf_counter()
        x, y = x.to(device), y.to(device)
        t1 = time.perf_counter()

        out = model(x)
        loss = criterion(out, y)
        t2 = time.perf_counter()

        optimizer.zero_grad()
        loss.backward()
        t3 = time.perf_counter()

        optimizer.step()
        t4 = time.perf_counter()

        totals["data_loading"] += t1 - t0
        totals["forward"] += t2 - t1
        totals["backward"] += t3 - t2
        totals["optimizer_step"] += t4 - t3

    grand_total = sum(totals.values())
    rows = []
    for label in LABELS:
        rows.append({"phase": label, "time_s": round(totals[label], 4),
                     "share": round(totals[label] / grand_total, 4)})
    return rows


def profiler_trace(cfg, n_steps=TRACE_STEPS):
    train_loader, model, optimizer, criterion, device = build_run(cfg)

    activities = [ProfilerActivity.CPU]
    if torch.cuda.is_available():
        activities.append(ProfilerActivity.CUDA)

    with profile(activities=activities, record_shapes=False) as prof:
        data_iter = iter(train_loader)
        for _ in range(n_steps):
            with record_function("data_loading"):
                x, y = next(data_iter)
                x, y = x.to(device), y.to(device)
            with record_function("forward"):
                out = model(x)
                loss = criterion(out, y)
            with record_function("backward"):
                optimizer.zero_grad()
                loss.backward()
            with record_function("optimizer_step"):
                optimizer.step()

    return prof


if __name__ == "__main__":
    cfg = load_config("config.yaml")

    rows = wall_clock_breakdown(cfg)
    for r in rows:
        print(f"{r['phase']:15s}  {r['time_s']:8.4f} s  {r['share'] * 100:5.1f}%")

    with open("results/profile_breakdown.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["phase", "time_s", "share"])
        writer.writeheader()
        writer.writerows(rows)

    prof = profiler_trace(cfg)
    with open("results/profiler_table.txt", "w") as f:
        f.write(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15))
    prof.export_chrome_trace("results/profiler_trace.json")
