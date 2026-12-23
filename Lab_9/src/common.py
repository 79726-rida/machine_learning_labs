import os
import time

import torch

from models import BaselineCNN

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
BASELINE_CKPT = os.path.join(os.path.dirname(__file__), "..", "..", "Lab_7", "results", "baseline.pt")

WARMUP = 10
REPETITIONS = 100
SEED = 42


def load_baseline():
    model = BaselineCNN()
    model.load_state_dict(torch.load(BASELINE_CKPT, map_location="cpu"))
    model.eval()
    return model


def time_calls(fn, warmup=WARMUP, repetitions=REPETITIONS):
    """Return a list of wall-clock seconds for `repetitions` calls to `fn()`,
    after `warmup` untimed calls."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repetitions):
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        times.append(t1 - t0)
    return times
