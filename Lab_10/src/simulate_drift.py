"""Task 6 demo: feed a batch of normal requests, check drift (should not
alert), then feed a batch of shifted ("drifted") requests, check drift
again (should alert). Both batches go through the real predict_and_log
path, so logs/requests.jsonl ends up with real evidence of the alert."""
import csv
import json
import os

from torchvision import datasets, transforms

from drift import check_drift
from main import predict_and_log
from request_log import read_log

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
MEAN, STD = (0.2860,), (0.3530,)
N_BATCH = 200
DRIFT_SHIFT = 1.5  # added to every normalized pixel -- simulates e.g. a brightness/exposure change upstream


def load_reference():
    with open(f"{RESULTS_DIR}/drift_reference.csv") as f:
        reader = csv.DictReader(f)
        return [float(r["mean_intensity"]) for r in reader]


def run_batch(dataset, start, count, shift=0.0):
    for i in range(start, start + count):
        img, _ = dataset[i]
        pixels = [min(max(p + shift, -6.0), 6.0) for p in img.flatten().tolist()]
        predict_and_log(pixels)


if __name__ == "__main__":
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    dataset = datasets.FashionMNIST("../data", train=False, download=True, transform=transform)

    reference = load_reference()

    print("sending normal (non-drifted) batch...")
    run_batch(dataset, start=1000, count=N_BATCH, shift=0.0)
    recent = [r["mean_intensity"] for r in read_log()[-N_BATCH:]]
    normal_result = check_drift(reference, recent)
    print("normal batch drift check:", normal_result)

    print(f"sending drifted batch (pixel shift +{DRIFT_SHIFT})...")
    run_batch(dataset, start=1200, count=N_BATCH, shift=DRIFT_SHIFT)
    recent = [r["mean_intensity"] for r in read_log()[-N_BATCH:]]
    drifted_result = check_drift(reference, recent)
    print("drifted batch drift check:", drifted_result)

    with open(f"{RESULTS_DIR}/drift_check_demo.json", "w") as f:
        json.dump({"normal_batch": normal_result, "drifted_batch": drifted_result}, f, indent=2)
