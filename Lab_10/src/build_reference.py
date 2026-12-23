"""Builds the training reference distribution drift is checked against:
per-image mean pixel intensity (normalized), over a fixed sample of
training images."""
import csv
import os

from torchvision import datasets, transforms

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")
MEAN, STD = (0.2860,), (0.3530,)
N_REFERENCE = 1000

if __name__ == "__main__":
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    dataset = datasets.FashionMNIST("../data", train=True, download=True, transform=transform)

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(f"{RESULTS_DIR}/drift_reference.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mean_intensity"])
        for i in range(N_REFERENCE):
            img, _ = dataset[i]
            writer.writerow([img.mean().item()])

    print(f"wrote {N_REFERENCE} reference values to results/drift_reference.csv")
