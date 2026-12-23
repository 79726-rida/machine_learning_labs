"""Task 6: energy/carbon estimate for one training run and one inference run."""
import csv
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim
from codecarbon import OfflineEmissionsTracker

from common import RESULTS_DIR, SEED
from data import get_dataloaders
from models import BaselineCNN

# Country fixed explicitly (no live IP geolocation lookup) so the run is
# reproducible offline -- Poland, where this course is taken. CodeCarbon
# combines this with a per-country average grid carbon intensity, not this
# machine's actual electricity source.
COUNTRY_ISO_CODE = "POL"

if __name__ == "__main__":
    torch.manual_seed(SEED)
    train_loader, _, test_loader = get_dataloaders(seed=SEED, batch_size=128)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # --- one training run: 1 epoch over the full training set ---
    model = BaselineCNN()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    train_tracker = OfflineEmissionsTracker(
        country_iso_code=COUNTRY_ISO_CODE,
        output_dir=RESULTS_DIR,
        output_file="emissions_training.csv",
        log_level="error",
    )
    train_tracker.start()
    t0 = time.perf_counter()
    model.train()
    for images, labels in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
    train_time = time.perf_counter() - t0
    train_emissions_kg = train_tracker.stop()
    print(f"training: {train_time:.1f}s, {train_emissions_kg * 1000:.4f} g CO2eq")

    # --- one inference run: full test set, single pass, batch 128 ---
    model.eval()
    infer_tracker = OfflineEmissionsTracker(
        country_iso_code=COUNTRY_ISO_CODE,
        output_dir=RESULTS_DIR,
        output_file="emissions_inference.csv",
        log_level="error",
    )
    infer_tracker.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        for images, labels in test_loader:
            model(images)
    infer_time = time.perf_counter() - t0
    infer_emissions_kg = infer_tracker.stop()
    print(f"inference: {infer_time:.1f}s, {infer_emissions_kg * 1000:.4f} g CO2eq")

    with open(f"{RESULTS_DIR}/energy_carbon_summary.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run", "wall_time_s", "emissions_kg_co2eq"])
        writer.writerow(["training_1_epoch", train_time, train_emissions_kg])
        writer.writerow(["inference_full_test_set", infer_time, infer_emissions_kg])
