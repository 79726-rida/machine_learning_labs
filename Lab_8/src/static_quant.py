import csv
import os

import torch
import torch.ao.quantization as tq

from data import get_dataloaders
from models import NUM_CLASSES
from common import RESULTS_DIR, evaluate, dense_state_dict_size_bytes, median_single_sample_latency

BACKEND = "qnnpack"  # fbgemm for Intel/AMD, qnnpack for Apple Silicon (this machine is arm64)
N_CALIBRATION_IMAGES = 500


class QuantizableBaselineCNN(torch.nn.Module):
    """Same architecture/weights as BaselineCNN, with Quant/DeQuant stubs and
    fusable Conv+ReLU pairs so it can go through the static-quantization flow."""

    def __init__(self):
        super().__init__()
        self.quant = tq.QuantStub()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(1, 32, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(64, 128, 3, padding=1),
            torch.nn.ReLU(),
            torch.nn.MaxPool2d(2),
        )
        self.classifier = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(128 * 3 * 3, 768),
            torch.nn.ReLU(),
            torch.nn.Linear(768, NUM_CLASSES),
        )
        self.dequant = tq.DeQuantStub()

    def forward(self, x):
        x = self.quant(x)
        x = self.features(x)
        x = self.classifier(x)
        return self.dequant(x)

    def fuse(self):
        tq.fuse_modules(self, [["features.0", "features.1"],
                                ["features.3", "features.4"],
                                ["features.6", "features.7"],
                                ["classifier.1", "classifier.2"]], inplace=True)


if __name__ == "__main__":
    torch.backends.quantized.engine = BACKEND

    train_loader, _, test_loader = get_dataloaders(seed=42)
    sample, _ = next(iter(test_loader))
    sample = sample[:1]

    model = QuantizableBaselineCNN()
    model.load_state_dict(torch.load("../Lab_7/results/baseline.pt", map_location="cpu"))
    model.eval()
    model.fuse()
    model.qconfig = tq.get_default_qconfig(BACKEND)
    tq.prepare(model, inplace=True)

    # Calibration: 500 random training images, same distribution the model will
    # see at inference time, so the observed activation ranges (and the
    # int8 scale/zero-point derived from them) reflect real inputs rather
    # than an arbitrary or skewed subset - calibrating on e.g. only one class,
    # or on random noise, would pick scales that clip or waste precision on
    # the activation ranges actually seen at test time.
    calib_images = []
    for x, _ in train_loader:
        calib_images.append(x)
        if sum(t.size(0) for t in calib_images) >= N_CALIBRATION_IMAGES:
            break
    calib_batch = torch.cat(calib_images, dim=0)[:N_CALIBRATION_IMAGES]

    with torch.no_grad():
        model(calib_batch)

    tq.convert(model, inplace=True)

    test_acc = evaluate(model, test_loader, "cpu")
    size_bytes = dense_state_dict_size_bytes(model, f"{RESULTS_DIR}/_tmp_static_quant.pt")
    os.remove(f"{RESULTS_DIR}/_tmp_static_quant.pt")
    latency_ms = median_single_sample_latency(model, sample, "cpu") * 1000

    row = {
        "backend": BACKEND,
        "n_calibration_images": N_CALIBRATION_IMAGES,
        "test_acc": round(test_acc, 4),
        "size_bytes": size_bytes,
        "latency_ms": round(latency_ms, 4),
    }
    print(row)

    with open(f"{RESULTS_DIR}/static_quant.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["backend", "n_calibration_images", "test_acc", "size_bytes", "latency_ms"])
        writer.writeheader()
        writer.writerow(row)
