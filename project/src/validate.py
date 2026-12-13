"""Schema/range validation for the raw ingested Fashion-MNIST sets. Only
reports violations; never mutates the data."""
import os

import numpy as np

from schema import EXPECTED_TEST_ROWS, EXPECTED_TRAIN_ROWS, IMAGE_SHAPE, LABEL_RANGE, PIXEL_RANGE

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results")


def check_dataset(dataset, name, expected_rows):
    violations = []
    n = len(dataset)
    if n != expected_rows:
        violations.append({"check": "count", "dataset": name,
                            "detail": f"expected {expected_rows} rows, got {n}"})

    images = dataset.data.numpy()
    labels = dataset.targets.numpy()

    if images.shape[1:] != IMAGE_SHAPE:
        violations.append({"check": "shape", "dataset": name,
                            "detail": f"expected {IMAGE_SHAPE}, got {images.shape[1:]}"})

    lo, hi = PIXEL_RANGE
    if images.min() < lo or images.max() > hi:
        violations.append({"check": "pixel_range", "dataset": name,
                            "detail": f"pixel values outside [{lo}, {hi}] "
                                      f"(min={images.min()}, max={images.max()})"})

    llo, lhi = LABEL_RANGE
    if labels.min() < llo or labels.max() > lhi:
        violations.append({"check": "label_range", "dataset": name,
                            "detail": f"labels outside [{llo}, {lhi}] "
                                      f"(min={labels.min()}, max={labels.max()})"})

    n_nan = int(np.isnan(images.astype(np.float64)).sum())
    if n_nan > 0:
        violations.append({"check": "null", "dataset": name, "detail": f"{n_nan} NaN pixel values"})

    return violations, n


def check_no_leakage(train_set, test_set):
    # the official torchvision split is index-disjoint by construction; verify
    # there's no duplicate image (same raw pixels) shared between the two sets
    train_hashes = {hash(img.tobytes()) for img in train_set.data.numpy()}
    test_hashes = {hash(img.tobytes()) for img in test_set.data.numpy()}
    overlap = train_hashes & test_hashes
    if overlap:
        return [{"check": "leakage", "dataset": "train/test",
                  "detail": f"{len(overlap)} identical images appear in both splits"}]
    return []


def run_validation(train_set, test_set):
    violations = []
    v, n_train = check_dataset(train_set, "train", EXPECTED_TRAIN_ROWS)
    violations += v
    v, n_test = check_dataset(test_set, "test", EXPECTED_TEST_ROWS)
    violations += v
    violations += check_no_leakage(train_set, test_set)

    return {
        "n_train": n_train,
        "n_test": n_test,
        "n_violations": len(violations),
        "violations": violations,
    }


def write_report(report):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    lines = [
        "# Validation report\n",
        f"- train images: {report['n_train']}\n",
        f"- test images: {report['n_test']}\n",
        f"- total violations: {report['n_violations']}\n",
        "\n## Violations\n",
    ]
    if not report["violations"]:
        lines.append("None.\n")
    else:
        for v in report["violations"]:
            lines.append(f"- [{v['check']}] {v['dataset']}: {v['detail']}\n")
    with open(os.path.join(RESULTS_DIR, "validation_report.md"), "w") as f:
        f.writelines(lines)


if __name__ == "__main__":
    from ingest import ingest

    train_set, test_set = ingest()
    report = run_validation(train_set, test_set)
    write_report(report)
    print(f"{report['n_violations']} violation(s) logged (see results/validation_report.md)")
