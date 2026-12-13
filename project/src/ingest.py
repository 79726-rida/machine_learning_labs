"""Ingestion: load Fashion-MNIST exactly as provided, no transforms, no splitting
beyond the dataset's own official train/test partition."""
import os

from torchvision import datasets

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")


def ingest():
    train_set = datasets.FashionMNIST(DATA_DIR, train=True, download=True)
    test_set = datasets.FashionMNIST(DATA_DIR, train=False, download=True)
    print(f"ingested: {len(train_set)} train images, {len(test_set)} test images")
    return train_set, test_set


if __name__ == "__main__":
    ingest()
