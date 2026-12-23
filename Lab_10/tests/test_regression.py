from fastapi.testclient import TestClient
from torchvision import datasets, transforms

from main import app

client = TestClient(app)

MEAN, STD = (0.2860,), (0.3530,)
N_SAMPLES = 1000
LAB8_BASELINE_ACC = 0.9177
THRESHOLD = 0.99  # deliberately wrong, for the CI failing-run demo


def test_regression_accuracy_on_fixed_1000_images():
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    dataset = datasets.FashionMNIST("../data", train=False, download=True, transform=transform)

    correct = 0
    for i in range(N_SAMPLES):
        img, label = dataset[i]
        pixels = img.flatten().tolist()
        response = client.post("/predict", json={"pixels": pixels})
        assert response.status_code == 200
        if response.json()["predicted_class"] == label:
            correct += 1

    accuracy = correct / N_SAMPLES
    assert accuracy >= THRESHOLD, (
        f"regression failure: accuracy {accuracy:.4f} below threshold {THRESHOLD:.4f} "
        f"(Lab 8 baseline {LAB8_BASELINE_ACC:.4f} minus 0.02)"
    )
