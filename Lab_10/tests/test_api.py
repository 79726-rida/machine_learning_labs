from fastapi.testclient import TestClient
from torchvision import datasets, transforms

from main import app
from preprocessing import NUM_PIXELS

client = TestClient(app)

MEAN, STD = (0.2860,), (0.3530,)


def _sample_pixels(index=0):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    dataset = datasets.FashionMNIST("../data", train=False, download=True, transform=transform)
    img, label = dataset[index]
    return img.flatten().tolist(), label


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_predict_valid_input_matches_label():
    pixels, label = _sample_pixels(0)
    response = client.post("/predict", json={"pixels": pixels})
    assert response.status_code == 200
    body = response.json()
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-3
    assert body["predicted_class"] == label


def test_predict_wrong_length_returns_400():
    response = client.post("/predict", json={"pixels": [0.0] * 5})
    assert response.status_code == 400
    assert "error" in response.json()


def test_predict_out_of_range_returns_400():
    response = client.post("/predict", json={"pixels": [50.0] * NUM_PIXELS})
    assert response.status_code == 400
    assert "error" in response.json()


def test_predict_missing_field_returns_422():
    response = client.post("/predict", json={})
    assert response.status_code == 422
