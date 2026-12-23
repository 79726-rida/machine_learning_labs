from locust import HttpUser, between, task
from torchvision import datasets, transforms

MEAN, STD = (0.2860,), (0.3530,)
_transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
_dataset = datasets.FashionMNIST("../data", train=False, download=True, transform=_transform)
_sample_pixels = _dataset[0][0].flatten().tolist()


class PredictUser(HttpUser):
    wait_time = between(0.01, 0.05)

    @task
    def predict(self):
        self.client.post("/predict", json={"pixels": _sample_pixels})
