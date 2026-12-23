import os

import torch
import torch.nn as nn

NUM_CLASSES = 10
CKPT_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "Lab_7", "results", "baseline.pt")

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


class BaselineCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 768),
            nn.ReLU(),
            nn.Linear(768, NUM_CLASSES),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


_model = None


def get_model():
    global _model
    if _model is None:
        _model = BaselineCNN()
        _model.load_state_dict(torch.load(CKPT_PATH, map_location="cpu"))
        _model.eval()
    return _model
