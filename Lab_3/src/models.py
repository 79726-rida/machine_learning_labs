import torch
import torch.nn as nn

NUM_CLASSES = 10
PATCH_SIZE = 7
NUM_PATCHES = 16  # (28 / 7) ** 2
D_MODEL = 64


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, NUM_CLASSES),
        )

    def forward(self, x):
        return self.net(x)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, NUM_CLASSES),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


def to_patches(x, patch_size=PATCH_SIZE):
    # x: (B, 1, 28, 28) -> (B, num_patches, patch_size * patch_size)
    b, c, h, w = x.shape
    x = x.unfold(2, patch_size, patch_size).unfold(3, patch_size, patch_size)
    # (B, C, H/ps, W/ps, ps, ps)
    x = x.contiguous().view(b, c, -1, patch_size * patch_size)
    x = x.permute(0, 2, 1, 3).reshape(b, -1, c * patch_size * patch_size)
    return x


class AttentionNet(nn.Module):
    def __init__(self, d_model=D_MODEL, nhead=4, dim_feedforward=128, num_layers=2):
        super().__init__()
        self.patch_embed = nn.Linear(PATCH_SIZE * PATCH_SIZE, d_model)
        self.pos_embed = nn.Parameter(torch.zeros(1, NUM_PATCHES, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(d_model, NUM_CLASSES)

    def forward(self, x):
        x = to_patches(x)
        x = self.patch_embed(x) + self.pos_embed
        x = self.encoder(x)
        x = x.mean(dim=1)
        return self.classifier(x)


def build_models():
    return {"MLP": MLP(), "CNN": CNN(), "Attention": AttentionNet()}
