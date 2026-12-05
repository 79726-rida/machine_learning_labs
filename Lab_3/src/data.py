import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

MEAN, STD = (0.2860,), (0.3530,)
BATCH_SIZE = 128


def get_dataloaders(data_dir="./data", batch_size=BATCH_SIZE, seed=42):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    train_full = datasets.FashionMNIST(data_dir, train=True, download=True, transform=transform)
    test_set = datasets.FashionMNIST(data_dir, train=False, download=True, transform=transform)

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(train_full, [55000, 5000], generator=generator)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader
