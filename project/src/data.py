import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

MEAN, STD = (0.2860,), (0.3530,)


def get_dataloaders(data_dir="../../data", batch_size=128, num_workers=0, seed=42):
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    train_full = datasets.FashionMNIST(data_dir, train=True, download=True, transform=transform)
    test_set = datasets.FashionMNIST(data_dir, train=False, download=True, transform=transform)

    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(train_full, [55000, 5000], generator=generator)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader
