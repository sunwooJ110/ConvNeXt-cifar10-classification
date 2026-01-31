import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_loaders(cfg):
    name = str(cfg["dataset"]).lower()
    data_dir = str(cfg.get("data_dir", "./data"))
    img_size = int(cfg.get("img_size", 224))
    batch_size = int(cfg.get("batch_size", 32))
    num_workers = int(cfg.get("num_workers", 4))

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    test_tf = transforms.Compose(
        [
            transforms.Resize(img_size + 32),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )

    if name == "cifar10":
        train_set = datasets.CIFAR10(root=data_dir, train=True, download=True, transform=train_tf)
        test_set = datasets.CIFAR10(root=data_dir, train=False, download=True, transform=test_tf)
    elif name == "cifar100":
        train_set = datasets.CIFAR100(root=data_dir, train=True, download=True, transform=train_tf)
        test_set = datasets.CIFAR100(root=data_dir, train=False, download=True, transform=test_tf)
    else:
        raise ValueError(f"Unsupported dataset: {name}")

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, test_loader
