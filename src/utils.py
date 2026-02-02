"""
CIFAR-10 dataloader utilities.

Provides train/val/test DataLoaders with proper preprocessing:
- Resize images to 224x224 (ResNet input size)
- ImageNet-compatible normalization for pretrained ResNet
- Deterministic test transforms for reproducible evaluation
"""

from pathlib import Path
from typing import Tuple, Union

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

# ImageNet normalization (required for pretrained ResNet)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# CIFAR-10 is 32x32; ResNet expects 224x224
TARGET_SIZE = 224
BATCH_SIZE = 64
NUM_WORKERS = 4
VAL_RATIO = 0.1  # 10% of training data for validation


def get_cifar10_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    """
    Get train and test transforms for CIFAR-10.

    Train: Resize -> RandomHorizontalFlip -> ColorJitter -> ToTensor -> Normalize.
    No RandomCrop after Resize (invalid: cropping 224 from 224 yields no augmentation).
    Test: Resize -> ToTensor -> Normalize (deterministic for evaluation).

    Returns:
        (train_transform, test_transform)
    """
    train_transform = transforms.Compose([
        transforms.Resize((TARGET_SIZE, TARGET_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    test_transform = transforms.Compose([
        transforms.Resize((TARGET_SIZE, TARGET_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    return train_transform, test_transform


def get_cifar10_dataloaders(
    data_dir: Union[str, Path] = "./data",
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
    val_ratio: float = VAL_RATIO,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Create train, validation, and test DataLoaders for CIFAR-10.

    Args:
        data_dir: Directory to store/load CIFAR-10 data.
        batch_size: Batch size for all loaders.
        num_workers: Number of worker processes for data loading.
        val_ratio: Fraction of training data to use for validation.
        seed: Random seed for reproducibility.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    data_dir = Path(data_dir)
    train_transform, test_transform = get_cifar10_transforms()

    # Download CIFAR-10 if needed
    full_train = datasets.CIFAR10(
        root=str(data_dir),
        train=True,
        download=True,
        transform=train_transform,
    )

    test_dataset = datasets.CIFAR10(
        root=str(data_dir),
        train=False,
        download=True,
        transform=test_transform,
    )

    # Split training into train/val
    n_train = len(full_train)
    n_val = int(n_train * val_ratio)
    n_train = n_train - n_val

    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(full_train, [n_train, n_val], generator=generator)

    # CPU-safe: use num_workers=0 when no GPU to avoid multiprocessing issues
    use_cuda = torch.cuda.is_available()
    workers = num_workers

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=workers,
        pin_memory=use_cuda,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=use_cuda,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=use_cuda,
    )

    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    train_loader, val_loader, test_loader = get_cifar10_dataloaders()
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    batch = next(iter(train_loader))
    print(f"Batch shapes: images {batch[0].shape}, labels {batch[1].shape}")
