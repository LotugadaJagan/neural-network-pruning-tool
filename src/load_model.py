"""
Load and save pretrained ResNet18 model adapted for CIFAR-10.

This module provides functions to:
- Create a ResNet18 model with ImageNet pretrained weights
- Replace the final FC layer for 10-class CIFAR-10 output
- Save and load model checkpoints
"""

import os
from pathlib import Path
from typing import Optional, Union

# Default model save directory and torch cache
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
os.environ.setdefault("TORCH_HOME", str(MODELS_DIR / "torch_cache"))

import torch
import torch.nn as nn
from torchvision import models

# Number of classes in CIFAR-10
NUM_CLASSES = 10
PRETRAINED_PATH = MODELS_DIR / "pretrained_resnet18.pth"
PRUNED_PATH = MODELS_DIR / "pruned_resnet18.pth"


def get_resnet18_cifar10(pretrained: bool = True) -> nn.Module:
    """
    Create ResNet18 model adapted for CIFAR-10 (10 classes).

    Loads ImageNet pretrained weights and replaces the final fully connected
    layer to output 10 classes instead of 1000.

    Args:
        pretrained: If True, load ImageNet pretrained weights.

    Returns:
        ResNet18 model configured for CIFAR-10 classification.
    """
    # Support both newer (weights=) and older (pretrained=) torchvision APIs
    try:
        from torchvision.models import ResNet18_Weights
        model = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    except (ImportError, AttributeError):
        model = models.resnet18(pretrained=pretrained)

    # Replace final FC layer: ResNet18 uses 512 in_features
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, NUM_CLASSES)

    return model


def save_model(model: nn.Module, path: Union[Path, str], **kwargs) -> None:
    """
    Save model state dict to disk.

    Args:
        model: PyTorch model to save.
        path: File path for the checkpoint.
        **kwargs: Additional items to save in the checkpoint (e.g., epoch, optimizer).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {"model_state_dict": model.state_dict(), **kwargs}
    torch.save(checkpoint, path)
    print(f"Model saved to {path}")


def load_model(
    path: Union[Path, str],
    device: Optional[torch.device] = None,
    pretrained_base: bool = True,
) -> nn.Module:
    """
    Load model from checkpoint.

    Args:
        path: Path to the checkpoint file.
        device: Device to load the model onto. Auto-detected if None.
        pretrained_base: Whether to use pretrained base when creating model (for state dict keys).

    Returns:
        Loaded model.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = get_resnet18_cifar10(pretrained=False)
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    else:
        model.load_state_dict(checkpoint, strict=True)

    model = model.to(device)
    model.eval()
    return model


def ensure_pretrained_model_exists() -> nn.Module:
    """
    Load CIFAR-10 baseline from disk if it exists; otherwise create, fine-tune, save.

    The baseline is ImageNet ResNet18 + FC replacement + CIFAR-10 fine-tuning.
    This must be done before pruning for scientifically valid accuracy.

    Returns:
        ResNet18 model adapted and fine-tuned for CIFAR-10.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if PRETRAINED_PATH.exists():
        print(f"Loading CIFAR-10 baseline from {PRETRAINED_PATH}")
        return load_model(PRETRAINED_PATH, device=device)

    # Create baseline via train pipeline (fine-tune on CIFAR-10 first)
    from src.train import create_and_save_baseline
    return create_and_save_baseline()


if __name__ == "__main__":
    # When run directly: create CIFAR-10 baseline (fine-tuned) and save it
    model = ensure_pretrained_model_exists()
    print(f"Model created. Total parameters: {sum(p.numel() for p in model.parameters()):,}")
