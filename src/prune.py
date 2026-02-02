"""
Magnitude-based global unstructured pruning using torch.nn.utils.prune.

Implements:
- Global unstructured pruning (prune smallest magnitude weights across the model)
- Sparsity calculation (get_model_sparsity)
- Pruning of Conv2d and Linear layers
"""

import sys
from pathlib import Path
from typing import List, Tuple

import torch
import torch.nn as nn
from torch.nn.utils import prune

# Add project root for standalone script execution
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.load_model import get_resnet18_cifar10, load_model, save_model, PRETRAINED_PATH, PRUNED_PATH

# Layers to prune: Conv2d and Linear (excluding batchnorm, etc.)
PRUNABLE_LAYER_TYPES = (nn.Conv2d, nn.Linear)


def get_prunable_modules(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """
    Collect all prunable (Conv2d, Linear) modules from the model.

    Returns:
        List of (name, module) tuples for layers that can be pruned.
    """
    prunable = []
    for name, module in model.named_modules():
        if isinstance(module, PRUNABLE_LAYER_TYPES):
            prunable.append((name, module))
    return prunable


def get_model_sparsity(model: nn.Module) -> float:
    """
    Compute the fraction of zero parameters in the model (sparsity).

    Sparsity = (number of zero parameters) / (total parameters)
    Handles both pruned modules (with 'weight_orig' and 'weight_mask') and
    regular modules (with 'weight').

    Args:
        model: PyTorch model.

    Returns:
        Sparsity as a float in [0, 1]. 0 = no zeros, 1 = all zeros.
    """
    zero_count = 0
    total_count = 0

    for name, module in model.named_modules():
        if isinstance(module, PRUNABLE_LAYER_TYPES):
            # Pruned modules have weight_orig and weight_mask
            if hasattr(module, "weight_orig") and hasattr(module, "weight_mask"):
                weight = module.weight_orig * module.weight_mask
            elif hasattr(module, "weight") and module.weight is not None:
                weight = module.weight.data
            else:
                continue

            zero_count += (weight == 0).sum().item()
            total_count += weight.numel()

    if total_count == 0:
        return 0.0

    return zero_count / total_count


def remove_existing_pruning_masks(model: nn.Module) -> nn.Module:
    """
    Remove any existing pruning reparametrization before applying new pruning.

    Prevents double-pruning and ensures clean state. Uses prune.remove().
    """
    for name, module in model.named_modules():
        if isinstance(module, PRUNABLE_LAYER_TYPES):
            try:
                prune.remove(module, "weight")
            except ValueError:
                pass  # Layer was not pruned
    return model


def apply_global_unstructured_pruning(
    model: nn.Module,
    amount: float,
    pruning_method: str = "L1Unstructured",
    exclude_fc: bool = False,
) -> nn.Module:
    """
    Apply magnitude-based global unstructured pruning to the model.

    Prunes the smallest magnitude weights globally across Conv2d and Linear
    layers. Removes existing masks before applying new pruning.

    Args:
        model: PyTorch model to prune.
        amount: Fraction of parameters to prune (0 to 1). E.g., 0.3 = 30% pruned.
        pruning_method: Pruning method. "L1Unstructured" uses L1 norm (magnitude).
        exclude_fc: If True, exclude final FC layer (task-specific, often preserved).

    Returns:
        Pruned model (modifies in-place, also returns for convenience).
    """
    # Remove existing pruning masks before applying new ones
    model = remove_existing_pruning_masks(model)

    # Collect parameters to prune (optionally exclude final FC)
    parameters_to_prune = []
    for name, module in model.named_modules():
        if isinstance(module, PRUNABLE_LAYER_TYPES) and hasattr(module, "weight"):
            if exclude_fc and name == "fc":
                continue  # Preserve task-specific FC layer
            parameters_to_prune.append((module, "weight"))

    if not parameters_to_prune:
        raise ValueError("No prunable layers found in model")

    # Global unstructured L1 magnitude pruning
    prune.global_unstructured(
        parameters_to_prune,
        pruning_method=getattr(prune, pruning_method),
        amount=amount,
    )

    return model


def make_pruning_permanent(model: nn.Module) -> nn.Module:
    """
    Remove pruning reparametrization and make pruned weights permanent.

    Replaces weight_orig and weight_mask with the actual pruned weight tensor.
    Call this before saving the model to disk.

    Args:
        model: Pruned model.

    Returns:
        Model with permanent pruning (in-place).
    """
    for name, module in model.named_modules():
        if isinstance(module, PRUNABLE_LAYER_TYPES):
            try:
                prune.remove(module, "weight")
            except ValueError:
                # Layer was not pruned
                pass
    return model


def prune_model(
    model: nn.Module,
    amount: float,
    make_permanent: bool = True,
    exclude_fc: bool = False,
) -> nn.Module:
    """
    Apply global unstructured pruning and optionally make it permanent.

    Args:
        model: Model to prune.
        amount: Fraction of weights to prune (0 to 1).
        make_permanent: If True, remove pruning reparametrization after pruning.
        exclude_fc: If True, exclude final FC layer from pruning.

    Returns:
        Pruned model.
    """
    model = apply_global_unstructured_pruning(model, amount=amount, exclude_fc=exclude_fc)
    if make_permanent:
        model = make_pruning_permanent(model)
    return model


def count_parameters(model: nn.Module) -> int:
    """Return total number of parameters in the model."""
    return sum(p.numel() for p in model.parameters())


def count_nonzero_parameters(model: nn.Module) -> int:
    """Return number of non-zero parameters (for pruned models)."""
    total = 0
    for name, module in model.named_modules():
        if isinstance(module, PRUNABLE_LAYER_TYPES):
            if hasattr(module, "weight_orig") and hasattr(module, "weight_mask"):
                weight = module.weight_orig * module.weight_mask
            elif hasattr(module, "weight") and module.weight is not None:
                weight = module.weight.data
            else:
                continue
            total += (weight != 0).sum().item()
    return total


if __name__ == "__main__":
    # Demo: load model, prune, report sparsity
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if PRETRAINED_PATH.exists():
        model = load_model(PRETRAINED_PATH, device=device)
    else:
        model = get_resnet18_cifar10(pretrained=True)
        model = model.to(device)

    print("Before pruning:")
    print(f"  Sparsity: {get_model_sparsity(model):.4f}")
    print(f"  Total params: {count_parameters(model):,}")

    # Prune 30%
    model = prune_model(model, amount=0.3, make_permanent=True)
    print("\nAfter 30% pruning:")
    print(f"  Sparsity: {get_model_sparsity(model):.4f}")
    print(f"  Non-zero params: {count_nonzero_parameters(model):,}")

    # Save pruned model
    PRUNED_PATH.parent.mkdir(parents=True, exist_ok=True)
    save_model(model, PRUNED_PATH)
    print(f"\nPruned model saved to {PRUNED_PATH}")
