"""
Accuracy evaluation for models on CIFAR-10 test set.

Compares accuracy before and after pruning.
"""

import sys
from pathlib import Path

# Add project root for standalone script execution
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn as nn

from src.load_model import get_resnet18_cifar10, load_model, PRETRAINED_PATH, PRUNED_PATH
from src.prune import get_model_sparsity, count_parameters, count_nonzero_parameters
from src.utils import get_cifar10_dataloaders

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_accuracy(model: nn.Module, test_loader, device: torch.device = None) -> float:
    """
    Compute top-1 accuracy on the test set.

    Always uses model.eval() and torch.no_grad() for correct evaluation.

    Args:
        model: Model to evaluate.
        test_loader: Test DataLoader.
        device: Device to run on.

    Returns:
        Accuracy as a float in [0, 1].
    """
    device = device or DEVICE
    model = model.to(device)
    model.eval()  # Critical: disable dropout, batchnorm training mode

    correct = 0
    total = 0

    with torch.no_grad():  # Disable gradient computation for evaluation
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    return correct / total if total > 0 else 0.0


def evaluate_and_compare() -> dict:
    """
    Evaluate baseline (unpruned) and pruned models, compare accuracy and size.

    Always uses model.eval() and torch.no_grad() for correct evaluation.

    Returns:
        Dictionary with accuracy_before, accuracy_after, sparsity_before,
        sparsity_after, params_before, params_after, size_reduction.
    """
    _, _, test_loader = get_cifar10_dataloaders()

    results = {}

    # Baseline (unpruned) model - CIFAR-10 fine-tuned
    if PRETRAINED_PATH.exists():
        model_before = load_model(PRETRAINED_PATH, device=DEVICE)
        model_before.eval()
        results["accuracy_before"] = evaluate_accuracy(model_before, test_loader, DEVICE)
        results["sparsity_before"] = get_model_sparsity(model_before)
        results["params_before"] = count_parameters(model_before)
    else:
        model_before = get_resnet18_cifar10(pretrained=True)
        model_before = model_before.to(DEVICE)
        model_before.eval()
        results["accuracy_before"] = evaluate_accuracy(model_before, test_loader, DEVICE)
        results["sparsity_before"] = get_model_sparsity(model_before)
        results["params_before"] = count_parameters(model_before)

    # Pruned model
    if PRUNED_PATH.exists():
        model_after = load_model(PRUNED_PATH, device=DEVICE)
        model_after.eval()
        results["accuracy_after"] = evaluate_accuracy(model_after, test_loader, DEVICE)
        results["sparsity_after"] = get_model_sparsity(model_after)
        results["params_after"] = count_parameters(model_after)
        results["nonzero_params_after"] = count_nonzero_parameters(model_after)
    else:
        results["accuracy_after"] = None
        results["sparsity_after"] = None
        results["params_after"] = None
        results["nonzero_params_after"] = None

    # Size reduction (based on non-zero params for sparse models)
    if results.get("params_after") and results.get("params_before"):
        nonzero = results.get("nonzero_params_after", results["params_after"])
        results["size_reduction"] = 1 - (nonzero / results["params_before"])
    else:
        results["size_reduction"] = None

    return results


def print_results(results: dict) -> None:
    """Print evaluation results clearly: accuracy, sparsity, params, size reduction."""
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60)
    print("\nBaseline (Before Pruning):")
    print(f"  Accuracy:           {results['accuracy_before']:.2%}")
    print(f"  Sparsity:           {results['sparsity_before']:.2%}")
    print(f"  Total parameters:   {results['params_before']:,}")

    if results.get("accuracy_after") is not None:
        print("\nPruned (After Pruning):")
        print(f"  Accuracy:           {results['accuracy_after']:.2%}")
        print(f"  Sparsity:           {results['sparsity_after']:.2%}")
        print(f"  Total parameters:   {results['params_after']:,}")
        if results.get("nonzero_params_after"):
            print(f"  Non-zero parameters: {results['nonzero_params_after']:,}")
        if results.get("size_reduction") is not None:
            print(f"  Size reduction:      {results['size_reduction']:.2%}")

    print("=" * 60 + "\n")


if __name__ == "__main__":
    results = evaluate_and_compare()
    print_results(results)
