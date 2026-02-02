"""
Generate accuracy vs sparsity plot using matplotlib.

Runs pruning at multiple sparsity levels, evaluates accuracy,
and plots the trade-off curve.
"""

import sys
from pathlib import Path

# Add project root for standalone script execution
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import matplotlib.pyplot as plt
import torch

from src.load_model import get_resnet18_cifar10, load_model, PRETRAINED_PATH
from src.prune import apply_global_unstructured_pruning, get_model_sparsity, make_pruning_permanent
from src.evaluate import evaluate_accuracy
from src.utils import get_cifar10_dataloaders

# Output path for the plot
PLOTS_DIR = Path(__file__).resolve().parent.parent / "plots"
OUTPUT_PATH = PLOTS_DIR / "accuracy_vs_sparsity.png"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Sparsity levels to evaluate: 0%, 10%, 30%, 50% (meaningful trade-off curve)
SPARSITY_LEVELS = [0.0, 0.1, 0.3, 0.5]


def compute_accuracy_vs_sparsity(
    sparsity_levels: list = None,
    use_baseline: bool = True,
) -> tuple:
    """
    Compute accuracy at each sparsity level.

    Uses CIFAR-10 baseline (fine-tuned) model for meaningful accuracy.
    Prints progress during evaluation.

    Args:
        sparsity_levels: List of pruning amounts (0 = no pruning).
        use_baseline: Whether to load CIFAR-10 baseline from disk.

    Returns:
        (sparsities, accuracies) as lists.
    """
    sparsity_levels = sparsity_levels or SPARSITY_LEVELS
    _, _, test_loader = get_cifar10_dataloaders()

    sparsities = []
    accuracies = []

    for i, amount in enumerate(sparsity_levels):
        print(f"  Evaluating sparsity level {i + 1}/{len(sparsity_levels)}: {amount:.0%} pruning...")

        # Load CIFAR-10 baseline (must exist for meaningful accuracy)
        if PRETRAINED_PATH.exists() and use_baseline:
            model = load_model(PRETRAINED_PATH, device=DEVICE)
        else:
            model = get_resnet18_cifar10(pretrained=True)
            model = model.to(DEVICE)

        if amount > 0:
            model = apply_global_unstructured_pruning(model, amount=amount, exclude_fc=True)
            model = make_pruning_permanent(model)

        sparsity = get_model_sparsity(model)
        accuracy = evaluate_accuracy(model, test_loader, DEVICE)

        sparsities.append(sparsity)
        accuracies.append(accuracy)
        print(f"    Sparsity {sparsity:.2%} -> Accuracy {accuracy:.2%}")

    return sparsities, accuracies


def plot_accuracy_vs_sparsity(
    sparsities: list,
    accuracies: list,
    output_path: Path = OUTPUT_PATH,
) -> None:
    """
    Create and save accuracy vs sparsity plot.

    Args:
        sparsities: List of sparsity values.
        accuracies: List of accuracy values.
        output_path: Path to save the plot.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 6))
    plt.plot(sparsities, accuracies, "bo-", linewidth=2, markersize=8)
    plt.xlabel("Sparsity (fraction of zero parameters)", fontsize=12)
    plt.ylabel("Test Accuracy", fontsize=12)
    plt.title("Accuracy vs Sparsity - ResNet18 on CIFAR-10", fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xlim(-0.05, 1.05)
    plt.ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to {output_path}")


def generate_plot() -> None:
    """Main entry: compute data and generate Accuracy vs Sparsity plot."""
    print("Computing accuracy at each sparsity level (0%, 10%, 30%, 50%)...")
    sparsities, accuracies = compute_accuracy_vs_sparsity()
    print("\nGenerating Accuracy vs Sparsity plot...")
    plot_accuracy_vs_sparsity(sparsities, accuracies)
    print("Done.")


if __name__ == "__main__":
    generate_plot()
