"""
Fine-tuning logic for pruned and unpruned models.

Correct pipeline (scientifically valid):
1) Load ImageNet-pretrained ResNet18, replace FC for CIFAR-10
2) Baseline fine-tune on CIFAR-10 (before pruning)
3) Save baseline as pretrained_resnet18.pth
4) Apply pruning
5) Fine-tune pruned model
6) Save as pruned_resnet18.pth

Uses Adam optimizer, CrossEntropyLoss. CPU-safe.
"""

import sys
from pathlib import Path

# Add project root for standalone script execution
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch
import torch.nn as nn
from torch.optim import Adam

from src.load_model import get_resnet18_cifar10, load_model, save_model, PRETRAINED_PATH, PRUNED_PATH
from src.prune import apply_global_unstructured_pruning, get_model_sparsity, make_pruning_permanent
from src.utils import get_cifar10_dataloaders

# Training hyperparameters
LEARNING_RATE = 1e-3
# Baseline: 10-20 epochs for CIFAR-10 adaptation (scientifically valid accuracy)
BASELINE_EPOCHS = 15
# After pruning: 5-10 epochs for recovery
PRUNE_EPOCHS = 7
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_epoch(
    model: nn.Module,
    train_loader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    """
    Train for one epoch.

    Returns:
        Average loss over the epoch.
    """
    model.train()
    total_loss = 0.0
    num_batches = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches if num_batches > 0 else 0.0
def freeze_pruned_weights(model):
    # Prevent pruned (zero) weights from being updated during fine-tuning
    for module in model.modules():
        if hasattr(module, "weight") and module.weight is not None:
            mask = (module.weight != 0).float()
            module.weight.register_hook(lambda grad, m=mask: grad * m)



@torch.no_grad()
def evaluate_accuracy(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return 100.0 * correct / total



def fine_tune(
    model: nn.Module,
    train_loader,
    val_loader,
    num_epochs: int = PRUNE_EPOCHS,
    lr: float = LEARNING_RATE,
    device: torch.device = None,
    phase_name: str = "Fine-tuning",
) -> nn.Module:
    """
    Fine-tune the model on CIFAR-10 using Adam and CrossEntropyLoss.

    Args:
        model: Model to fine-tune.
        train_loader: Training DataLoader.
        val_loader: Validation DataLoader.
        num_epochs: Number of training epochs.
        lr: Learning rate for Adam.
        device: Device to train on.
        phase_name: Label for progress output.

    Returns:
        Fine-tuned model.
    """
    device = device or DEVICE
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        val_acc = evaluate_accuracy(model, val_loader, device)
        print(
            f"  {phase_name} Epoch {epoch + 1}/{num_epochs} "
            f"- Train Loss: {train_loss:.4f}, Val Acc: {val_acc:.2f}%",
            flush=True,
        )

    return model


def create_and_save_baseline(baseline_epochs: int = BASELINE_EPOCHS) -> nn.Module:
    """
    Create CIFAR-10 baseline: ImageNet ResNet18 + FC replacement + fine-tune on CIFAR-10.

    This is step 1-4 of the correct pipeline. Saves to pretrained_resnet18.pth.
    The baseline must be fine-tuned on CIFAR-10 before pruning for valid accuracy.

    Returns:
        Baseline model (CIFAR-10 adapted).
    """
    train_loader, val_loader, _ = get_cifar10_dataloaders()

    print("Creating baseline model (ImageNet ResNet18 + CIFAR-10 FC)...")
    model = get_resnet18_cifar10(pretrained=True)
    model = model.to(DEVICE)

    print(f"Baseline fine-tuning on CIFAR-10 ({baseline_epochs} epochs)...")
    model = fine_tune(
        model, train_loader, val_loader,
        num_epochs=baseline_epochs,
        device=DEVICE,
        phase_name="Baseline",
    )

    save_model(model, PRETRAINED_PATH)
    print(f"Baseline saved to {PRETRAINED_PATH}")
    return model


def train_pretrained_then_prune(
    prune_amount: float = 0.3,
    baseline_epochs: int = BASELINE_EPOCHS,
    prune_epochs: int = PRUNE_EPOCHS,
    fine_tune_after_prune: bool = True,
) -> nn.Module:
    """
    Full pipeline (correct order):
    1) Load or create CIFAR-10 baseline (fine-tuned on CIFAR-10)
    2) Apply global L1 unstructured pruning
    3) Fine-tune pruned model
    4) Save pruned model

    Args:
        prune_amount: Fraction of weights to prune (0 to 1).
        baseline_epochs: Epochs for baseline fine-tuning (if creating).
        prune_epochs: Epochs for fine-tuning after pruning.
        fine_tune_after_prune: Whether to fine-tune after pruning.

    Returns:
        Final pruned (and fine-tuned) model.
    """
    train_loader, val_loader, _ = get_cifar10_dataloaders()

    # Step 1-4: Load or create CIFAR-10 baseline (must be fine-tuned for valid accuracy)
    if False and PRETRAINED_PATH.exists():  # force fresh baseline
        print(f"Loading CIFAR-10 baseline from {PRETRAINED_PATH}")
        model = load_model(PRETRAINED_PATH, device=DEVICE)
    else:
        model = create_and_save_baseline(baseline_epochs=baseline_epochs)

    # Step 5: Prune (exclude FC for better accuracy - task-specific layer)
    print(f"Applying {prune_amount:.0%} global L1 unstructured pruning...")
    model = apply_global_unstructured_pruning(model, amount=prune_amount, exclude_fc=True)
    model = make_pruning_permanent(model)
    freeze_pruned_weights(model)
    print(f"  Pruned to {get_model_sparsity(model):.2%} sparsity")

    # Step 6: Fine-tune pruned model
    if fine_tune_after_prune:
        print(f"Fine-tuning pruned model ({prune_epochs} epochs)...")
        model = fine_tune(
            model, train_loader, val_loader,
            num_epochs=prune_epochs,
            device=DEVICE,
            phase_name="Post-prune",
        )

    # Step 7: Save pruned model
    save_model(model, PRUNED_PATH)
    print(f"Pruned model saved to {PRUNED_PATH}")
    return model


if __name__ == "__main__":
    print("Neural Network Pruning Tool - Full pipeline")
    print("=" * 50)
    model = train_pretrained_then_prune(
        prune_amount=0.3,
        baseline_epochs=BASELINE_EPOCHS,
        prune_epochs=PRUNE_EPOCHS,
        fine_tune_after_prune=True,
    )
    print("=" * 50)
    print("Done.")
