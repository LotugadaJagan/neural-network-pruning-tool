"""
Unit tests for pruning functions using pytest.

Verifies:
- Pruning introduces sparsity
- Sparsity is within expected bounds
- get_model_sparsity works correctly
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

# Add project root for imports
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.load_model import get_resnet18_cifar10
from src.prune import (
    apply_global_unstructured_pruning,
    get_model_sparsity,
    get_prunable_modules,
    make_pruning_permanent,
    prune_model,
    count_parameters,
    count_nonzero_parameters,
)


@pytest.fixture
def model():
    """Create a ResNet18 model for CIFAR-10 (no pretrained weights for fast tests)."""
    return get_resnet18_cifar10(pretrained=False)


class TestGetModelSparsity:
    """Tests for get_model_sparsity function."""

    def test_unpruned_model_has_zero_sparsity(self, model):
        """Unpruned model should have ~0% sparsity (no zero weights)."""
        sparsity = get_model_sparsity(model)
        assert sparsity < 1e-5, (
            f"Expected near-zero sparsity for unpruned model, got {sparsity}"
        )

    def test_pruned_model_has_positive_sparsity(self, model):
        """Pruning should introduce sparsity > 0."""
        pruned = prune_model(model, amount=0.3, make_permanent=True)
        sparsity = get_model_sparsity(pruned)
        assert sparsity > 0, f"Expected positive sparsity after pruning, got {sparsity}"

    def test_sparsity_within_bounds(self, model):
        """Sparsity should be in [0, 1]."""
        for amount in [0.1, 0.3, 0.5, 0.7]:
            fresh_model = get_resnet18_cifar10(pretrained=False)
            pruned = prune_model(fresh_model, amount=amount, make_permanent=True)
            sparsity = get_model_sparsity(pruned)
            assert 0 <= sparsity <= 1, f"Sparsity {sparsity} out of bounds for amount={amount}"

    def test_sparsity_increases_with_pruning_amount(self, model):
        """Higher pruning amount should yield higher sparsity."""
        sparsities = []
        for amount in [0.2, 0.4, 0.6]:
            fresh_model = get_resnet18_cifar10(pretrained=False)
            pruned = prune_model(fresh_model, amount=amount, make_permanent=True)
            sparsities.append(get_model_sparsity(pruned))

        assert sparsities[0] < sparsities[1] < sparsities[2], (
            f"Sparsity should increase with amount: got {sparsities}"
        )


class TestPruningIntroducesSparsity:
    """Verify pruning introduces sparsity."""

    def test_30_percent_pruning_achieves_approx_sparsity(self, model):
        """30% pruning should achieve approximately 30% sparsity (within tolerance)."""
        pruned = prune_model(model, amount=0.3, make_permanent=True)
        sparsity = get_model_sparsity(pruned)
        # Global pruning targets the specified amount; allow 5% tolerance
        assert 0.25 <= sparsity <= 0.35, (
            f"Expected ~30% sparsity for amount=0.3, got {sparsity:.2%}"
        )

    def test_nonzero_params_decrease_after_pruning(self, model):
        """Number of non-zero parameters should decrease after pruning."""
        nonzero_before = count_nonzero_parameters(model)
        pruned = prune_model(model, amount=0.5, make_permanent=True)
        nonzero_after = count_nonzero_parameters(pruned)
        assert nonzero_after < nonzero_before, (
            f"Non-zero params should decrease: before={nonzero_before}, after={nonzero_after}"
        )


class TestPrunableModules:
    """Tests for prunable module detection."""

    def test_resnet18_has_prunable_layers(self, model):
        """ResNet18 should have Conv2d and Linear layers to prune."""
        prunable = get_prunable_modules(model)
        assert len(prunable) > 0, "ResNet18 should have prunable layers"
        # ResNet18 has many conv layers and 1 fc
        conv_count = sum(1 for _, m in prunable if isinstance(m, nn.Conv2d))
        linear_count = sum(1 for _, m in prunable if isinstance(m, nn.Linear))
        assert conv_count > 0 and linear_count > 0, "Should have both Conv2d and Linear layers"


class TestMakePermanent:
    """Tests for make_pruning_permanent."""

    def test_permanent_pruning_removes_reparam(self, model):
        """After make_permanent, model should not have weight_orig/weight_mask."""
        apply_global_unstructured_pruning(model, amount=0.2)
        # Before permanent: has weight_orig and weight_mask
        first_conv = next(m for _, m in model.named_modules() if isinstance(m, nn.Conv2d))
        assert hasattr(first_conv, "weight_orig") or hasattr(first_conv, "weight_mask")

        make_pruning_permanent(model)
        # After permanent: weight_orig and weight_mask removed
        first_conv = next(m for _, m in model.named_modules() if isinstance(m, nn.Conv2d))
        assert not hasattr(first_conv, "weight_orig")
        assert not hasattr(first_conv, "weight_mask")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
