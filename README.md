# Neural Network Pruning Tool

A complete Python project for magnitude-based global unstructured pruning of ResNet18 on CIFAR-10, using PyTorch and `torch.nn.utils.prune`.

## Project Overview

This tool demonstrates:

- **Loading** a pretrained ResNet18 model adapted for CIFAR-10 (10 classes)
- **Pruning** using magnitude-based global unstructured pruning (L1Unstructured)
- **Fine-tuning** the pruned model with Adam optimizer
- **Evaluation** of accuracy before and after pruning
- **Reporting** model sparsity and size reduction
- **Plotting** accuracy vs sparsity trade-off curve

### Key Features

- Uses `torchvision.models.resnet18` with ImageNet pretrained weights
- Replaces final FC layer for 10-class CIFAR-10 output
- Resizes CIFAR-10 images (32×32) to 224×224 for ResNet input
- Automatic CPU/GPU detection
- Modular, runnable scripts
- Unit tests with pytest

## Installation

### Prerequisites

- Python 3.8+
- pip

### Steps

1. **Clone or navigate to the project directory:**

   ```bash
   cd neural_network_pruning
   ```

2. **Create a virtual environment (recommended):**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

## Project Structure

```
neural_network_pruning/
│
├── src/
│   ├── load_model.py        # Load and save pretrained model
│   ├── utils.py             # CIFAR-10 dataloader utilities
│   ├── prune.py             # Pruning + sparsity calculation
│   ├── train.py             # Fine-tuning logic
│   ├── evaluate.py          # Accuracy evaluation
│   └── plot.py              # Accuracy vs sparsity plot
│
├── tests/
│   └── test_pruning.py      # Unit tests for pruning
│
├── models/
│   ├── pretrained_resnet18.pth   # Created by load_model.py
│   └── pruned_resnet18.pth      # Created by train.py / prune.py
│
├── plots/
│   └── accuracy_vs_sparsity.png  # Created by plot.py
│
├── requirements.txt
└── README.md
```

## How to Run

Run all scripts from the **project root** directory.

### 1. Create pretrained model

Creates and saves ResNet18 adapted for CIFAR-10 (downloads ImageNet weights on first run):

```bash
python src/load_model.py
```

Output: `models/pretrained_resnet18.pth`

### 2. Prune the model

Applies 30% global unstructured pruning and saves the pruned model:

```bash
python src/prune.py
```

Output: `models/pruned_resnet18.pth`

### 3. Fine-tune the pruned model

Loads pretrained model, prunes 30%, fine-tunes for 5 epochs, and saves:

```bash
python src/train.py
```

Output: `models/pruned_resnet18.pth` (overwrites)

### 4. Evaluate accuracy

Compares accuracy and sparsity before vs after pruning:

```bash
python src/evaluate.py
```

### 5. Generate accuracy vs sparsity plot

Computes accuracy at multiple sparsity levels (0%, 10%, 30%, 50%) and plots the trade-off curve:

```bash
python src/plot.py
```

Output: `plots/accuracy_vs_sparsity.png`

### 6. Run unit tests

```bash
pytest tests/ -v
```

Or from the project root:

```bash
python -m pytest tests/test_pruning.py -v
```

## Sample Results Interpretation

### Evaluation Output

```
============================================================
EVALUATION RESULTS
============================================================

Baseline (Before Pruning):
  Accuracy:           91.34%
  Sparsity:           0.00%
  Total parameters:   11,181,642

Pruned (After Pruning):
  Accuracy:           91.96%
  Sparsity:           29.99%
  Total parameters:   11,181,642
  Non-zero parameters: 7,821,958
  Size reduction:      30.05%

============================================================
```

- **Accuracy before**: Baseline ResNet18 on CIFAR-10 (ImageNet pretrained, no fine-tuning).
- **Accuracy after**: After 30% pruning and fine-tuning. Some drop is expected; fine-tuning helps recover.
- **Sparsity**: Fraction of zero parameters. 30% pruning ≈ 30% sparsity.
- **Size reduction**: Theoretical storage reduction if using sparse formats (non-zero params only).

### Accuracy vs Sparsity Plot

- **X-axis**: Sparsity (0 = dense, 1 = all zeros)
- **Y-axis**: Test accuracy
- **Interpretation**: As sparsity increases, accuracy typically decreases. The curve shows the trade-off. Low sparsity (10–30%) often preserves most accuracy; high sparsity (70–80%) usually causes larger drops.

### Typical Behavior

- **0–20% sparsity**: Small accuracy drop, good compression
- **20–50% sparsity**: Moderate drop, fine-tuning helps
- **50%+ sparsity**: Larger drop; may need more fine-tuning or iterative pruning

## API Reference

### `src.load_model`

- `get_resnet18_cifar10(pretrained=True)` – Create ResNet18 for CIFAR-10
- `save_model(model, path, **kwargs)` – Save checkpoint
- `load_model(path, device=None)` – Load checkpoint

### `src.prune`

- `get_model_sparsity(model)` – Fraction of zero parameters
- `apply_global_unstructured_pruning(model, amount)` – Prune by magnitude
- `prune_model(model, amount, make_permanent=True)` – Prune and optionally make permanent

### `src.utils`

- `get_cifar10_dataloaders(...)` – Train/val/test DataLoaders

## License

MIT
