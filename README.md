# Multi-Fruit Ripeness Classification

A multi-task deep learning model that simultaneously classifies **fruit type** and **ripeness level** from images using a shared ResNet50 backbone.

## Overview

This project implements a CNN-based classifier that performs two tasks at once:

- **Fruit type classification** — Identifies the fruit (e.g., Banana, Mango, Sweet Lime)
- **Ripeness classification** — Determines ripeness stage (Overripe, Partially Ripe, Ripe, Unripe)

The model uses a pretrained ResNet50 backbone with a shared feature layer that branches into two separate classification heads.

## Project Structure

```
├── ripeness_detector.ipynb       # Training + evaluation notebook (2 cells)
├── requirements.txt              # Python dependencies
├── .env                          # Environment variables (dataset/model paths)
└── README.md
```

### Notebook Layout

- **Cell 1 — Training Pipeline**: Hyperparameter optimization (Optuna) → final model training → basic evaluation with confusion matrices and training curves.
- **Cell 2 — Evaluation Toolkit**: Standalone comprehensive evaluation suite that loads a trained model and generates detailed metrics (Accuracy, IoU, Dice, F1, AUC), ROC curves, confusion matrices, fruit-specific ripeness analysis, and generalization gap reports.

## Dataset

The dataset should be organized as follows:

```
MultiFruitDataset/
├── train/
│   ├── Banana/
│   │   ├── Overripe/
│   │   ├── Partially_Ripe/
│   │   ├── Ripe/
│   │   └── Unripe/
│   ├── Mango/
│   │   └── ...
│   └── Sweet_lime/
│       └── ...
├── val/
│   └── (same structure as train)
└── test/
    └── (same structure as train)
```

The dataset structure is auto-discovered at runtime — fruit types and ripeness levels are read directly from the folder names, so you can add new fruits or ripeness categories without modifying the code.

## Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo>.git
   cd <your-repo>
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment variables:**

   Edit the `.env` file to set your dataset and model paths:
   ```
   DATASET_PATH=D:\MultiFruitDataset
   MODEL_PATH=best_optimized_model.pth
   ```

4. **Run the notebook** in Jupyter or VS Code.

## Model Architecture

| Component             | Details                      |
|-----------------------|------------------------------|
| Backbone              | ResNet50 (ImageNet pretrained)|
| Shared hidden layer   | Linear → BatchNorm → ReLU → Dropout |
| Fruit classification head | Linear (hidden_dim → num_fruits) |
| Ripeness classification head | Linear (hidden_dim → num_ripeness) |
| Loss function         | Weighted sum of two CrossEntropyLoss |
| Optimizer             | Adam / AdamW (configurable)  |
| Scheduler             | Cosine Annealing (default)   |

## Training

The training pipeline offers three modes:

1. **Fast Optimization** — Runs 15 Optuna trials with 5 quick epochs each to find good hyperparameters, then trains the final model for 25 epochs.
2. **Skip Optimization** — Uses sensible default hyperparameters and trains directly.
3. **Custom Configuration** — Manually specify learning rate, batch size, hidden dimension, dropout rate, and optimizer.

Early stopping with patience of 7 epochs is applied during final training. The best model is saved as `best_optimized_model.pth`.

## Evaluation Metrics

The evaluation toolkit computes:

- Accuracy, Precision, Recall, F1 Score (per-class and overall)
- IoU (Jaccard) and Dice coefficients
- ROC curves with micro/macro AUC
- Confusion matrices for both tasks
- Fruit-specific ripeness analysis (e.g., ripeness accuracy specifically for Bananas)
- Validation vs Test generalization gap analysis

All visualizations are saved as high-resolution PNGs in the `comprehensive_evaluation_results/` directory.

## Requirements

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU (recommended)

See `requirements.txt` for the full list of dependencies.

## License

This project is for academic/research purposes.
