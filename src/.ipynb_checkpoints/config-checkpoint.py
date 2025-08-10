import os
from pathlib import Path

# Project Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"

# Data Configuration
DATA_CONFIG = {
    "image_size": (224, 224),
    "batch_size": 32,
    "channels": 3,
    "classes": ["Normal", "Pneumonia"],
    "num_classes": 2,
    "train_split": 0.7,
    "val_split": 0.15,
    "test_split": 0.15
}

# Model Configuration
MODEL_CONFIG = {
    "input_shape": (224, 224, 3),
    "learning_rate": 0.001,
    "epochs": 50,
    "early_stopping_patience": 10,
    "reduce_lr_patience": 5
}

# Metrics Configuration
METRICS_CONFIG = {
    "primary_metrics": ["accuracy", "precision", "recall", "f1_score"],
    "secondary_metrics": ["specificity", "auc"],
    "target_accuracy": 0.90,
    "target_precision": 0.88,
    "target_recall": 0.92,
    "target_f1": 0.90
}

# Training Configuration
TRAINING_CONFIG = {
    "optimizer": "adam",
    "loss_function": "binary_crossentropy",
    "validation_split": 0.2,
    "shuffle": True,
    "random_state": 42
}