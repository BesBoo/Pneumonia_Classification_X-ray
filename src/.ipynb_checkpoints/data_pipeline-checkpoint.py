import numpy as np
import os
import sys
from sklearn.utils.class_weight import compute_class_weight
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))
from src.data_loader import get_data_generators

def prepare_pipeline():
    train_gen, val_gen, test_gen, y_train = get_data_generators()

    try:
        class_weights = np.load("/NCKH/Do_an/data/class_weights.npy", allow_pickle=True).item()
    except FileNotFoundError:
        classes = np.unique(y_train)
        weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
        class_weights = dict(zip(classes, weights))
        np.save("/NCKH/Do_an/data/class_weights.npy", class_weights)

    return train_gen, val_gen, test_gen, class_weights
