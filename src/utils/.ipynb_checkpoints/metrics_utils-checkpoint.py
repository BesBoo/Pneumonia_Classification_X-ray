import numpy as np
from sklearn.utils.class_weight import compute_class_weight

def get_class_weights(y_train):
    """
    Tính toán trọng số cho từng lớp nhằm xử lý mất cân bằng lớp.
    
    Args:
        y_train (array-like): Danh sách nhãn huấn luyện, ví dụ [0, 1, 0, 1, 1, ...]
    
    Returns:
        dict: Trọng số theo từng lớp, ví dụ: {0: 1.8, 1: 0.9}
    """
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
    class_weights = dict(zip(classes, weights))
    return class_weights