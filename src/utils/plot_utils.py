import matplotlib.pyplot as plt

def plot_metric_curve(history, metrics=["loss", "accuracy", "precision", "recall", "f1_score"]):
    """
    Vẽ biểu đồ các chỉ số đánh giá mô hình sau quá trình huấn luyện.

    Args:
        history: object trả về từ model.fit()
        metrics: danh sách các metrics cần vẽ
    """
    for metric in metrics:
        if metric in history.history:
            plt.figure(figsize=(6, 4))
            plt.plot(history.history[metric], label=f'Train {metric}', marker='o')
            val_key = f'val_{metric}'
            if val_key in history.history:
                plt.plot(history.history[val_key], label=f'Validation {metric}', marker='x')
            plt.title(f'{metric.upper()} Over Epochs')
            plt.xlabel('Epoch')
            plt.ylabel(metric.capitalize())
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.show()