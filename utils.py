import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, cohen_kappa_score
import seaborn as sns


def plot_training_curve(losses, save_path: str = "training_loss.png"):
    """绘制训练 loss 曲线。"""
    plt.figure(figsize=(8, 5))
    plt.plot(losses, linewidth=1.5)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, num_classes: int, class_names=None,
                          save_path: str = "confusion_matrix.png"):
    """绘制混淆矩阵热力图。"""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    if class_names is None:
        class_names = [f"Class {i+1}" for i in range(num_classes)]

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def compute_metrics(y_true, y_pred, num_classes: int):
    """计算 OA, AA, Kappa, 每类精度和 F1。

    Returns:
        dict with keys: oa, aa, kappa, class_acc, class_f1, f1_macro
    """
    oa = np.mean(np.array(y_true) == np.array(y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    class_acc = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    aa = class_acc.mean()
    kappa = cohen_kappa_score(y_true, y_pred)
    class_f1 = f1_score(y_true, y_pred, average=None, labels=list(range(num_classes)))
    f1_macro = f1_score(y_true, y_pred, average="macro", labels=list(range(num_classes)))

    return {
        "oa": oa,
        "aa": aa,
        "kappa": kappa,
        "class_acc": class_acc,
        "class_f1": class_f1,
        "f1_macro": f1_macro,
    }


def print_metrics(metrics: dict, num_classes: int):
    """打印评估指标。"""
    print(f"\n{'='*50}")
    print(f"OA: {metrics['oa']:.4f}  |  AA: {metrics['aa']:.4f}  |  Kappa: {metrics['kappa']:.4f}  |  F1-macro: {metrics['f1_macro']:.4f}")
    print(f"{'='*50}")
    print(f"{'Class':>8} {'Accuracy':>10} {'F1':>10}")
    print(f"{'-'*30}")
    for i in range(num_classes):
        print(f"{i+1:>8} {metrics['class_acc'][i]:>10.4f} {metrics['class_f1'][i]:>10.4f}")
    print(f"{'='*50}\n")
