import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np

from dataset import MarsHSICDataset
from model import HybridSN
from utils import compute_metrics, print_metrics, plot_training_curve, plot_confusion_matrix


def train_model(
    train_dataset: MarsHSICDataset,
    test_dataset: MarsHSICDataset,
    num_classes: int,
    class_weights: torch.Tensor,
    bands: int,
    patch_size: int = 9,
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: str = "cuda",
    save_path: str = "best_model.pth",
    region: str = "Region",
):
    """完整训练和评估流程。"""

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)

    model = HybridSN(num_classes=num_classes, patch_size=patch_size, bands=bands).to(device)
    class_weights = class_weights.to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_oa = 0.0
    losses = []

    for epoch in range(1, epochs + 1):
        # === 训练 ===
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for patches, labels in train_loader:
            patches, labels = patches.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(patches)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * patches.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

        epoch_loss = running_loss / total
        epoch_acc = correct / total
        losses.append(epoch_loss)

        # === 验证 ===
        if epoch % 5 == 0 or epoch == epochs:
            model.eval()
            all_pred = []
            all_true = []

            with torch.no_grad():
                for patches, labels in test_loader:
                    patches, labels = patches.to(device), labels.to(device)
                    outputs = model(patches)
                    _, predicted = outputs.max(1)
                    all_pred.extend(predicted.cpu().numpy())
                    all_true.extend(labels.cpu().numpy())

            metrics = compute_metrics(all_true, all_pred, num_classes)
            print(f"Epoch [{epoch}/{epochs}]  Loss: {epoch_loss:.4f}  Train Acc: {epoch_acc:.4f}  "
                  f"Test OA: {metrics['oa']:.4f}  AA: {metrics['aa']:.4f}")

            if metrics["oa"] > best_oa:
                best_oa = metrics["oa"]
                torch.save(model.state_dict(), save_path)
                print(f"  → Saved best model (OA={best_oa:.4f})")
        else:
            print(f"Epoch [{epoch}/{epochs}]  Loss: {epoch_loss:.4f}  Train Acc: {epoch_acc:.4f}")

    # === 最终评估 ===
    print("\nLoading best model for final evaluation...")
    model.load_state_dict(torch.load(save_path, weights_only=True))
    model.eval()

    all_pred = []
    all_true = []
    with torch.no_grad():
        for patches, labels in test_loader:
            patches, labels = patches.to(device), labels.to(device)
            outputs = model(patches)
            _, predicted = outputs.max(1)
            all_pred.extend(predicted.cpu().numpy())
            all_true.extend(labels.cpu().numpy())

    metrics = compute_metrics(all_true, all_pred, num_classes)
    print_metrics(metrics, num_classes)

    # 保存可视化
    plot_training_curve(losses, f"{region}_loss.png")
    plot_confusion_matrix(all_true, all_pred, num_classes, save_path=f"{region}_confusion.png")

    print(f"Saved: {region}_loss.png, {region}_confusion.png, {save_path}")
    return metrics
