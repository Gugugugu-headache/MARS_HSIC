import argparse
import torch

from dataset import prepare_data, load_region
from train import train_model


def main():
    parser = argparse.ArgumentParser(description="Mars Hyperspectral Image Classification with HybridSN")
    parser.add_argument("--region", type=str, default="CopratesChasma",
                        choices=["CopratesChasma", "GaleCrater", "MelasChasma"],
                        help="Mars region to classify")
    parser.add_argument("--patch_size", type=int, default=9, help="Spatial patch size")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--min_count", type=int, default=100, help="Min samples per class after oversampling")
    parser.add_argument("--test_ratio", type=float, default=0.2, help="Test set ratio")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu",
                        help="Device (cuda/cpu)")
    args = parser.parse_args()

    print(f"Region: {args.region}")
    print(f"Device: {args.device}")
    print(f"Patch size: {args.patch_size}, Epochs: {args.epochs}, Batch size: {args.batch_size}, LR: {args.lr}")

    # 准备数据
    train_dataset, test_dataset, num_classes, class_weights = prepare_data(
        region=args.region,
        patch_size=args.patch_size,
        test_ratio=args.test_ratio,
        min_count=args.min_count,
    )

    # 获取光谱波段数
    data_dir = "TrainingDataAndLables"
    cube, _ = load_region(f"{data_dir}/{args.region}.mat")
    bands = cube.shape[2]

    print(f"Classes: {num_classes}, Bands: {bands}")
    print(f"Train samples: {len(train_dataset)}, Test samples: {len(test_dataset)}")
    print(f"Class weights: {class_weights.numpy().round(3)}")

    # 训练
    metrics = train_model(
        train_dataset=train_dataset,
        test_dataset=test_dataset,
        num_classes=num_classes,
        class_weights=class_weights,
        bands=bands,
        patch_size=args.patch_size,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device=args.device,
        save_path=f"{args.region}_best_model.pth",
        region=args.region,
    )


if __name__ == "__main__":
    main()
