import torch
import torch.nn as nn


class HybridSN(nn.Module):
    """HybridSN: 3D Conv → 2D Conv → FC for Hyperspectral Image Classification.

    输入: (batch, 1, patch_h, patch_w, bands)
    输出: (batch, num_classes)
    """

    def __init__(self, num_classes: int, patch_size: int = 9, bands: int = 372):
        super().__init__()
        self.patch_size = patch_size

        # 3D 卷积层提取光谱-空间特征
        self.conv3d = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(3, 3, 7), padding=(1, 1, 3)),
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True),
            nn.Conv3d(8, 16, kernel_size=(3, 3, 5), padding=(1, 1, 2)),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 32, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
        )

        # 计算 3D 卷积后的光谱维度
        bands_after_3d = bands  # padding 保持光谱维度不变

        # 2D 卷积层提取空间特征
        self.conv2d = nn.Sequential(
            nn.Conv2d(32 * bands_after_3d, 64, kernel_size=(3, 3), padding=(1, 1)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # 全连接分类器
        fc_input_dim = 64 * patch_size * patch_size
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(fc_input_dim, 256),
            nn.Dropout(0.4),
            nn.ReLU(inplace=True),
            nn.Linear(256, 128),
            nn.Dropout(0.4),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # x: (batch, 1, patch_h, patch_w, bands)
        # Conv3d 需要 (batch, C, D, H, W) → 调整维度
        x = x.permute(0, 1, 4, 2, 3)  # (batch, 1, bands, patch_h, patch_w)
        x = self.conv3d(x)  # (batch, 32, bands', patch_h, patch_w)

        # reshape 为 2D: 合并 32 和 bands' 维度
        B, C, D, H, W = x.shape
        x = x.reshape(B, C * D, H, W)  # (batch, 32*bands', patch_h, patch_w)
        x = self.conv2d(x)  # (batch, 64, patch_h, patch_w)

        x = self.classifier(x)
        return x
