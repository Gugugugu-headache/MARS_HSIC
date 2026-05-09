# MARS_HSIC

Mars Hyperspectral Image Classification with HybridSN. 使用 HybridSN（3D-CNN + 2D-CNN）对火星 CRISM 高光谱图像进行矿物分类。

## 环境配置

### 1. 安装 uv

```bash
# Linux / macOS
curl -LsSf https://astral.sh/uv/install.sh | sh

# Windows (PowerShell)
powershell -ExecutionPolicy ByDefault -c "irm https://astral.sh/uv/install.ps1 | iex"
```

安装后重启终端，或执行：

```bash
source ~/.bashrc   # Linux
source ~/.zshrc    # macOS
```

验证安装：

```bash
uv --version
```

### 2. 克隆项目

```bash
git clone https://github.com/Gugugugu-headache/MARS_HSIC.git
cd MARS_HSIC
```

### 3. 安装依赖

```bash
uv sync
```

uv 会自动创建 `.venv` 虚拟环境并安装 PyTorch、scipy 等所有依赖。

### 4. 准备数据

将 `TrainingDataAndLables/` 文件夹（含 6 个 `.mat` 文件）放到项目根目录下。文件结构：

```
TrainingDataAndLables/
├── CopratesChasma.mat
├── CopratesChasma_train_gt.mat
├── GaleCrater.mat
├── GaleCrater_train_gt.mat
├── MelasChasma.mat
└── MelasChasma_train_gt.mat
```

数据文件未包含在 git 仓库中（超过 GitHub 100MB 限制），需单独获取。

## 使用方法

### 训练

```bash
# 默认参数训练 CopratesChasma
uv run main.py

# 指定区域
uv run main.py --region GaleCrater
uv run main.py --region MelasChasma

# 自定义参数
uv run main.py --region CopratesChasma --epochs 150 --lr 5e-4 --patch_size 13 --batch_size 128
```

### 全部参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--region` | CopratesChasma | 火星区域 (CopratesChasma / GaleCrater / MelasChasma) |
| `--patch_size` | 9 | 空间 patch 尺寸 |
| `--epochs` | 100 | 训练轮数 |
| `--batch_size` | 64 | 批大小 |
| `--lr` | 1e-3 | 学习率 |
| `--min_count` | 100 | 少数类过采样后的最少样本数 |
| `--test_ratio` | 0.2 | 测试集比例 |
| `--device` | cuda/cpu | 计算设备 |

### 输出

训练完成后生成：

- `{region}_best_model.pth` — 最优模型权重
- `{region}_loss.png` — 训练 loss 曲线
- `{region}_confusion.png` — 混淆矩阵热力图

控制台输出 OA (总体精度)、AA (平均精度)、Kappa 系数、每类 F1 分数。

## 模型架构

HybridSN：3D 卷积提取光谱-空间特征 → 2D 卷积提取空间特征 → 全连接分类器

```
输入: (batch, 1, patch_h, patch_w, bands)
  → Conv3D(8, 3×3×7) → BN → ReLU
  → Conv3D(16, 3×3×5) → BN → ReLU
  → Conv3D(32, 3×3×3) → BN → ReLU
  → Reshape → Conv2D(64, 3×3) → BN → ReLU
  → FC(256) → Dropout → FC(128) → Dropout → FC(num_classes)
```

## 数据集

| 区域 | 光谱波段 | 类别数 | 标注像素 |
|------|---------|--------|---------|
| Coprates Chasma | 372 | 5 | 2,254 |
| Gale Crater | 393 | 8 | 2,623 |
| Melas Chasma | 422 | 5 | 2,571 |

数据来自 Mars Reconnaissance Orbiter 的 CRISM 光谱仪。
