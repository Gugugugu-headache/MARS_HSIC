import numpy as np
import scipy.io as sio
import torch
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
from sklearn.model_selection import StratifiedShuffleSplit


def load_region(path: str):
    """加载单个区域的高光谱数据和标签。

    Returns:
        cube: (H, W, Bands) float64
        gt: (H, W) uint8, 0=无标签, 1..N=类别
    """
    data = sio.loadmat(path)
    # 找到非 meta 的 key
    cube_key = [k for k in data if not k.startswith("__") and "_gt" not in k][0]
    gt_key = [k for k in data if not k.startswith("__") and "_gt" in k][0]
    return data[cube_key].astype(np.float32), data[gt_key].astype(np.int64)


def normalize_bands(cube: np.ndarray) -> np.ndarray:
    """逐波段 min-max 归一化到 [0, 1]。"""
    H, W, B = cube.shape
    flat = cube.reshape(-1, B)
    mins = flat.min(axis=0)
    maxs = flat.max(axis=0)
    denom = maxs - mins
    denom[denom == 0] = 1.0  # 避免除零
    flat = (flat - mins) / denom
    return flat.reshape(H, W, B)


def extract_patches(cube: np.ndarray, gt: np.ndarray, patch_size: int = 9):
    """以标注像素为中心提取空间 patch。

    Returns:
        patches: (N, 1, patch_h, patch_w, Bands) — N 个标注样本
        labels: (N,) — 类别标签 (从 0 开始)
        coords: (N, 2) — 每个像素的 (row, col)
    """
    H, W, B = cube.shape
    half = patch_size // 2

    # zero-pad 边界
    padded = np.pad(cube, ((half, half), (half, half), (0, 0)), mode="constant")

    rows, cols = np.where(gt > 0)
    labels = gt[rows, cols] - 1  # 转为 0-indexed

    N = len(rows)
    patches = np.zeros((N, 1, patch_size, patch_size, B), dtype=np.float32)

    for i in range(N):
        r, c = rows[i], cols[i]
        patches[i, 0] = padded[r : r + patch_size, c : c + patch_size, :]

    coords = np.stack([rows, cols], axis=1)
    return patches, labels, coords


def oversample_minority(patches, labels, coords, min_count: int = 100):
    """对少数类别过采样至 min_count。"""
    unique, counts = np.unique(labels, return_counts=True)
    all_idx = np.arange(len(labels))

    extra_idx = []
    for cls, cnt in zip(unique, counts):
        if cnt < min_count:
            cls_idx = np.where(labels == cls)[0]
            n_repeat = min_count - cnt
            chosen = np.random.choice(cls_idx, size=n_repeat, replace=True)
            extra_idx.append(chosen)

    if extra_idx:
        extra_idx = np.concatenate(extra_idx)
        patches = np.concatenate([patches, patches[extra_idx]], axis=0)
        labels = np.concatenate([labels, labels[extra_idx]], axis=0)
        coords = np.concatenate([coords, coords[extra_idx]], axis=0)

    # 打乱
    perm = np.random.permutation(len(labels))
    return patches[perm], labels[perm], coords[perm]


def split_train_test(patches, labels, coords, test_ratio: float = 0.2):
    """分层划分训练集和测试集。"""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_ratio, random_state=42)
    train_idx, test_idx = next(sss.split(patches, labels))

    return (
        patches[train_idx], labels[train_idx], coords[train_idx],
        patches[test_idx], labels[test_idx], coords[test_idx],
    )


class MarsHSICDataset(Dataset):
    def __init__(self, patches: np.ndarray, labels: np.ndarray):
        self.patches = torch.from_numpy(patches)  # (N, 1, pH, pW, B)
        self.labels = torch.from_numpy(labels)     # (N,)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.patches[idx], self.labels[idx]


def prepare_data(region: str, patch_size: int = 9, test_ratio: float = 0.2, min_count: int = 100):
    """完整数据准备流程。

    Returns:
        train_dataset, test_dataset, num_classes, class_weights
    """
    import os
    data_dir = "TrainingDataAndLables"
    cube_path = os.path.join(data_dir, f"{region}.mat")
    gt_path = os.path.join(data_dir, f"{region}_train_gt.mat")

    cube, gt = load_region(cube_path)
    gt_labels = sio.loadmat(gt_path)
    gt_key = [k for k in gt_labels if not k.startswith("__")][0]
    gt = gt_labels[gt_key].astype(np.int64)

    cube = normalize_bands(cube)
    patches, labels, coords = extract_patches(cube, gt, patch_size)
    patches, labels, coords = oversample_minority(patches, labels, coords, min_count)

    num_classes = len(np.unique(labels))

    # 计算类别权重 (频率倒数)
    unique, counts = np.unique(labels, return_counts=True)
    weights = np.zeros(num_classes, dtype=np.float32)
    for cls, cnt in zip(unique, counts):
        weights[cls] = len(labels) / (num_classes * cnt)
    class_weights = torch.from_numpy(weights)

    (train_p, train_l, _,
     test_p, test_l, _) = split_train_test(patches, labels, coords, test_ratio)

    train_dataset = MarsHSICDataset(train_p, train_l)
    test_dataset = MarsHSICDataset(test_p, test_l)

    return train_dataset, test_dataset, num_classes, class_weights
