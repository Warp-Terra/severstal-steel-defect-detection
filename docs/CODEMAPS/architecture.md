<!-- Generated: 2026-04-08 | Files scanned: 17 | Token estimate: ~600 -->

# Severstal 钢铁缺陷检测 - 架构概览

## 项目类型
单一用途的深度学习训练/推理流水线，用于语义分割任务。

## 系统概览

```
┌─────────────────────────────────────────────────────────────────┐
│                        训练流水线                                │
├─────────────────────────────────────────────────────────────────┤
│  数据 → 预处理 → 数据增强 → 模型 → 训练 → 导出                  │
│   │        │        │        │       │      │                   │
│   ▼        ▼        ▼        ▼       ▼      ▼                   │
│  CSV    RLE解码   Albumentations  SMP   Trainer  ONNX          │
│ 图像    (已修复)    变换         UNet   AMP/梯度   TRT          │
└─────────────────────────────────────────────────────────────────┘
```

## 核心组件

### 数据管道 (`src/data/`)
- `dataset.py:19` → `SteelDataset` - 加载 1600x256 图像 + 4 类掩码
- `rle.py:10` → `rle_decode/rle_encode` - Severstal 列优先 RLE 格式
- `transforms.py` → Albumentations 增强流水线（翻转/旋转/亮度/弹性形变）

### 模型 (`src/models/`)
- `unet.py:15` → `UNet` - smp.Unet 的包装器
- `unet.py:100` → `UNetPlusPlus` - 高精度版本，更深的跳跃连接
- `model_factory.py` → 工厂函数，提供 Jetson 优化配置

### 训练 (`src/training/`)
- `trainer.py:21` → `Trainer` 类，支持 AMP 混合精度 + 梯度累积
- `trainer.py:314` → `CombinedLoss` (Dice + BCE，带 pos_weight)
- `train.py:68` → CLI 入口，支持配置文件加载

## 入口点

| 命令 | 用途 |
|---------|---------|
| `python -m src.training.train --config configs/train_baseline.json --device cuda` | 完整训练 |
| `python notebooks/02_split_data.py` | 数据划分（含负样本） |
| `python tests/quick_train_test.py` | 冒烟测试 |

## 关键流程

```
训练流程:
config.json → train.py → create_dataloaders() → SteelDataset → DataLoader
                                      ↓
                              Trainer.fit() → train_epoch() + validate()
                                      ↓
                              checkpoints/ + training_history.json

数据流程:
train.csv + train_images/ → 02_split_data.py → train_split.csv + val_split.csv
                                      ↓
                         SteelDataset._build_mask_mapping() → 4类张量掩码
```

## 双环境配置

| 环境 | 用途 | 硬件 |
|-------------|---------|----------|
| WSL (x86_64) | 开发、测试 | CPU-only PyTorch |
| Jetson AGX Orin | 训练、推理 | ARM64 + CUDA |
