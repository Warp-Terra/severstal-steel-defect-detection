# CLAUDE.md

本文档为 Claude Code (claude.ai/code) 提供本仓库的代码开发指导。

## 项目概述

Severstal 钢铁缺陷检测项目 - 用于检测钢铁表面4种缺陷的语义分割任务。

- **数据集**: Kaggle Severstal Steel Defect Detection（12,568张训练图像，分辨率1600x256）
- **任务**: 多类别语义分割（4种缺陷类别）
- **标注格式**: RLE（Run Length Encoding）掩码
- **目标硬件**: Jetson AGX Orin 32GB（ARM64 + GPU）
- **开发环境**: WSL（x86_64 CPU）

## 相关文档

| 文档 | 位置 | 内容 |
|------|------|------|
| 环境配置 | `docs/SETUP.md` | WSL + Jetson 双环境配置指南 |
| 开发日志 | `docs/DEVELOPMENT_LOG.md` | 详细开发记录和实验 |
| 项目状态 | `docs/STATUS.md` | 当前进度和待办事项 |
| 架构说明 | `docs/CODEMAPS/` | 代码架构和依赖说明 |

## 双环境配置

| 环境 | 用途 | 架构 | PyTorch |
|------|------|------|---------|
| **WSL** | 代码开发、数据处理、单元测试 | x86_64 | CPU版本 |
| **Jetson AGX Orin** | 模型训练、推理 | ARM64 (aarch64) | Jetson专用CUDA版本 |

### 环境配置命令

**WSL（开发环境）**:
```bash
# 参见 docs/SETUP.md 获取完整配置指南
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

**Jetson（训练环境）**:
```bash
# 激活虚拟环境
source ~/venv/steel-defect/bin/activate

# 设置性能模式
sudo nvpmodel -m 0
sudo jetson_clocks

# 监控资源使用
jtop
```

## 常用命令

### 测试

```bash
# 运行所有测试
pytest tests/ -v

# 运行特定测试文件
pytest tests/test_unet.py -v
pytest tests/test_trainer.py -v
pytest tests/test_losses.py -v
pytest tests/test_trainer_unetpp.py -v
pytest tests/test_export_torchscript.py -v

# 快速训练测试（WSL，使用mock数据）
python3 tests/quick_train_test.py
```

### 训练

**基础 UNet 训练：**
```bash
# 在Jetson上使用CUDA训练
python3 -m src.training.train \
    --config configs/train_baseline.json \
    --device cuda

# 从检查点恢复训练
python3 -m src.training.train \
    --config configs/train_baseline.json \
    --device cuda \
    --resume outputs/baseline_unet/checkpoints/checkpoint_epoch_10.pth
```

**UNet++ B4 训练：**
```bash
# 使用 UNet++ B4 + Dice+BCE(pos_weight)
python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4.json \
    --device cuda

# 从检查点完整恢复同一个实验
python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4.json \
    --device cuda \
    --resume outputs/unetpp_b4/checkpoints/checkpoint_epoch_10.pth

# R1a 校准微调：只加载旧 B4 模型权重，使用新配置重新初始化训练状态
python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4_r1a_calib.json \
    --device cuda \
    --finetune-from outputs/unetpp_b4/checkpoints/checkpoint_epoch_38.pth

# R1b 温和校准微调
python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4_r1b_calib.json \
    --device cuda \
    --finetune-from outputs/unetpp_b4/checkpoints/checkpoint_epoch_38.pth

# B4-v2a 从头重训：class-aware sampler + 80 epoch cosine
python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4_v2a.json \
    --device cuda
```

**后台训练：**
```bash
nohup python3 -m src.training.train \
    --config configs/train_baseline.json \
    --device cuda \
    > logs/training.log 2>&1 &

tail -f logs/training.log
```

### 数据处理

```bash
# 运行探索性数据分析
python3 notebooks/01_eda_simple.py

# 运行数据划分
python3 notebooks/02_split_data.py
```

### 生成 Kaggle 提交文件

```bash
# 基础提交（无 TTA，阈值 0.5）
python3 notebooks/03_generate_submission.py \
    --checkpoint outputs/baseline_unet/checkpoints/best_model.pth \
    --test-dir test_images \
    --output submission/submission_v1.csv \
    --device cuda

# 带 TTA（水平翻转，通常能提升 0.01-0.02 Dice）
python3 notebooks/03_generate_submission.py \
    --checkpoint outputs/baseline_unet/checkpoints/best_model.pth \
    --test-dir test_images \
    --output submission/submission_v2_tta.csv \
    --device cuda \
    --tta

# 调整阈值（如 0.4，对 Class 2 小目标更友好）
python3 notebooks/03_generate_submission.py \
    --checkpoint outputs/baseline_unet/checkpoints/best_model.pth \
    --test-dir test_images \
    --output submission/submission_v3_th04.csv \
    --device cuda \
    --threshold 0.4
```

> **Kaggle 提交关键发现**:
> - B0 基线最佳：Private **0.851**（阈值 `[0.999,0.999,0.99,0.99]` + min_size 50/80）
> - B4 最佳：Private **0.860**（超过 B0，Class 1/2 小目标真实学到）
> - **B0 与 B4 错误互补**，当前进入集成实验，目标 Private 0.88-0.90

### TorchScript 导出（Kaggle 提交）

```bash
# 导出 UNet++ B4 为 TorchScript 格式（Kaggle 无需 smp 依赖）
python3 src/training/export_torchscript.py \
    --checkpoint outputs/unetpp_b4/checkpoints/best_model.pth \
    --output outputs/unetpp_b4/checkpoints/best_model_scripted.pt

# 验证导出的模型
python3 src/training/validate_torchscript.py \
    --scripted outputs/unetpp_b4/checkpoints/best_model_scripted.pt
```

### 代码质量

```bash
# 代码格式化
black src/ tests/

# 代码检查
flake8 src/ tests/
```

## 项目架构

### 目录结构

```
├── src/
│   ├── data/
│   │   ├── dataset.py        # SteelDataset类 - 多类别掩码加载
│   │   ├── transforms.py     # Albumentations数据增强管道
│   │   └── rle.py            # RLE编解码工具
│   ├── models/
│   │   ├── unet.py           # UNet包装器（基于SMP）
│   │   ├── unetpp.py         # UNet++包装器
│   │   └── model_factory.py  # 通过配置创建模型
│   └── training/
│       ├── trainer.py              # Trainer类，支持AMP和梯度累积
│       ├── trainer_unetpp.py       # UNet++专用Trainer
│       ├── train.py                # UNet训练脚本入口
│       ├── train_unetpp.py         # UNet++训练脚本入口
│       ├── losses.py               # 损失函数（Dice, Focal, BoundaryWeighted）
│       ├── export_torchscript.py   # TorchScript导出脚本
│       └── validate_torchscript.py # TorchScript验证脚本
├── configs/
│   ├── train_baseline.json             # UNet训练配置
│   ├── train_unetpp_b4.json            # UNet++ B4训练配置
│   ├── train_unetpp_b4_r1a_calib.json  # B4 R1a强校准微调配置
│   ├── train_unetpp_b4_r1b_calib.json  # B4 R1b温和校准微调配置
│   └── train_unetpp_b4_v2a.json        # B4-v2a从头重训配置
├── tests/
│   ├── test_unet.py          # 模型单元测试
│   ├── test_trainer.py       # 训练循环测试
│   ├── test_losses.py        # 损失函数测试
│   ├── test_trainer_unetpp.py # UNet++ Trainer测试
│   └── quick_train_test.py   # 快速集成测试
├── data/
│   └── splits/               # train_split.csv, val_split.csv
├── notebooks/
│   ├── 01_eda_simple.py                # 数据集分析
│   ├── 02_split_data.py                # 训练/验证集划分
│   ├── 03_generate_submission.py       # 生成Kaggle提交（支持TTA）
│   └── verify_rle_fix.py               # RLE解码验证
├── submission/
│   ├── kaggle_inference_baseline.ipynb       # UNet B0 Kaggle Notebook
│   ├── kaggle_inference_unetpp_b4.ipynb      # UNet++ B4 Kaggle Notebook
│   └── kaggle_ensemble_b0_b4.ipynb           # B0 + B4 集成 Kaggle Notebook
├── docs/
│   ├── SETUP.md                   # 环境配置（WSL + Jetson）
│   ├── DEVELOPMENT_LOG.md         # 开发日志
│   ├── STATUS.md                  # 项目状态
│   ├── plan.md                    # 原始计划
│   └── CODEMAPS/                  # 架构文档
```

### 核心组件

**数据管道** (`src/data/`):
- `SteelDataset`: 从CSV标注加载1600x256图像和4类掩码
- RLE工具处理空掩码（无缺陷情况）
- 数据增强使用albumentations（训练：翻转/旋转/亮度/弹性形变；验证：无）

**模型** (`src/models/`):
- UNet/UNet++包装器，基于`segmentation-models-pytorch`
- 推荐编码器：`efficientnet-b0`（轻量）或 `efficientnet-b4`（高精度）
- 模型工厂通过JSON配置创建模型

**训练** (`src/training/`):
- `Trainer`/`TrainerUNetPP`类支持：
  - 混合精度（AMP）训练，适用于Jetson
  - 梯度累积（默认：4-8步）
  - 多种损失：Dice, Focal, Focal+Dice, BoundaryWeighted
  - 早停（耐心值：10个epoch）
  - 每类Dice指标
- 检查点保存最佳模型和训练历史
- `export_torchscript.py`: 导出 TorchScript 格式供 Kaggle 无依赖推理

**损失函数** (`src/training/losses.py`):
- `DiceLoss`: Dice系数损失
- `FocalLoss`: 解决类别不平衡
- `FocalDiceLoss`: Focal + Dice组合，支持逐像素权重
- `BoundaryWeightedLoss`: 边界加权包装器，提升小目标检测

### 配置文件格式

训练配置（`configs/train_baseline.json`）:
```json
{
  "model": {
    "name": "unet",
    "encoder": "efficientnet-b0",
    "num_classes": 4,
    "activation": "sigmoid"
  },
  "data": {
    "train_split": "data/splits/train_split.csv",
    "val_split": "data/splits/val_split.csv",
    "train_images_dir": "train_images"
  },
  "training": {
    "epochs": 50,
    "batch_size": 4,
    "learning_rate": 0.0004,
    "grad_accumulation": 4,
    "use_amp": true
  }
}
```

### 数据集关键特征

- **类别不平衡**: Class 3占主导（72.6%），Class 2罕见（3.5%）
- **小目标**: Class 1/2缺陷平均占图像面积<1.2%
- **无负样本**: 所有训练图像至少有一种缺陷
- **多类别**: 93.6%图像只有单类别，6.4%有2个以上类别

## Jetson专用优化

1. **共享内存**: CPU/GPU共享32GB，DataLoader中设置`pin_memory=False`
2. **小批次+梯度累积**: batch_size=4，累积4步 → 等效批次=16
3. **混合精度**: 通过`use_amp: true`启用FP16训练
4. **减少工作线程**: `num_workers=2`限制CPU开销

## WSL与Jetson之间文件同步

```bash
# 同步代码到Jetson（在WSL中运行）
rsync -avz --exclude='venv/' --exclude='data/raw/' --exclude='checkpoints/' \
    --exclude='__pycache__/' --exclude='*.pyc' --exclude='.git/' \
    ./ jetson@192.168.1.100:~/steel-defect-detection/

# 从Jetson下载结果
scp jetson@192.168.1.100:~/steel-defect-detection/outputs/baseline_unet/checkpoints/best_model.pth .
```

详见 `docs/SETUP.md` 获取完整的同步脚本和数据准备流程。

## 测试策略

- **单元测试**: `tests/test_unet.py`测试模型初始化、前向传播、参数冻结
- **损失函数测试**: `tests/test_losses.py`验证边界加权和Focal+Dice组合
- **Trainer测试**: `tests/test_trainer_unetpp.py`测试梯度累积整除问题和断点续训
- **快速集成**: `tests/quick_train_test.py`在mock数据上运行3个epoch验证管道

在部署到Jetson进行实际训练前，在WSL中频繁运行测试。
