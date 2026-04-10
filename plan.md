# Severstal 钢铁缺陷检测项目方案

## 项目概述

**任务类型**: 计算机视觉 - 语义分割  
**目标**: Kaggle 竞赛 - Severstal: Steel Defect Detection  
**评估指标**: Dice Score (Kaggle Leaderboard)

### 数据集统计

| 项目 | 数量 |
|------|------|
| 训练图像 | 12,568 张 |
| 测试图像 | 5,506 张 |
| 标注样本 | 7,095 条 |
| 缺陷类别 | 4 类 |

### 数据格式

- **图像**: 1600x256 像素的钢板图像
- **标注**: RLE (Run Length Encoding) 编码的分割掩码
- **提交**: CSV 格式，包含测试集所有图像的 4 类预测

---

## 技术方案

### 1. 模型选择

| 模型 | 参数量 | 预期 Dice | 优先级 |
|------|--------|-----------|--------|
| **U-Net + EfficientNet-B0** | 6.3M | 0.78-0.82 | 高（基线） |
| **U-Net++ + EfficientNet-B4** | ~15M | 0.80-0.84 | 中（精度优化） |
| **DeepLabV3+ + ResNet101** | ~60M | 0.80-0.84 | 中（备选） |

**策略**: 不追求速度，只追求精度。

### 2. 损失函数

```python
Loss = 0.5 * DiceLoss + 0.5 * BCEWithLogitsLoss(pos_weight=[10, 50, 2, 8])
```

### 3. 数据增强

- 水平/垂直翻转
- 随机旋转 (±15°)
- 亮度/对比度调整
- 弹性形变 (模拟钢板形变)

---

## 实施计划

### Phase 1: 基线模型训练

#### 1.1 数据管道
- RLE 编解码工具（列优先方向）
- SteelDataset 类（支持多类别、负样本）
- 数据划分（8:2，含 15% 负样本）

#### 1.2 基线模型
- U-Net + EfficientNet-B0 实现
- Trainer 类（AMP、梯度累积、早停）

---

### Phase 2: Submission 流程

#### 2.1 创建推理脚本
- `notebooks/03_generate_submission.py`
  - 加载 best_model.pth
  - 遍历 test_images/ (5,506 张)
  - RLE 编码预测结果
  - 生成 submission.csv

#### 2.2 测试时增强 (TTA)
- 水平翻转 TTA
- 可选：多尺度 TTA

#### 2.3 Kaggle 格式验证
```csv
ImageId_ClassId,EncodedPixels
0002cc93b.jpg_1,1 3 10 5 ...
0002cc93b.jpg_2,
0002cc93b.jpg_3,29102 12 29346 24 ...
0002cc93b.jpg_4,
```

#### 2.4 第一次提交
- 基线模型无 TTA → 建立 Leaderboard baseline
- 基线模型 + TTA → 观察提升

---

### Phase 3: 精度优化

#### 3.1 模型升级
- 训练 UNet++ EfficientNet-B4
- 对比验证 Dice 与基线差距
- 选择最佳单一模型

#### 3.2 后处理优化
- 掩码阈值调优（0.3-0.7 搜索）
- 小区域过滤（去除 <100 像素的孤立区域）
- 类别特定阈值（Class 2 可能需要更低阈值）

#### 3.3 第二次提交
- 最佳单一模型 + 优化后处理
- 目标 Leaderboard Dice: 0.80+

---

### Phase 4: 集成与最终提交（可选）

#### 4.1 模型集成
- U-Net + UNet++ 平均
- 加权集成（根据验证 Dice 加权）

#### 4.2 错误分析
- 分析最差预测样本
- 针对性调优

#### 4.3 最终提交
- 最佳方案提交
- 目标 Leaderboard Dice: 0.82+

---

## 关键文件结构

```
severstal-steel-defect-detection/
├── data/
│   ├── splits/                # 数据划分
│   │   ├── train_split.csv
│   │   ├── val_split.csv
│   │   └── split_stats.csv
│   └── submission/            # 提交文件
├── notebooks/
│   ├── 01_eda_simple.py       # 数据探索
│   ├── 02_split_data.py       # 数据划分
│   ├── 03_generate_submission.py  # 生成提交文件
│   └── verify_rle_fix.py      # RLE 修复验证
├── src/
│   ├── data/
│   │   ├── dataset.py         # SteelDataset
│   │   ├── transforms.py      # 数据增强
│   │   └── rle.py             # RLE 编解码
│   ├── models/
│   │   ├── unet.py            # U-Net/UNet++
│   │   └── model_factory.py   # 模型工厂
│   ├── training/
│   │   ├── trainer.py         # Trainer
│   │   └── train.py           # 训练入口
│   └── inference/
│       └── predict.py         # 推理脚本
├── configs/
│   ├── train_baseline.json    # 基线配置
│   └── train_unetplusplus.json  # 高级配置
├── tests/                     # 单元测试
├── docs/CODEMAPS/             # 代码地图
├── plan.md                    # 本文件
├── STATUS.md                  # 项目进度
├── CLAUDE.md                  # 项目指导
└── DEVELOPMENT_LOG.md         # 开发日志
```

---

## 提交策略

| 尝试 | 模型 | TTA | 后处理 | 预期 LB |
|------|------|-----|--------|---------|
| 1 | U-Net B0 | 无 | 无 | 0.76-0.78 |
| 2 | U-Net B0 | 水平翻转 | 无 | +0.01-0.02 |
| 3 | U-Net B0 | 水平翻转 | 阈值 0.5→0.4 | +0.01 |
| 4 | UNet++ B4 | 水平翻转 | 优化阈值 | 0.80-0.82 |
| 5 | 集成 | 水平翻转 | 优化阈值 | 0.82+ |

### 成功标准

- **铜牌**: Top 10% (约 0.82+ Dice)
- **银牌**: Top 5% (约 0.85+ Dice)
- **金牌**: Top 1% (约 0.88+ Dice)

**目标**: 铜牌区 (0.82+) 或接近。

---

## 风险与应对

| 风险 | 可能性 | 影响 | 应对 |
|------|--------|------|------|
| 基线模型过拟合 | 中 | 高 | 早停 + dropout + 数据增强 |
| Class 2 始终学不好 | 高 | 中 | 提高 pos_weight，专用增强 |
| LB 分数远低于验证 | 中 | 高 | 检查 RLE 编码是否正确 |
| 测试集分布偏移 | 低 | 高 | TTA，鲁棒性增强 |

---

## RLE 编解码关键实现

```python
# src/data/rle.py

def rle_decode(mask_rle: str, shape=(256, 1600)) -> np.ndarray:
    """解码RLE字符串为掩码（列优先）"""
    s = mask_rle.split()
    starts = np.asarray(s[0::2], dtype=int)
    lengths = np.asarray(s[1::2], dtype=int)
    starts -= 1
    ends = starts + lengths
    
    img = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1
    
    # Severstal 使用列优先编码
    return img.reshape(shape[1], shape[0]).T

def rle_encode(mask: np.ndarray) -> str:
    """编码掩码为RLE字符串"""
    pixels = mask.T.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)
```

---

## 运行训练

```bash
# Jetson 性能模式
sudo nvpmodel -m 0
sudo jetson_clocks

# 前台训练
python3 -m src.training.train \
    --config configs/train_baseline.json \
    --device cuda

# 后台训练
nohup python3 -m src.training.train \
    --config configs/train_baseline.json \
    --device cuda \
    > logs/training.log 2>&1 &
tail -f logs/training.log
```

---

## 生成提交文件

```bash
python3 notebooks/03_generate_submission.py \
    --checkpoint outputs/baseline_unet/checkpoints/best_model.pth \
    --output submissions/submission_v1.csv
```
