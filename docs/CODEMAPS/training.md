<!-- Generated: 2026-04-08 | Files scanned: 4 | Token estimate: ~500 -->

# 训练流水线

## 训练循环

```
Epoch 循环 (trainer.py:223)
├── train_epoch() → tqdm 进度条 + loss/dice 指标
│   ├── 前向传播，使用 AMP autocast (如启用)
│   ├── 反向传播，使用梯度缩放
│   └── 每 N 步进行梯度累积
│
└── validate() → 全局指标累计（已修复）
    ├── soft dice (基于概率)
    ├── hard dice (阈值 >0.5)
    └── per-class dice (整个验证集，非 batch 平均)
```

## 损失函数 (`trainer.py:314-373`)

```python
CombinedLoss = 0.5 * DiceLoss + 0.5 * BCELoss

BCE: binary_cross_entropy_with_logits(
    pos_weight=[10, 50, 2, 8]  # 第2类（最稀疏）权重最高
)
```

## 评估指标

| 指标 | 计算方式 | 用途 |
|--------|-------------|----------|
| `dice` | 硬阈值，全局累计 | 检查点选择 |
| `soft_dice` | 基于概率 | 训练监控 |
| `dice_per_class[c]` | 每类全局 dice | 类别不平衡分析 |

## 配置 (`configs/train_baseline.json`)

```json
{
  "model": { "name": "unet", "encoder": "efficientnet-b0", "num_classes": 4 },
  "training": {
    "batch_size": 4,           # Jetson 显存限制
    "grad_accumulation": 4,    # 等效 batch = 16
    "use_amp": true,           # FP16 加速
    "learning_rate": 0.0004
  }
}
```

## 检查点

```
outputs/baseline_unet/
├── checkpoints/
│   ├── checkpoint_epoch_{N}.pth    # 每轮保存
│   └── best_model.pth              # 最佳验证 dice
├── config.json                     # 配置副本
└── training_history.json           # 每轮指标
```

## Jetson 优化

- `pin_memory=False` - Jetson 共享 CPU/GPU 内存
- `num_workers=2` - 限制 CPU 开销
- AMP (FP16) - Tensor Core 2 倍吞吐
- 梯度累积 - 更大等效 batch 避免 OOM
