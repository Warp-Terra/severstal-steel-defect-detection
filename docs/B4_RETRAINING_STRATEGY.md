# B4 重训练策略建议

## 背景

当前 B0+B4 ensemble 已经完成 A4 系列实验。结果显示：

| 实验 | C3/C4 权重 | Private | 结论 |
|------|------------|---------|------|
| A3b | 0.7B0 + 0.3B4 | 0.86243 | B4 权重太低 |
| A2 | 0.6B0 + 0.4B4 | 0.86300 | - |
| A3a | 0.5B0 + 0.5B4 | 0.86332 | - |
| A3c | 0.4B0 + 0.6B4 | 0.86370 | - |
| A4a | 0.3B0 + 0.7B4 | 0.86415 | 接近峰值 |
| A4b | 0.2B0 + 0.8B4 | 0.86430 | 当前最佳 |
| A4c | 0.0B0 + 1.0B4 | 0.86047 | 纯 B4 断崖下跌 |

核心判断：

1. A4b 是当前 B0+B4 ensemble 的局部最优点，继续调权重的边际收益已经很小。
2. 纯 B4 在 C3/C4 上明显下跌，说明 B4 不是缺少分割能力，而是 C3/C4 校准和假阳性控制不够稳。
3. B0 在 C3/C4 上的作用更像校准辅助剂：少量 B0 可以修剪 B4 假阳性，但 B0 权重过高会损伤 B4 的真阳性。
4. 下一轮 B4 重训练的目标不是训练一个更激进的 B4，而是训练一个更会克制 C3/C4 假阳性的 B4。

## 总体建议

推荐停止 ensemble 权重微调，进入 B4 重训练阶段。

但重训练不建议直接采用“更强增强 + 更长 epoch + 新 loss”的大改方案。当前证据更支持先做低风险、可解释的校准型实验：

1. 先复查现有 B4 checkpoints，确认是否已经存在比 `best_model.pth` 更适合 Kaggle 高阈值推理的 checkpoint。
2. 再做 B4 校准微调，重点降低 C3/C4 假阳性。
3. 如仍无明显收益，再做从头 B4-v2 重训。
4. FocalDice、Tversky、B5、MixUp/CutMix 等应作为第二梯队实验，不建议作为第一主线。

## R0：复查现有 B4 Checkpoints

### 动机

当前 B4 训练选择 best checkpoint 的依据是本地验证 `val_dice`，验证时 hard threshold 为 0.5。

但 Kaggle 最优推理阈值是：

```text
[0.999, 0.999, 0.99, 0.99]
```

这说明训练时的 checkpoint 选择标准和最终提交标准并不一致。

现有历史中：

- Epoch 28 的全局 hard dice 最佳：`0.7675`
- Epoch 38 的 C1/C2 hard dice 和 mean soft dice 更高
- 后期模型未完全崩溃，只是全局 0.5 hard dice 出现震荡

因此，现有 epoch 24-38 checkpoints 里可能已经有比当前 `best_model.pth` 更适合 Kaggle 高阈值推理的版本。

### 建议实验

对 epoch 24-38 checkpoints 做本地验证 sweep：

1. 每个 checkpoint 跑同一套验证集。
2. 使用接近 Kaggle 的高阈值组合，而不是只看 0.5 hard dice。
3. 同时 sweep 每类 `min_size`。
4. 记录每类 Dice、预测 mask 数量、负样本误报数量。
5. 重点观察 C3/C4 false positive，同时确认 C1/C2 没有明显掉点。

### 预期收益

该实验成本最低，可能直接带来 `+0.001` 到 `+0.003` 的提升。如果有效，可以先导出更合适的 checkpoint 再提交 Kaggle。

## R1：B4 校准微调

### 推荐作为第一主线

如果 R0 没有找到明显更优 checkpoint，建议从现有 B4 checkpoint 继续微调，而不是立刻从头训练。

目标是让 B4 自己学到 B0 在 C3/C4 上的保守性。

### 推荐配置

基础设置：

```text
model: UNet++ + EfficientNet-B4
init: 从现有 B4 best checkpoint 或 epoch 33/38 checkpoint resume
loss: Dice + BCEWithLogits(pos_weight)
learning_rate: 2e-5 到 5e-5
epochs: 10 到 20
early_stopping_patience: 5 到 8
use_boundary: false
```

Loss 权重建议：

```text
dice_weight: 0.3
bce_weight: 0.7
```

类别权重建议优先尝试：

```text
pos_weights: [10.0, 50.0, 1.0, 4.0]
```

或稍保守版本：

```text
pos_weights: [8.0, 40.0, 1.5, 5.0]
```

### 启动命令

R1 是新实验的微调初始化，必须使用 `--finetune-from`，不要使用 `--resume`。

推荐先跑 R1a：

```bash
python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4_r1a_calib.json \
    --device cuda \
    --finetune-from outputs/unetpp_b4/checkpoints/checkpoint_epoch_38.pth
```

如果 R1a 把 C3/C4 压得太狠，或者 C1/C2 明显掉点，再跑 R1b：

```bash
python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4_r1b_calib.json \
    --device cuda \
    --finetune-from outputs/unetpp_b4/checkpoints/checkpoint_epoch_38.pth
```

如果希望放到后台跑：

```bash
mkdir -p outputs/unetpp_b4_r1a_calib
nohup python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4_r1a_calib.json \
    --device cuda \
    --finetune-from outputs/unetpp_b4/checkpoints/checkpoint_epoch_38.pth \
    > outputs/unetpp_b4_r1a_calib/train.log 2>&1 &
```

R1a 输出目录：

```text
outputs/unetpp_b4_r1a_calib/checkpoints
```

R1b 输出目录：

```text
outputs/unetpp_b4_r1b_calib/checkpoints
```

`--finetune-from` 的语义：

1. 只加载旧 checkpoint 的 `model_state_dict`。
2. 不加载旧 optimizer。
3. 不加载旧 scheduler。
4. 不继承旧 `best_dice`、`patience_counter`、`history`。
5. 使用当前 R1 config 中的新 loss、learning rate 和输出目录。
6. 从 epoch 1 开始记录新实验。

`--resume` 只用于断点续训，不用于 R1：

```bash
python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4.json \
    --device cuda \
    --resume outputs/unetpp_b4/checkpoints/checkpoint_epoch_10.pth
```

### 理由

当前 B4 配置使用：

```text
pos_weights: [10.0, 50.0, 2.0, 8.0]
```

这能保护 C1/C2 小类，但也可能让 C3/C4 过度偏向召回，制造假阳性。A4b 已经证明，只要在 C3/C4 上加入 20% B0，Private 就能从纯 B4 的 `0.86047` 拉到 `0.86430`。这说明 C3/C4 的主要问题是校准和 FP 控制。

提高 BCE 比重、降低 C3/C4 `pos_weight`，比直接换 FocalDice 更符合当前证据。

### 增强策略

R1 阶段不要增强得更激进，建议反而略微收敛几何增强：

1. 降低 rotate limit，例如从 15 度降到 5 度。
2. 降低或关闭 ElasticTransform。
3. 保留 brightness/contrast/gamma。
4. 保留轻量 noise/blur。
5. 暂不引入 MixUp/CutMix/GridMask 作为主线。

原因是当前问题不是召回不足，而是高阈值下仍存在 C3/C4 假阳性。强几何增强可能提高鲁棒性，但也可能放大校准噪声。

### 成功标准

R1 成功不一定表现为 0.5 hard dice 大幅提升。更重要的是：

1. C3/C4 负样本误报减少。
2. 高阈值下 C3/C4 per-class dice 提升。
3. C1/C2 不明显掉点。
4. Kaggle 单 B4 Private 从 `0.86047` 提升到 `0.865+`。

## R2：B4-v2 从头重训

### 什么时候做

如果 R0 和 R1 都没有明显收益，再启动从头重训。

不建议只把当前配置的 `epochs` 改成 80-100 后直接重跑。当前训练在 epoch 28 左右达到全局 hard dice 峰值，后续 train dice 继续上涨但 val dice 震荡，说明问题不只是欠拟合。

此外，当前配置文件中虽然写了：

```text
scheduler: cosine
warmup_epochs: 5
```

但训练器实际固定使用 `CosineAnnealingLR(T_max=50)`，warmup 尚未真正接入。因此，如果要训练 80-100 epoch，需要先让 scheduler 与总 epoch 对齐。

### 推荐配置

```text
model: UNet++ + EfficientNet-B4
loss: Dice + BCEWithLogits(pos_weight)
epochs: 80
early_stopping_patience: 15 到 20
scheduler: CosineAnnealingLR(T_max=epochs) 或 OneCycleLR
warmup: 如启用，需真正接入训练器
batch_size: 2
grad_accumulation: 8
use_amp: true
```

建议加入：

1. EMA 或 SWA/checkpoint averaging。
2. class-aware sampler，提高 C1/C2/C4 图像出现频率。
3. 保持一定负样本比例，避免模型只学正样本召回。
4. 使用后处理后的验证指标选择 checkpoint，而不是只看 0.5 hard dice。

### 数据采样建议

当前类别分布非常不均衡：

| Class | Total annotations |
|-------|-------------------|
| C1 | 897 |
| C2 | 247 |
| C3 | 5150 |
| C4 | 801 |

C2 极少，C1/C4 也明显少于 C3。因此从头重训时，class-aware sampling 比单纯增加 loss 权重更稳。

推荐采样目标：

1. 保证 C2 样本更频繁进入 batch。
2. C1/C4 适度上采样。
3. C3 不继续过度上采样。
4. 负样本保留，但比例不要过高。

## R3：辅助分类 Gate

如果 B4-v2 仍然卡在 `0.865` 附近，可以考虑给 B4 增加 image-level class presence head。

思路：

1. segmentation head 输出 mask。
2. classification head 输出每张图每个类别是否存在。
3. 推理时如果某类 classification probability 低于阈值，则直接清空该类 mask。

该方案对减少空图和背景误报通常有效，尤其适合当前这种需要极高 mask 阈值的数据集。

但它会增加训练和推理复杂度，所以不建议放在第一轮。

## 暂不推荐作为第一主线的方案

### 1. FocalDiceLoss

不建议第一轮直接换成 FocalDiceLoss。

原因：

1. 之前已经观察到 `Focal + Dice + Boundary` 有类别崩溃迹象。
2. 当前 `Dice+BCE(pos_weight)` 已经证明四类都能学起来。
3. Focal 类 loss 可能进一步改变校准，不一定能解决高阈值假阳性问题。

可以作为 R2/R3 之后的 ablation，但不应替代稳定主线。

### 2. Tversky Loss

Tversky 可以调节 FP/FN 权重，理论上适合当前问题。但建议只在明确目标下尝试：

1. C3/C4 提高 FP 惩罚。
2. C1/C2 保护 recall。
3. 不要同时叠加强增强、boundary、focal、scheduler 大改。

否则一旦结果变差，很难判断是 loss、增强还是学习率策略导致。

### 3. EfficientNet-B5

B5 不是第一优先级。

原因：

1. 当前 B4 不是容量明显不足，而是 C3/C4 校准不稳。
2. 更大模型可能进一步提高召回和假阳性。
3. Jetson 显存和训练时间成本更高。

只有在 B4-v2 已经校准稳定后，才建议考虑 B5。

### 4. MixUp / CutMix / GridMask

这些增强可以做，但不建议第一轮作为主线。

原因：

1. 钢铁缺陷有大量细长、小面积 mask。
2. Cutout/GridMask 可能遮挡真实缺陷但 mask 仍保留，制造标签噪声。
3. segmentation 版本 MixUp/CutMix 需要 image 和 mask 严格同步，否则容易破坏监督信号。
4. 当前主要问题是 C3/C4 假阳性，不是单纯泛化不足。

## 推荐实验顺序

### 第一步：R0 Checkpoint Sweep

优先检查现有 epoch 24-38：

```text
checkpoint_epoch_24.pth
...
checkpoint_epoch_38.pth
```

比较：

1. 高阈值验证 Dice。
2. per-class Dice。
3. C3/C4 false positive。
4. 负样本误报。
5. mask 数量分布。

### 第二步：R1 Calibration Fine-tune

优先跑 2 组：

| 实验 | Init | dice/bce | pos_weights | 目标 |
|------|------|----------|-------------|------|
| R1a | best 或 epoch 38 | 0.3/0.7 | [10,50,1,4] | 强化 C3/C4 保守性 |
| R1b | best 或 epoch 38 | 0.4/0.6 | [8,40,1.5,5] | 较温和校准 |

建议先每组跑 10-15 epoch，观察是否比原 B4 更稳。

### 第三步：R2 Full Retrain

如果 R1 无收益，再跑完整 B4-v2：

1. scheduler 对齐 80 epoch。
2. patience 提到 15-20。
3. 加 class-aware sampler。
4. 使用高阈值验证指标辅助 checkpoint selection。

### 第四步：二线实验

最后再考虑：

1. Tversky。
2. FocalDice。
3. B5。
4. classification gate。
5. MixUp/CutMix/GridMask。

## 最终结论

下一轮 B4 的目标不是更强召回，而是更强校准。

最值得优先尝试的路线是：

```text
R0 checkpoint sweep
-> R1 B4 calibration fine-tune
-> R2 scheduler/sampler 修正后的 B4-v2 full retrain
-> R3 classification gate 或其他二线实验
```

一句话总结：

> 不要训练一个更猛的 B4，要训练一个更会克制 C3/C4 假阳性的 B4。
