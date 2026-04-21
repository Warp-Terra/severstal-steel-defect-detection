# B4-v2a 从头重训方案

## 背景

`R1a` 和 `R1b` 的结果已经说明：

1. 在现有 `B4` checkpoint 基础上做低学习率校准微调，收益有限。
2. `R1a` 过强，训练很快到顶，没有带来实质提升。
3. `R1b` 更健康，但也只是接近原始 `B4`，没有明显突破原模型上限。
4. 这意味着当前问题不太像“最后几轮没调好”，而更像“整套训练方式已经把模型带到了一个固定上限”。

因此，下一步主线不再是继续微调旧 checkpoint，而是启动一版真正的从头重训：`B4-v2a`。

---

## 目标

`B4-v2a` 的目标不是训练一个更激进的模型，而是训练一个：

1. 类别学习更均衡
2. 高阈值下更稳定
3. C3/C4 假阳性更少
4. 更适合最终 Kaggle 提交逻辑

期望结果：

1. 单模型稳定超过当前 `B4` 的 `0.86047`
2. 争取单模型进入 `0.865+`
3. 理想目标为 `0.870+`

---

## 核心思路

`B4-v2a` 的主线非常明确：

```text
保持模型和 loss 基本不变
+ 改 sampler
+ 改训练时长和 scheduler
+ 改 checkpoint 选择方式
```

也就是说，重点不是继续修改 loss，而是修改：

1. 模型训练时看到了什么数据
2. 模型训练的节奏
3. 最终如何选出用于部署和提交的 checkpoint

---

## B4-v2a 的主线配置

### 保持不变的部分

以下内容在 `B4-v2a` 第一版中保持不变：

1. 模型：`UNet++ + EfficientNet-B4`
2. 损失函数：`Dice + BCEWithLogits(pos_weight)`
3. 仍然使用当前的多类分割框架
4. 仍然保留后续高阈值推理和 `min_size` 后处理逻辑

### 暂时不做的事情

第一版 `B4-v2a` 暂时不引入：

1. `Focal Loss`
2. `Boundary Loss`
3. `EfficientNet-B5`
4. `classification gate`
5. `MixUp / CutMix / GridMask`
6. 大幅增强策略改造

原因很简单：先把变量压少，优先验证“训练方式改造”本身能否带来提升。

---

## 改动一：加入 class-aware sampler

### 为什么要改 sampler

当前类别分布高度不均衡：

| Class | 标注数 |
|-------|--------|
| C1 | 897 |
| C2 | 247 |
| C3 | 5150 |
| C4 | 801 |

其中：

1. `C2` 极少
2. `C1/C4` 明显少于 `C3`
3. 目前主要依赖 `pos_weight` 解决不平衡

这会带来一个问题：

> 模型学会“宁可多报，也别漏掉”，这会加重高置信度假阳性。

因此，`B4-v2a` 第一优先级不是继续调 loss，而是让模型训练时更合理地暴露稀有类样本。

### sampler 的作用

`sampler` 不是改 loss，而是改“哪些图更常进入 batch”。

可以理解为：

1. `pos_weight` 是在损失函数上加力
2. `sampler` 是在数据输入阶段加力

相比只靠 `pos_weight` 硬拉，`sampler` 更自然，也更容易让模型学到稳定表示。

### 第一版采样规则

按图像中是否包含某类缺陷来给图像一个采样权重。

建议的第一版权重：

```text
默认权重: 1.0
包含 C1: 1.5
包含 C4: 1.5
包含 C2: 3.0
```

图像最终采样权重使用：

```text
image_weight = max(该图包含类别对应的权重)
```

示例：

1. 只含 `C3` 的图：`1.0`
2. 负样本图：`1.0`
3. 含 `C1` 的图：`1.5`
4. 含 `C4` 的图：`1.5`
5. 含 `C2` 的图：`3.0`
6. 同时含 `C1 + C2` 的图：`3.0`

### 第一版采样原则

1. 不要把规则设计得过于复杂
2. 先让 `C2` 更多进入训练
3. 让 `C1/C4` 稍微增加暴露频率
4. 不额外强化 `C3`
5. 保留负样本，但不人为放大负样本权重

---

## 改动二：重新设计训练节奏

### 为什么要改

当前训练器虽然配置里写了 `scheduler` 和 `warmup`，但实际训练节奏仍然比较接近旧版 `B4` 训练逻辑。

如果 `B4-v2a` 引入了新 sampler，训练数据分布就已经变化了，那么：

1. epoch 数量
2. scheduler 周期
3. 早停耐心值

也需要一起调整，否则很容易：

1. 前期收敛不稳
2. 中期还没学够就提前衰减
3. 后期又过早早停

### 第一版推荐训练参数

```text
epochs: 80
early_stopping_patience: 15
learning_rate: 2e-4
weight_decay: 0.01
batch_size: 2
grad_accumulation: 8
use_amp: true
scheduler: cosine
T_max: 80
```

### warmup

如果实现成本不高，可以加入：

```text
warmup_epochs: 3 到 5
```

但如果当前代码还没有真正接入 warmup，第一版也可以先不加，只要确保：

```text
CosineAnnealingLR 的 T_max 跟总 epochs 对齐
```

---

## 改动三：checkpoint 选择方式改造

### 当前问题

当前训练时选 best checkpoint 的标准更偏向：

```text
0.5 threshold 下的 val hard dice
```

但部署和提交时真正使用的是：

```text
0.99 / 0.999 高阈值 + min_size 后处理
```

这会导致：

1. 训练时选出来的 best model
2. 不一定是最终提交时最好的 model

### B4-v2a 的策略

训练时照常保存每个 epoch 的 checkpoint。

训练完成后，不直接相信：

```text
best_model.pth
```

而是做一轮 **checkpoint sweep**。

### 推荐 sweep 的 checkpoint

第一版推荐优先评估：

```text
checkpoint_epoch_25.pth
checkpoint_epoch_35.pth
checkpoint_epoch_45.pth
checkpoint_epoch_55.pth
checkpoint_epoch_65.pth
checkpoint_epoch_75.pth
best_model.pth
```

### sweep 关注指标

不是只看 0.5 hard dice，而是重点看：

1. 高阈值下的整体 Dice
2. 每类 Dice
3. 负样本误报数量
4. C3/C4 假阳性情况
5. 预测 mask 数量分布

### 核心原则

> `B4-v2a` 最终用于 Kaggle 的 checkpoint，不一定是训练器自动保存的 `best_model.pth`。

---

## B4-v2a 第一版推荐配置

### 模型

```text
name: unetplusplus
encoder: efficientnet-b4
encoder_weights: imagenet
classes: 4
```

### loss

第一版先保持原有主线：

```text
type: dice_bce
dice_weight: 0.5
bce_weight: 0.5
pos_weights: [10.0, 50.0, 2.0, 8.0]
use_boundary: false
```

注意：

`B4-v2a` 第一版的重点不是先改 loss，而是先验证：

1. sampler
2. scheduler
3. checkpoint 选择方式

是否已经足够带来提升。

---

## 训练命令

`B4-v2a` 第一版配置文件：

```text
configs/train_unetpp_b4_v2a.json
```

当前代码已经就绪，可以直接启动训练。

训练命令：

```bash
python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4_v2a.json \
    --device cuda
```

推荐启动前先确认：

1. `train_images/` 路径在当前机器可读
2. `data/splits/train_split.csv` 与 `data/splits/val_split.csv` 已同步
3. 输出目录有足够空间保存 80 个 epoch 的 checkpoints

后台训练版本：

```bash
mkdir -p outputs/unetpp_b4_v2a
nohup python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4_v2a.json \
    --device cuda \
    > outputs/unetpp_b4_v2a/train.log 2>&1 &
```

启动后日志文件：

```text
outputs/unetpp_b4_v2a/train.log
```

### 当前训练中的已知 review 项

在 `B4-v2a` 代码落地后，又收到一轮代码 review。当前结论如下：

1. **当前这轮 `B4-v2a` from-scratch 训练不需要停止**
2. review 中最重要的问题是：`resume` 时 `scheduler` 的 `T_max` 会被旧 checkpoint 覆盖
3. 该问题影响“恢复训练 / 改配置后继续训练”的场景
4. **不影响当前这种从头启动的 `B4-v2a` 训练**
5. 另一个值得修复的问题是空字符串 `RLE` 会被误判为类别存在，但当前 `train_split.csv` / `val_split.csv` 中未发现该数据形态

因此当前策略是：

```text
本轮训练继续跑完
+ 训练结束后再修复 review 中的高优先级问题
```

### 训练后优先修复清单

1. `resume` 时校验并修正 `scheduler.T_max`
2. 空字符串 `RLE` 的防御性过滤
3. `warmup_epochs` 配置与实现对齐
4. `torch.load(..., weights_only=False)` 的兼容写法

### B4-v2a 实际训练结果

`B4-v2a` 第一版已经完成一次从头训练，结果如下：

1. `epoch 30` 触发早停（`patience=15`）
2. 最佳验证 `Hard Dice = 0.7583`
3. 代表性后段 checkpoint 中，`epoch 29` 为：
   - `Hard Dice = 0.7582`
   - `Soft Dice (global) = 0.7329`
   - `Mean Soft Dice = 0.6313`
4. 对比原始 `B4 epoch 38`：
   - `Hard Dice = 0.7606`
   - `Soft Dice (global) = 0.7411`
   - `Mean Soft Dice = 0.6537`

结论：

```text
B4-v2a 第一版未能超过原始 B4
+ 不是“训练还不够久”
+ 而是当前这套 sampler + 原始大 pos_weight 的组合没有带来正向增益
```

当前判断：

1. `class-aware sampler` 与原始 `pos_weights=[10, 50, 2, 8]` 叠加后，存在“双重补偿过头”的风险
2. 这次实验没有证明“长训练 + 当前 sampler”能提升模型上限
3. `scheduler/epochs` 不是本轮失败的主要矛盾

---

## 已实施内容

`B4-v2a` 第一版已经完成以下实现：

### 必改

1. `src/data/` 中增加或接入 class-aware sampler 逻辑
2. `src/training/train_unetpp.py` 支持使用 sampler 创建 train loader
3. `src/training/trainer_unetpp.py` 让 scheduler 的周期与配置中的 epoch 对齐
4. 新增配置文件：
   - `configs/train_unetpp_b4_v2a.json`

### 建议补充

1. 为 sampler 增加回归测试
2. 为训练入口增加配置校验
3. 为 checkpoint sweep 记录结果表

---

## 第一版成功标准

如果 `B4-v2a` 成功，应该看到以下至少一部分信号：

1. 本地高阈值验证优于当前原始 `B4`
2. `C3/C4` 假阳性减少
3. `C2` 不再靠极端 `pos_weight` 才勉强维持
4. 单模型 Kaggle Private 超过 `0.86047`
5. 理想情况下达到 `0.865+`

### 实际结果判定

本轮 `B4-v2a` 未达到上述成功标准。

更准确地说：

1. 本地指标没有超过原始 `B4`
2. `Soft Dice` 和 `Mean Soft Dice` 也没有体现出更健康的整体质量
3. 因此该方案不能直接进入下一轮 Kaggle 主提交流程

---

## 如果 B4-v2a 第一版仍不够好

如果 `B4-v2a` 第一版仍没有明显突破，再进入下一阶段：

1. 先做一个小规模 checkpoint sanity sweep：
   - 原始 `B4 epoch 28`
   - 原始 `B4 epoch 38`
   - `B4-v2a best_model`
   - `B4-v2a epoch 29`
2. 然后进入 `B4-v2b`
3. `B4-v2b` 的第一优先级不是继续加大力度，而是**降低 sampler 强度**
4. 推荐先试更温和的 sampler：
   - `class_weights = [1.2, 2.0, 1.0, 1.2]`
5. 其余配置尽量少动，先验证本轮失败是否主要来自 sampler 与大 `pos_weight` 的叠加过补偿

也就是说，`B4-v2a` 的定位是：

> 先用最稳、最可解释的方法，验证训练流程改造能否突破当前 B4 上限。

---

## 最终结论

`B4-v2a` 的训练哲学不是：

> 用更复杂的 loss 去强行纠正模型

而是：

> 让模型在更合理的数据暴露、更合理的训练节奏和更合理的 checkpoint 选择方式下重新学习。

一句话总结：

> `B4-v2a` 第一版已经完成验证，但结果为负；下一步不是继续同配置重跑，而是做小规模 sanity sweep，然后进入更温和的 `B4-v2b`。
