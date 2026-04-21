# B4-v2b 训练方案

## 背景

`B4-v2a` 已经完成从头训练，但结果为负：

1. `epoch 30` 早停（`patience=15`）
2. 最佳验证 `Hard Dice = 0.7583`
3. 未超过原始 `B4 epoch 38` 的 `Hard Dice = 0.7606`
4. `Soft Dice (global)` 与 `Mean Soft Dice` 也没有体现出更健康的整体质量

当前判断不是“训练时长不够”，而是：

```text
class-aware sampler
+ 原始大 pos_weight
= 过补偿风险
```

因此，`B4-v2b` 的目标不是再开一条全新训练线，而是做一次**纠偏实验**。

---

## 核心思路

`B4-v2b` 只做一件主要事情：

```text
保留 B4-v2a 的训练框架
+ 明显降低 sampler 强度
```

也就是说：

1. 模型不变
2. loss 不变
3. 学习率不变
4. 训练时长不变
5. scheduler 不变
6. 只改 sampler

这样才能验证：

> `B4-v2a` 的失败，是否主要来自 sampler 与原始大 `pos_weight` 的叠加过补偿。

---

## 目标

`B4-v2b` 的目标不是直接追求大幅提分，而是先确认方向是否修正正确。

优先看这些信号：

1. 本地 `Hard Dice` 至少回到 `0.760` 附近
2. `Soft Dice (global)` 尽量接近原始 `B4` 的 `0.7411`
3. `Mean Soft Dice` 不要再像 `B4-v2a` 那样掉到 `0.63` 附近
4. `C2` 不崩
5. 高阈值下的假阳性不要比原始 `B4` 更重

---

## B4-v2b 参数方案

### 保持不变的部分

以下内容与 `B4-v2a` 保持一致：

#### 模型

```text
name: unetplusplus
encoder: efficientnet-b4
encoder_weights: imagenet
classes: 4
```

#### loss

```text
type: dice_bce
dice_weight: 0.5
bce_weight: 0.5
pos_weights: [10.0, 50.0, 2.0, 8.0]
use_boundary: false
```

#### 训练参数

```text
epochs: 80
batch_size: 2
learning_rate: 2e-4
weight_decay: 0.01
grad_accumulation: 8
use_amp: true
early_stopping_patience: 15
scheduler: cosine
scheduler_eta_min: 1e-6
warmup_epochs: 0
```

---

## 唯一主要改动：降低 sampler 强度

### B4-v2a 的 sampler

```text
default_weight: 1.0
class_weights: [1.5, 3.0, 1.0, 1.5]
mode: max
replacement: true
```

### B4-v2b 建议 sampler

```text
default_weight: 1.0
class_weights: [1.2, 2.0, 1.0, 1.2]
mode: max
replacement: true
```

### 这组权重的含义

1. 负样本和仅含 `C3` 的图：`1.0`
2. 含 `C1` 的图：`1.2`
3. 含 `C4` 的图：`1.2`
4. 含 `C2` 的图：`2.0`

核心意图：

1. 继续照顾 `C2`
2. 继续轻度照顾 `C1/C4`
3. 不再像 `B4-v2a` 那样明显抬高稀有类曝光
4. 给原始 `pos_weight` 留出作用空间，避免双重补偿过头

---

## 推荐配置草案

`B4-v2b` 建议新建配置文件：

```text
configs/train_unetpp_b4_v2b.json
```

推荐内容如下：

```json
{
  "model": {
    "name": "unetplusplus",
    "encoder": "efficientnet-b4",
    "encoder_weights": "imagenet",
    "in_channels": 3,
    "classes": 4,
    "activation": null
  },
  "loss": {
    "type": "dice_bce",
    "dice_weight": 0.5,
    "bce_weight": 0.5,
    "pos_weights": [10.0, 50.0, 2.0, 8.0],
    "use_boundary": false
  },
  "training": {
    "epochs": 80,
    "batch_size": 2,
    "learning_rate": 0.0002,
    "weight_decay": 0.01,
    "grad_accumulation": 8,
    "use_amp": true,
    "early_stopping_patience": 15,
    "scheduler": "cosine",
    "scheduler_eta_min": 0.000001,
    "warmup_epochs": 0
  },
  "data": {
    "train_split": "data/splits/train_split.csv",
    "val_split": "data/splits/val_split.csv",
    "train_images_dir": "train_images",
    "num_workers": 2,
    "pin_memory": false,
    "sampler": {
      "type": "class_aware",
      "default_weight": 1.0,
      "class_weights": [1.2, 2.0, 1.0, 1.2],
      "mode": "max",
      "replacement": true
    }
  },
  "output": {
    "checkpoint_dir": "outputs/unetpp_b4_v2b/checkpoints",
    "log_dir": "outputs/unetpp_b4_v2b/logs"
  }
}
```

---

## 训练命令

当前推荐直接使用：

```bash
python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4_v2b.json \
    --device cuda
```

后台训练版本：

```bash
mkdir -p outputs/unetpp_b4_v2b
nohup python3 -m src.training.train_unetpp \
    --config configs/train_unetpp_b4_v2b.json \
    --device cuda \
    > outputs/unetpp_b4_v2b/train.log 2>&1 &
```

日志文件：

```text
outputs/unetpp_b4_v2b/train.log
```

---

## Orin 更新清单

### 如果 Orin 已经同步过 B4-v2a 训练代码

这次最少只需要更新：

```text
configs/train_unetpp_b4_v2b.json
docs/B4_V2B_TRAINING_PLAN.md
```

其中：

1. `configs/train_unetpp_b4_v2b.json` 是真正跑训练必须的
2. `docs/B4_V2B_TRAINING_PLAN.md` 只是文档，可选同步

### 如果 Orin 还没有同步过 B4-v2a 相关训练代码

那最少需要同步：

```text
src/data/dataset.py
src/data/sampler.py
src/data/__init__.py
src/training/train_unetpp.py
src/training/trainer_unetpp.py
configs/train_unetpp_b4_v2b.json
```

可选再同步：

```text
docs/B4_V2B_TRAINING_PLAN.md
docs/B4_V2A_TRAINING_PLAN.md
docs/STATUS.md
docs/DEVELOPMENT_LOG.md
```

### Orin 启动前检查

1. `train_images/` 可读
2. `data/splits/train_split.csv` 与 `data/splits/val_split.csv` 已同步
3. `outputs/unetpp_b4_v2b/` 有足够空间
4. 当前环境里已经具备 `B4-v2a` 时代新增的 sampler 支持代码

---

## 训练后如何判断 B4-v2b 是否有效

不要只看 `best_model.pth`，至少同时检查：

1. `best_model.pth`
2. `checkpoint_epoch_20.pth`
3. `checkpoint_epoch_25.pth`
4. `checkpoint_epoch_30.pth`

并与原始 `B4` 的以下 checkpoint 做高阈值对照：

1. `checkpoint_epoch_28.pth`
2. `checkpoint_epoch_38.pth`

---

## 成功标准

如果 `B4-v2b` 是有效修正，应该看到以下至少一部分信号：

1. 本地 `Hard Dice` 回到或略高于原始 `B4`
2. `Soft Dice (global)` 明显好于 `B4-v2a`
3. `Mean Soft Dice` 明显好于 `B4-v2a`
4. 高阈值 sweep 下的假阳性不劣于原始 `B4`

如果这些信号依然没有出现，那么下一步就不该继续磨 sampler，而应转向：

1. `logit calibration`
2. `classification gate`
3. 或重新审视 `pos_weight` 本身

---

## 结论

`B4-v2b` 不是一次大改，而是一次**单变量纠偏实验**。

一句话总结：

> `B4-v2b` = 保持 `B4-v2a` 其余设置不变，只把 sampler 从 `[1.5, 3.0, 1.0, 1.5]` 降到 `[1.2, 2.0, 1.0, 1.2]`，验证 `B4-v2a` 是否因为过补偿而失败。
