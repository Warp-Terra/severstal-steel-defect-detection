# 项目状态报告

**最后更新**: 2026-04-14  
**当前阶段**: Phase 5 进行中（B4 Kaggle 出分 Private 0.860，超过 B0 的 0.851，开始 B0+B4 集成实验，目标 0.88-0.90）

---

## 总体进度

```
Phase 1: 数据管道          [██████████] 100% ✅
Phase 2: 基线模型训练      [██████████] 100% ✅ (Private 0.64072)
Phase 3: 基线优化          [██████████] 100% ✅ (Private 0.664 → 0.851, +0.187)
Phase 4: 新模型训练        [██████████] 100% ✅ (UNet++ B4 Private 0.860, 超过 B0)
Phase 5: 模型集成          [████░░░░░░] 40%  (A2 达到 Private 0.863，超过 B4 单模型 0.860，目标 0.90)
```

---

## 当前状态

### Kaggle Leaderboard 结果

| 提交版本 | Public | Private | 提升 | 配置 |
|----------|--------|---------|------|------|
| v1 基线 | 0.68815 | 0.64072 | - | 无TTA, 阈值0.5 |
| v2 TTA | 0.70371 | 0.66397 | +0.023 | TTA启用, 阈值0.5 |
| v3 阈值0.99 | 0.85199 | 0.809 | +0.145 | 统一阈值0.99 |
| v4 阈值0.999 | 0.86783 | 0.84307 | +0.179 | [0.999,0.999,0.995,0.995] |
| v5 优化阈值 | 0.872 | 0.84346 | +0.179 | [0.999,0.999,0.99,0.99] |
| **v6 当前最佳** | **0.877** | **0.851** | **+0.187** | B0 阈值+[50,80]过滤 |
| v7 B4 初始 | 0.799 | 0.735 | -0.116 | B4 阈值0.7 |
| v8 B4 统一0.99 | 0.863 | 0.826 | -0.025 | B4 统一阈值0.99 |
| **v9 B4 当前最佳** | **0.881** | **0.860** | **+0.009** | B4 [0.999,0.999,0.99,0.99]+[50,80]过滤 |
| v10 E1 集成 | 0.877 | 0.849 | -0.011 | Ensemble 0.5/0.5 + 统一阈值 0.99 |
| v11 E1b 集成 | 0.867 | 0.823 | -0.037 | Ensemble 0.5/0.5 + 统一阈值 0.95 |
| v12 A0 硬切换 | 0.877 | **0.855** | +0.004 | C1/C2=B4, C3/C4=B0, 阈值 0.999/0.99 |
| v13 A1 硬切换 | 0.877 | **0.854** | +0.003 | 同上，min_size 放宽到 30/50 |
| **v14 A2 混合** | **0.881** | **0.863** | **+0.003** | C1/C2=B4, C3/C4=0.6B0+0.4B4 |
| v15 A3a 混合 | 0.881 | 0.863 | +0.000 | C1/C2=B4, C3/C4=0.5B0+0.5B4 |
| v16 A3b 混合 | 0.881 | 0.862 | -0.001 | C1/C2=B4, C3/C4=0.7B0+0.3B4 |
| **v17 A3c 混合** | **0.882** | **0.864** | **+0.001** | C1/C2=B4, C3/C4=0.4B0+0.6B4 |
| v18 A4a 混合 | 0.882 | 0.864 | +0.000 | C1/C2=B4, C3/C4=0.3B0+0.7B4 |
| **v19 A4b 混合** | **0.882** | **0.864** | **+0.000** | C1/C2=B4, C3/C4=0.2B0+0.8B4 |
| v20 A4c 纯 B4 | 0.881 | 0.860 | -0.004 | C1/C2=B4, C3/C4=纯 B4 |

**核心发现**:
- 基线模型（B0）已优化至极限，累计提升 **+0.187**（0.664→0.851）
- **B4 正式超过 B0**：Private 0.860 > 0.851，且 Class 1/2 是真实学到的（Dice 0.60+）
- **全局概率平均 Ensemble 彻底失败**：无论是 0.99 还是 0.95 阈值，结果都比 B4 单独差
- **硬切换 Ensemble 初步有效**：A0 达到 Private 0.855，超过 B0 (0.851)，但还没超过 B4 (0.860)
- **min_size 放宽无益**：A1 (30/50) 比 A0 (50/80) 还略差 0.001，说明 B4 的 C1/2 小目标要么已经是真阳性，要么 false positive 被正确过滤了
- **A2 混合策略突破天花板**：C1/C2 纯 B4 + C3/C4 0.6B0/0.4B4 达到 **Private 0.863**，超过 B4 单模型 0.860
- **A4 权重搜索完成，发现精确甜点**：A4b (0.2B0+0.8B4) 达到 **Private 0.86430**，为当前 B0+B4 ensemble 最佳
- **纯 B4 断崖下跌**：A4c (纯 B4) 只有 0.86047，证明 B0 在 C3/C4 上的作用不是"信号"而是"校准辅助剂"——少量 B0 (20%) 能修剪 B4 的假阳性
- **ensemble 天花板已现**：从 A3c (0.86370) → A4b (0.86430) 的边际收益仅 0.0006，进一步微调空间极小
- 下一步：**判定 ensemble 天花板约为 0.8643，停止 ensemble 搜索，启动 B4 重训练**

---

## 已完成

### Phase 1: 数据管道
- [x] RLE 编解码工具（列优先方向修复）
- [x] SteelDataset 类（多类别、负样本支持）
- [x] 数据划分（8:2，含 15% 负样本）

### Phase 2: 基线模型训练
- [x] U-Net + EfficientNet-B0 实现
- [x] Trainer 类（AMP、梯度累积、早停）
- [x] 关键 Bug 修复（RLE、Dice、Loss）
- [x] 基线模型训练完成（37 epoch，Dice 0.7804）

### Phase 3: 基线模型优化（已完成）
- [x] TTA集成（水平翻转）→ Private 0.687 (+0.023)
- [x] 阈值调优（0.99-0.999）→ Private 0.843 (+0.156)
- [x] 小区域过滤（50/80）→ Private 0.851 (+0.008)
- [x] **Phase 3 总计**: 0.664 → 0.851 (+0.187)

---

## 当前任务（Phase 4）

### Phase 4: 新模型训练（UNet++ B4）

**目标**: Private Score 0.88-0.90，解决模型校准问题

**训练结果** (Jetson AGX Orin, 2026-04-14):

| 指标 | 数值 | 说明 |
|------|------|------|
| 训练轮数 | 38 / 50 | 早停触发 (patience=10) |
| 最佳验证 Dice | **0.7675** | Epoch 28 达到 |
| 最终验证 Hard Dice | 0.7606 | Epoch 38 |
| 最终验证 Loss | 0.4490 | - |
| 训练速度 | ~2.66 it/s | 约 19分37秒/epoch |

**各类别 Hard Dice (Epoch 38)**:
- Class 1: 0.5954
- Class 2: 0.6178
- Class 3: 0.7609
- Class 4: 0.7867

**与基线对比**:
- B0 本地验证 Dice: 0.7804，但需 0.999 阈值才能在 Kaggle 达 0.851
- B4 本地验证 Dice: 0.7675（略低），但校准可能更好，待 Kaggle 验证
- B4 的 Class 1/2 Dice 明显高于 B0（B0 对这些类几乎全 0 预测）

**核心改进**:

| 组件 | 基线 (B0) | 新模型 (B4) | 改进点 |
|------|-----------|-------------|--------|
| 编码器 | EfficientNet-B0 (625万) | **EfficientNet-B4 (1900万)** | 3倍参数量 |
| 解码器 | UNet | **UNet++** | 嵌套跳跃连接 |
| Loss | BCE + Dice (pos_weight) | **Dice + BCE (pos_weight)** | 保持基线思想，架构升级 |
| learning_rate | 0.0004 | **0.0002** | 小 batch 稳定训练 |
| weight_decay | 0.01 | **0.01** | 与基线一致，加强正则 |

**执行步骤**:

1. [x] 创建配置 `configs/train_unetpp_b4.json` ✅
2. [x] 创建 `src/models/unetpp.py` UNet++ 独立实现 ✅
3. [x] 实现 `src/training/losses.py` (Focal Loss + 边界加权) ✅
4. [x] 创建 `src/training/trainer_unetpp.py` 专用 Trainer ✅
5. [x] 修复关键 Bug (梯度累积、Boundary Loss、早停状态) ✅
6. [x] 项目结构清理 (删除部署文件、整理 docs/) ✅
7. [x] 同步到 Jetson 并启动训练 ✅
8. [x] 训练完成，最佳 Dice 0.7675 ✅
9. [x] TorchScript 导出完成 (`best_model_scripted.pt`) ✅
10. [x] Kaggle Notebook 创建并正常运行 ✅
11. [x] Kaggle 阈值调优完成，最佳 Private 0.860 ✅

**B4 Kaggle 实验结果**:

| 实验 | 阈值 | min_size | Public | Private | 结论 |
|------|------|----------|--------|---------|------|
| B4-0.7 | 0.7 | 30/50 | 0.799 | 0.735 | 阈值太低，假阳性过多 |
| B4-0.99 | 0.99 | 30/50 | 0.863 | 0.826 | 仍需高阈值 |
| **B4-最优** | [0.999,0.999,0.99,0.99] | 50/80 | **0.881** | **0.860** | 超过 B0 0.851 |

**关键结论**:
- B4 Private 0.860 超过 B0 (0.851)，Phase 4 基本目标达成
- B4 Class 1/2 真实学到，与 B0 形成互补
- 校准问题依然存在，需要 0.999 高阈值

---

### Phase 5: 模型集成（进行中）

**目标**: Private Score 0.88-0.90

**策略**（基于 Codex 分析）:
1. **概率平均集成**：`p_ensemble = w_b0 * p_b0 + w_b4 * p_b4`
2. **逐类加权**：Class 1/2 偏 B4，Class 3/4 偏 B0
3. **单独阈值和 min_size 搜索**：集成后概率分布改变，最优阈值不再是 0.999
4. **先测天花板，再决定是否重训 B4**

**集成实验结果**:

| 实验 | 策略 | 阈值 | Public | Private | 结论 |
|------|------|------|--------|---------|------|
| E1 | 0.5/0.5 | 0.99 | 0.877 | **0.849** | ❌ 比 B4 单独 (0.860) 还差 |
| E1b | 0.5/0.5 | 0.95 | 0.867 | **0.823** | ❌ **更差**，全局平均失败 |
| **A0** | 硬切换 | 0.999/0.99 | 0.877 | **0.855** | ✅ **超过 B0**，routing 有效 |
| A1 | 硬切换 | 0.999/0.99 | 0.877 | **0.854** | ⚠️ min_size 放宽无益 |
| **A2** | 混合 | 0.999/0.99 | 0.881 | **0.863** | ✅ **超过 B4 单模型**，C3/C4 混合有效 |
| A3a | 混合 | 0.999/0.99 | 0.881 | **0.863** | C3/C4 0.5/0.5 |
| A3b | 混合 | 0.999/0.99 | 0.881 | **0.862** | C3/C4 0.7/0.3 |
| A3c | 混合 | 0.999/0.99 | 0.882 | **0.864** | C3/C4 0.4/0.6 |
| A4a | 混合 | 0.999/0.99 | 0.882 | **0.864** | C3/C4 0.3B0+0.7B4 |
| **A4b** | 混合 | 0.999/0.99 | 0.882 | **0.864** | ✅ **C3/C4 0.2B0+0.8B4 当前最佳** |
| A4c | 纯 B4 | 0.999/0.99 | 0.881 | **0.860** | 纯 B4 断崖下跌 |

**E1/E1b 失败原因**：全局概率平均对 C1/C2 是灾难性的，B0 的噪声把 B4 的优势稀释到 ~0.45。

**A0/A1/A2/A3/A4 洞察**：
- **硬切换有效**：A0 (0.855) 超过 B0 (0.851)，证明 routing 思路正确
- **min_size 放宽无益**：A1 (30/50) 反而比 A0 (50/80) 低 0.001
- **A2 混合策略突破天花板**：C1/C2 纯 B4 + C3/C4 0.6B0/0.4B4 达到 **Private 0.863**，超过 B4 单模型 0.860
- **A3/A4 揭示精确甜点**：C3/C4 上 B4 权重越高越好，但**不是越高越好**：
  - 0.3B4 (A3b) → 0.862 ❌
  - 0.4B4 (A2) → 0.863
  - 0.5B4 (A3a) → 0.863
  - 0.6B4 (A3c) → 0.864
  - 0.7B4 (A4a) → 0.864
  - **0.8B4 (A4b) → 0.86430** ✅ **最佳**
  - **1.0B4 (A4c) → 0.86047** ❌ **断崖下跌**
- **B0 在 C3/C4 上的作用**：不是"强信号"，而是"校准辅助剂"——少量 B0 (20%) 能修剪 B4 的假阳性，又不伤及真阳性

**下一步实验**：
1. [x] A0 硬切换 baseline → **0.855** ✅
2. [x] A1 硬切换 + 放宽 min_size → **0.854** ✅
3. [x] **A2：C1/C2=B4, C3/C4=0.6*B0+0.4*B4** → **0.863** ✅
4. [x] **A3/A4：C3/C4 权重精细搜索** → **A4b 0.86430 当前最佳** ✅
5. [x] **停止 ensemble 微调，完成 B4 R1 校准微调验证** ✅
6. [x] **完成 B4-v2a 从头重训并判定结果为负** ✅
7. [ ] **做 B4-v2a / 原始 B4 的小规模 checkpoint sanity sweep** 🎯
8. [x] **完成 B4-v2b 配置与命令准备** ✅
9. [ ] **启动 B4-v2b（降低 sampler 强度）** 🎯

**下一步**:
1. **判定 ensemble 天花板约为 0.8643**，继续微调旧 B4 checkpoint 的边际收益已经很小
2. **R1 结论**：`R1a` 过强，`R1b` 更健康但仍未明显超过原始 B4，上限仍受训练流程本身限制
3. **B4-v2a 结果**：从头重训在 `epoch 30` 早停，最佳验证 `Hard Dice = 0.7583`，未超过原始 `B4 epoch 38` 的 `0.7606`
4. **当前判断**：`class-aware sampler` 与原始 `pos_weights=[10, 50, 2, 8]` 叠加后，存在过补偿风险；这次结果不支持继续沿用同配置
5. **B4-v2a 启动命令保留如下，便于追溯实验来源**：
   ```bash
   python3 -m src.training.train_unetpp \
       --config configs/train_unetpp_b4_v2a.json \
       --device cuda
   ```
6. 后台训练命令：
   ```bash
   mkdir -p outputs/unetpp_b4_v2a
   nohup python3 -m src.training.train_unetpp \
       --config configs/train_unetpp_b4_v2a.json \
       --device cuda \
       > outputs/unetpp_b4_v2a/train.log 2>&1 &
   ```
7. **B4-v2b 配置已完成**：`configs/train_unetpp_b4_v2b.json`
8. **B4-v2b 启动命令**：
   ```bash
   python3 -m src.training.train_unetpp \
       --config configs/train_unetpp_b4_v2b.json \
       --device cuda
   ```
9. **当前主线**：先做小规模 checkpoint sanity sweep，然后启动更温和的 `B4-v2b`

### B4-v2b Orin 更新清单

如果 Orin 已经同步过 `B4-v2a` 训练代码，这次最少只需要更新：

```text
configs/train_unetpp_b4_v2b.json
```

如果 Orin 还没有同步过 `B4-v2a` 相关训练代码，则最少需要一起更新：

```text
src/data/dataset.py
src/data/sampler.py
src/data/__init__.py
src/training/train_unetpp.py
src/training/trainer_unetpp.py
configs/train_unetpp_b4_v2b.json
```

### B4-v2a 实际结果记录

`B4-v2a` 第一版从头训练的关键结果：

1. `epoch 30` 早停（`patience=15`）
2. 最佳验证 `Hard Dice = 0.7583`
3. `epoch 29`：
   - `Hard Dice = 0.7582`
   - `Soft Dice (global) = 0.7329`
   - `Mean Soft Dice = 0.6313`
4. 原始 `B4 epoch 38`：
   - `Hard Dice = 0.7606`
   - `Soft Dice (global) = 0.7411`
   - `Mean Soft Dice = 0.6537`

结论：

```text
B4-v2a 第一版未能超过原始 B4
+ 不是训练时长不够
+ 更像是 sampler 与大 pos_weight 叠加后过补偿
```

### 当前训练中的已知 review 项

在 `B4-v2a` 代码落地后，收到一轮针对训练代码的 review。当前处理结论如下：

1. **当前这轮 `B4-v2a` from-scratch 训练不需要停止**
2. review 中最重要的问题是：`resume` 时 `scheduler` 的 `T_max` 会被旧 checkpoint 覆盖
3. 该问题影响“断点续训 / 改配置后继续训练”的场景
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

---

## 关键问题修复记录

| 问题 | 严重程度 | 状态 | 修复文件 |
|------|----------|------|----------|
| RLE 解码方向错误 | Critical | 已修复 | `src/data/rle.py` |
| Dice 计算伪高分 | Critical | 已修复 | `src/training/trainer.py` |
| BCE Loss 权重错误 | High | 已修复 | `src/training/trainer.py` |
| 负样本未参与训练 | High | 已修复 | `notebooks/02_split_data.py` |
| pos_weight 广播错误 | Critical | 已修复 | `src/training/trainer.py` |
| 梯度累积整除崩溃 | 🔴 Critical | 已修复 | `src/training/trainer_unetpp.py` |
| Boundary Loss 广播错误 | 🔴 Critical | 已修复 | `src/training/losses.py` |
| 静默回退到 BCE | 🟡 High | 已修复 | `src/training/losses.py` |
| 早停状态丢失 | 🟡 High | 已修复 | `src/training/trainer_unetpp.py` |

---

## 项目结构变更（2026-04-13）

### 文件移动
- `SETUP.md` → `docs/SETUP.md`
- `DEVELOPMENT_LOG.md` → `docs/DEVELOPMENT_LOG.md`
- `STATUS.md` → `docs/STATUS.md`
- `plan.md` → `docs/plan.md`

### 删除的部署相关文件
- `DEPLOY_ORIN.md`, `UPLOAD_CHECKLIST.md`, `START_TRAINING.md`
- `steel-defect-orin-package.tar.gz` (~14MB)
- `docker/`, `trt_engines/`, `onnx_models/` (空目录)
- `src/deploy/`, `src/inference/` (空目录)

### 新增核心文件
- `src/models/unetpp.py` - UNet++ 独立实现
- `src/training/trainer_unetpp.py` - UNet++ 专用 Trainer
- `src/training/train_unetpp.py` - UNet++ 训练入口
- `src/training/losses.py` - 损失函数（Dice, Focal, BoundaryWeighted）
- `tests/test_losses.py` - 损失函数回归测试
- `tests/test_trainer_unetpp.py` - Trainer 回归测试
- `src/training/export_torchscript.py` - TorchScript 导出脚本
- `tests/test_export_torchscript.py` - TorchScript 导出测试
- `submission/kaggle_inference_unetpp_b4.ipynb` - UNet++ B4 Kaggle 推理 Notebook

### 代码质量
- 通过 Codex 代码审查，修复 5 个关键 Bug
- 新增回归测试，全部通过（20 passed）
- 更新 `.gitignore` 忽略 `.claude/` 和 `.reports/`

---

## 目标进展

| 阶段 | 目标 | 状态 | 实际结果 |
|------|------|------|----------|
| Phase 1 | 数据管道 | ✅ 完成 | - |
| Phase 2 | 基线模型 Private > 0.60 | ✅ 完成 | 0.641 |
| Phase 3 | 基线优化 Private > 0.85 | ✅ 完成 | **0.851** |
| **Phase 4** | 新模型 Private > 0.85 | ✅ 完成 | B4 Private 0.860，超过 B0 0.851 |
| **Phase 5** | 集成 Private > 0.90 | ⏳ 规划中 | - |

---

## 关键发现

1. **✅ TTA有效**: 带来+0.023提升
2. **🚀 阈值调优突破**: 极高阈值带来+0.179提升（0.99-0.999）
3. **🔍 模型校准问题**: 0.5-0.99区间几乎全是假阳性，需新模型解决
4. **✅ 小区域过滤**: +0.007，基线模型达上限
5. **当前最佳**: `[0.999,0.999,0.99,0.99]` + min_size 50/80 → **Private 0.851**
