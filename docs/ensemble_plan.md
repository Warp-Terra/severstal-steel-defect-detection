# Phase 5 集成实验执行计划

**日期**: 2026-04-14  
**目标**: B0 + B4 模型集成，冲击 Kaggle Private Score 0.88-0.90

---

## 第一步：创建集成 Notebook

**文件**: `submission/kaggle_ensemble_b0_b4.ipynb`

**核心功能**:
- 同时加载 B0 和 B4 两个 TorchScript 模型
- 支持全局概率平均（0.5/0.5）和逐类加权平均
- 支持独立的逐类阈值和 min_size 配置
- 复用现有 B4 notebook 的 RLE 编码、提交生成逻辑

**代码审查修复**（Codex）:
- 环境变量 `B0_MODEL_PATH` / `B4_MODEL_PATH` 可分别单独覆盖
- 双模型共享设备回退（避免一 GPU 一 CPU 的不一致）
- 移除错误的 legacy sample_submission 兼容逻辑
- 修复 JSON 字符串格式问题
- `discover_sample_submission_path()` 现在会优先标准 Severstal 格式，并自动忽略 legacy CSV

**当前 Kaggle 模型路径示例**:
- B0: `/kaggle/input/datasets/xuanyiliao/severstal-steel-defect-detection-dataset/best_model_scripted.pt`
- B4: `/kaggle/input/datasets/xuanyiliao/unetpp-b4-model/best_model_scripted.pt`

**运行注意**:
- 如果 notebook 已经在 Kaggle 中运行过旧版本代码，更新 `discover_sample_submission_path()` 后必须重新运行路径发现 cell
- `dense_submission_df = pd.DataFrame(results)` 不是 legacy sample submission 报错的根因；根因在前面的 sample submission 自动发现逻辑

---

## 第二步：Kaggle 实验顺序（严格按这个顺序）

### 已完成的实验

| 实验 | 配置 | Public | Private | 结论 |
|------|------|--------|---------|------|
| E1 | 全局 0.5/0.5，统一阈值 0.99 | 0.877 | **0.849** | ❌ 失败，低于 B4 单独 (0.860) |
| E1b | 全局 0.5/0.5，统一阈值 0.95 | 0.867 | **0.823** | ❌ **更失败**，全局平均对 C1/2 是灾难 |
| **A0** | 硬切换：C1/C2=B4, C3/C4=B0，阈值 0.999/0.99 | 0.877 | **0.855** | ✅ **超过 B0**，routing 有效 |
| A1 | 硬切换 + min_size 30/50 | 0.877 | **0.854** | ⚠️ 放宽 min_size **无益**，反而略降 |

**失败根因 - 数学死结**: B0 在 Class 1/2 上几乎为 0，与 B4 (0.90-0.95) 平均后只剩 **~0.45**。全局概率平均在此数据集上无法工作。

**A0/A1 洞察**:
- 硬切换有效：A0 (0.855) 超过 B0 (0.851)，证明 routing 思路正确
- min_size 放宽无益：A1 反而低 0.001，说明 A0 的 50/80 过滤已接近最优
- C3/C4 纯 B0 可能过于保守：B4 在 C3/C4 上可能也有价值

### 后续实验

| 实验 | 配置 | 目的 | 预期 Private |
|------|------|------|-------------|
| **A2** | `C1/C2=B4`, `C3/C4=0.6*B0+0.4*B4`，阈值 0.999/0.99 | 在 C3/C4 引入 B4 的补充信息 | 0.858+ |
| A3 | A2 + min_size 微调 | 释放更多小目标 | 0.860+ |

---

## 第三步：结果决策

- 如果 **A2/A3 达到 Private ≥ 0.88** → Phase 5 目标达成，可以停止
- 如果 **0.86-0.88** → 值得重训练一个更强的 B4 再做最终集成
- 如果 **≤ 0.855** → 说明当前 B0+B4 的天花板在 0.855 附近，**立即停止 ensemble，优先重训练 B4 单模型**（增强 + 更长 epoch），目标单模型冲 0.88+

---

## 附：当前模型成绩对比

| 模型 | Public | Private | 核心特征 |
|------|--------|---------|----------|
| UNet B0 | 0.877 | 0.851 | 擅长大面积缺陷 (Class 3/4)，Class 1/2 几乎为 0 |
| UNet++ B4 | 0.881 | 0.860 | 超过 B0，Class 1/2 真实学到 (Dice 0.60+) |
