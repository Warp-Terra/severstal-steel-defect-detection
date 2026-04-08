# Severstal 钢铁缺陷检测 - 开发日志

## 项目信息
- **硬件平台**: Jetson AGX Orin 32GB
- **数据集**: Kaggle - Severstal Steel Defect Detection
- **目标**: 钢铁表面缺陷语义分割

---

## Phase 1: 数据探索与预处理

### 2024-04-07 - Phase 1 启动

#### 行动 1.1: 项目结构创建
**执行**: 创建完整的项目目录结构
```
severstal-steel-defect-detection/
├── data/
│   ├── raw/              # 原始数据（软链接）
│   ├── processed/        # 预处理后数据
│   ├── splits/           # 训练/验证划分
│   └── masks/            # 解码后的掩码
├── notebooks/            # Jupyter notebooks
├── src/                  # 源代码
├── configs/              # 配置文件
├── checkpoints/          # 模型权重
└── ...
```
**状态**: ✅ 完成

---

#### 行动 1.2: RLE编解码工具开发
**执行**: 创建 `src/data/rle.py`
- `rle_decode()`: 将RLE字符串解码为二进制掩码
- `rle_encode()`: 将二进制掩码编码为RLE字符串
- `check_rle_validity()`: 验证RLE字符串有效性
- 支持空值处理（无缺陷情况）

**状态**: ✅ 完成

---

#### 行动 1.3: 数据集类开发
**执行**: 创建 `src/data/dataset.py`
- `SteelDataset`: PyTorch Dataset类
- 支持多类别掩码 (4 classes)
- 图像尺寸: 1600x256
- 集成albumentations数据增强

**状态**: ✅ 完成

---

#### 行动 1.4: 数据增强模块
**执行**: 创建 `src/data/transforms.py`
- 训练增强: 水平翻转、垂直翻转、旋转、亮度调整、弹性形变、模糊、噪声
- 验证增强: 仅归一化
- TTA支持

**状态**: ✅ 完成

---

#### 行动 1.5: 数据探索分析
**执行**: 运行 `notebooks/01_eda_simple.py`

**关键发现**:

| 指标 | 值 | 说明 |
|------|-----|------|
| 标注样本数 | 7,095 | CSV中记录数 |
| CSV中唯一图像 | 6,666 | 有标注的图像 |
| 实际图像文件 | 12,568 |  train_images目录 |
| 有缺陷图像 | 6,666 (100%) | CSV中所有图像都有至少一个缺陷 |
| 无缺陷图像 | 0 | 训练集中CSV记录的都是有缺陷的 |
| 图像尺寸 | 1600x256 | 所有图像尺寸一致 ✓ |
| 无效RLE | 0 | 所有RLE标注有效 ✓ |
| 损坏图像 | 0 | 检查的20张样本均正常 ✓ |

**类别分布严重不平衡**:
- Class 1: 897 样本 (12.6%)
- Class 2: 247 样本 (3.5%) ⚠️ **最少**
- Class 3: 5,150 样本 (72.6%) ⚠️ **占绝大多数**
- Class 4: 801 样本 (11.3%)

**缺陷像素占比**:
- Class 1: 平均 1.15% (小而集中的缺陷)
- Class 2: 平均 0.87% (最小缺陷)
- Class 3: 平均 6.42% (大范围缺陷，最大89.9%)
- Class 4: 平均 6.80% (大范围缺陷)

**多缺陷分析**:
- 93.6% 的图像只有1类缺陷
- 6.4% 的图像有2类缺陷
- 极少数图像有3类缺陷

**问题识别**:
1. ⚠️ **类别严重不平衡**: Class 3占72.6%，Class 2仅占3.5%
2. ⚠️ **小目标问题**: Class 1和2缺陷像素占比<1.2%
3. ⚠️ **无负样本**: 训练集中所有图像都有缺陷，缺乏正常样本

**应对措施**:
1. 使用加权损失函数 (Focal Loss或类别权重)
2. 对小目标使用增强策略
3. 考虑使用测试集中的正常图像作为负样本

**输出文件**:
- `data/processed/eda/class_stats.csv`: 各类别详细统计
- `data/processed/eda/dataset_summary.csv`: 数据集汇总

**状态**: ✅ 完成

---

#### 行动 1.6: 数据划分
**执行**: 运行 `notebooks/02_split_data.py`

**划分策略**:
- 按图像中存在的缺陷类别组合进行分层划分
- 训练集: 80%，验证集: 20%
- 稀有类别组合（<5图像）全部保留在训练集

**划分结果**:

| 数据集 | 图像数 | 标注数 | Class 1 | Class 2 | Class 3 | Class 4 |
|--------|--------|--------|---------|---------|---------|---------|
| 训练集 | 5,337 (80.1%) | 5,683 | 719 (80.2%) | 199 (80.6%) | 4,123 (80.1%) | 642 (80.1%) |
| 验证集 | 1,329 (19.9%) | 1,412 | 178 (19.8%) | 48 (19.4%) | 1,027 (19.9%) | 159 (19.9%) |

**重要发现**:
- **5,902张无标注图像**: 这些图像没有出现在CSV中，可能是负样本（无缺陷）
- 已保存到 `unannotated_images.txt`，可作为负样本使用
- 类别分布保持均衡，每类约80%/20%

**缺陷类别组合分布**:
- (3,): 4,759 图像 (71.4%) - 只有Class 3
- (1,): 769 图像 - 只有Class 1
- (4,): 516 图像 - 只有Class 4
- (3, 4): 284 图像 - Class 3+4
- (2,): 195 图像 - 只有Class 2
- 其他组合: <100 图像

**输出文件**:
- `data/splits/train_split.csv`: 训练集
- `data/splits/val_split.csv`: 验证集
- `data/splits/unannotated_images.txt`: 无标注图像列表（潜在负样本）
- `data/splits/split_stats.csv`: 划分统计

**状态**: ✅ 完成

---

#### 行动 1.7: 环境配置规划
**执行**: 明确区分 WSL 开发环境和 Jetson 部署环境

**双环境策略**:

| 环境 | 用途 | PyTorch版本 | 说明 |
|------|------|-------------|------|
| **WSL (当前)** | 代码开发、数据处理、单元测试 | CPU版本 | x86_64架构，无需CUDA |
| **Jetson Orin** | 模型训练、推理、TensorRT部署 | Jetson专用CUDA版 | ARM64架构，需NVIDIA wheel |

**WSL 需安装的依赖**:
```
# 核心
numpy==1.26.4, pandas, pillow, tqdm

# 深度学习 (CPU版)
torch==2.1.0 (CPU)
torchvision==0.16.0 (CPU)
segmentation-models-pytorch
albumentations

# 工具
omegaconf, opencv-python, matplotlib
pytest, black, flake8, jupyterlab
```

**输出文件**:
- `requirements-dev.txt`: WSL开发依赖
- `requirements.txt`: Jetson部署依赖  
- `SETUP.md`: 双环境配置完整指南
- `setup_wsl.sh`: WSL一键安装脚本

**安装命令** (WSL):
```bash
chmod +x setup_wsl.sh
./setup_wsl.sh
```

---

#### 行动 1.8: WSL 环境安装
**执行**: 运行 `setup_wsl.sh` 安装开发依赖

**安装过程**:
1. ✅ 升级 pip/setuptools/wheel
2. ✅ 安装 PyTorch 2.1.0 (CPU版本)
3. ✅ 安装基础依赖 (pandas, pillow, tqdm等)
4. ✅ 安装分割库 (SMP 0.5.0, albumentations 2.0.8)
5. ✅ 安装开发工具 (pytest, black, jupyterlab等)

**解决的关键问题**:
- **NumPy版本冲突**: 系统 NumPy 2.2.6 与 PyTorch 不兼容
- **解决方案**: 降级到 NumPy 1.26.4
- **副作用**: OpenCV产生版本警告，但功能正常

**已安装版本**:
| 包 | 版本 | 状态 |
|----|------|------|
| Python | 3.10.12 | ✅ |
| NumPy | 1.26.4 | ✅ (降级后) |
| PyTorch | 2.1.0+cpu | ✅ |
| torchvision | 0.16.0+cpu | ✅ |
| SMP | 0.5.0 | ✅ |
| albumentations | 2.0.8 | ✅ |
| pandas | 2.3.3 | ✅ |
| tqdm | 4.67.3 | ✅ |

**验证**:
```bash
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')"  # ✅ 2.1.0+cpu
python3 -c "from src.data.rle import rle_decode"  # ✅ 导入成功
```

**注意**: OpenCV和albumentations有NumPy版本警告，但功能正常。警告可忽略。

**状态**: ✅ 完成 (WSL开发环境已可用)

---

## Phase 1 总结

### 完成内容
1. ✅ 项目目录结构创建
2. ✅ RLE编解码工具 (`src/data/rle.py`)
3. ✅ PyTorch数据集类 (`src/data/dataset.py`)
4. ✅ 数据增强模块 (`src/data/transforms.py`)
5. ✅ 数据探索分析 (`notebooks/01_eda_simple.py`)
6. ✅ 训练/验证集划分 (`notebooks/02_split_data.py`)

### 关键数据洞察
- **类别极度不平衡**: Class 3 (72.6%) vs Class 2 (3.5%)
- **小目标检测挑战**: Class 1/2 缺陷平均仅占图像0.9-1.1%
- **5902张潜在负样本**: 可用于数据增强或分类训练

### 识别的风险
| 风险 | 影响 | 缓解措施 |
|------|------|----------|
| 类别不平衡 | 模型偏向Class 3 | 使用Focal Loss或类别权重 |
| 小目标检测 | Class 1/2检测困难 | 专用数据增强，多尺度训练 |
| 验证集代表性 | 少量Class 2样本 | 确保验证集包含各类样本 |

### 下一步行动
进入 **Phase 2: 模型开发**
- 实现基线U-Net模型
- 配置Jetson训练环境
- 准备requirements.txt

---

## Phase 2: 模型开发

### 2024-04-07 - Phase 2 启动

#### 行动 2.1: U-Net 基线模型开发 (TDD)
**执行**: 使用 `/tdd` 工作流开发 U-Net 模型

**TDD 流程**:

**Step 1: RED 阶段 (写测试)**
- 创建 `tests/test_unet.py`
- 编写 7 个测试用例:
  1. `test_unet_import` - 测试导入
  2. `test_unet_initialization` - 测试初始化
  3. `test_unet_forward_pass` - 测试前向传播
  4. `test_unet_output_range` - 测试输出范围 (sigmoid)
  5. `test_unet_different_batch_sizes` - 测试不同 batch size
  6. `test_unet_encoder_freezing` - 测试 encoder 冻结
  7. `test_unet_get_model_info` - 测试获取模型信息

**Step 2: GREEN 阶段 (实现代码)**
- 创建 `src/models/unet.py`
- 实现 `UNet` 类 (基于 SMP)
- 实现 `UNetPlusPlus` 类
- 支持多种轻量级 backbone:
  - `efficientnet-b0`: 625万参数 (推荐)
  - `mobilenet_v2`: 超轻量
  - `resnet18`: 标准选择

**Step 3: REFACTOR 阶段 (优化)**
- 创建 `src/models/__init__.py` 统一导出
- 创建 `src/models/model_factory.py` 工厂模式
- 支持通过配置字典创建模型

**模型配置**:
```python
# 轻量级配置 (适合 Jetson)
config = {
    'name': 'unet',
    'encoder': 'efficientnet-b0',  # 625万参数
    'num_classes': 4,
    'activation': 'sigmoid',
    'freeze_encoder': False,
}
model = create_model(config)
```

**测试结果**:
```
✅ test_unet_import: 通过
✅ test_unet_initialization: 通过
✅ test_unet_forward_pass: 通过
✅ test_unet_output_range: 通过
✅ test_unet_different_batch_sizes: 通过
✅ test_unet_encoder_freezing: 通过
✅ test_unet_get_model_info: 通过
```

**输出文件**:
- `src/models/unet.py`: U-Net 和 U-Net++ 实现
- `src/models/__init__.py`: 模块导出
- `src/models/model_factory.py`: 模型工厂
- `tests/test_unet.py`: 单元测试

**状态**: ✅ 完成 (7/7 测试通过)

---

#### 行动 2.2: 训练脚本开发 (TDD)
**执行**: 使用 `/tdd` 工作流开发训练脚本

**TDD 流程**:

**Step 1: RED 阶段 (写测试)**
- 创建 `tests/test_trainer.py`
- 使用 **MockDataset** 进行快速测试 (小图像 64x64)
- 编写 7 个测试用例:
  1. `test_trainer_import` - 测试导入
  2. `test_trainer_initialization` - 测试初始化
  3. `test_trainer_train_epoch` - 测试训练一个 epoch
  4. `test_trainer_validate` - 测试验证流程
  5. `test_trainer_save_checkpoint` - 测试保存检查点
  6. `test_trainer_load_checkpoint` - 测试加载检查点
  7. `test_trainer_fit` - 测试完整训练流程 (2 epochs)

**Step 2: GREEN 阶段 (实现代码)**
- 创建 `src/training/trainer.py`
- 实现 `Trainer` 类:
  - `train_epoch()`: 训练一个 epoch，支持梯度累积
  - `validate()`: 验证，计算 Dice Score
  - `fit()`: 完整训练流程，支持早停
  - `save_checkpoint()`: 保存检查点
  - `load_checkpoint()`: 加载检查点
- 实现 `CombinedLoss`: Dice + BCE 组合损失
- 实现 `calculate_dice()`: Dice 系数计算
- 支持混合精度 (AMP) - Jetson 优化

**Step 3: REFACTOR 阶段 (优化)**
- 创建 `src/training/__init__.py` 统一导出
- 创建 `src/training/train.py`: 训练脚本入口
- 创建 `configs/train_baseline.json`: 训练配置
- 创建 `tests/quick_train_test.py`: WSL 快速验证脚本

**快速测试验证**:
```bash
python3 tests/quick_train_test.py
# 结果: ✅ 3 epochs, 8训练样本, 4验证样本, 最佳 Dice: 0.6484
```

**训练配置 (configs/train_baseline.json)**:
```json
{
  "model": {
    "name": "unet",
    "encoder": "efficientnet-b0",
    "num_classes": 4
  },
  "training": {
    "epochs": 50,
    "batch_size": 4,
    "learning_rate": 0.0004,
    "grad_accumulation": 4,
    "use_amp": true  // Jetson FP16
  }
}
```

**使用方法**:
```bash
# WSL: 快速验证 (mock 数据)
python3 tests/quick_train_test.py

# Jetson: 实际训练
python3 -m src.training.train --config configs/train_baseline.json --device cuda
```

**输出文件**:
- `src/training/trainer.py`: Trainer 类实现 (208行)
- `src/training/__init__.py`: 模块导出
- `src/training/train.py`: 训练脚本入口
- `configs/train_baseline.json`: 基线训练配置
- `tests/test_trainer.py`: 单元测试
- `tests/quick_train_test.py`: WSL 快速验证

**状态**: ✅ 完成 (7/7 测试通过，快速验证通过)

---

#### 行动 2.3: 准备 Jetson 部署
**执行**: 创建上传清单和部署指南

**输出文件**:
- `UPLOAD_CHECKLIST.md`: 详细的上传和部署指南

**上传到 Orin 的内容**:
```
✅ src/           - 源代码 (模型、数据、训练)
✅ configs/       - 训练配置
✅ data/splits/   - 数据划分
✅ train.csv      - 标注文件
⏳ train_images/  - 训练图像 (12,568张，较大)
✅ requirements.txt
```

**上传命令**:
```bash
# 在 WSL 上执行
rsync -avz --exclude='tests/' --exclude='notebooks/' \
    ./ jetson@192.168.1.100:~/steel-defect-detection/
```

**Orin 训练启动**:
```bash
# 在 Jetson 上执行
source ~/venv/steel-defect/bin/activate
cd ~/steel-defect-detection

sudo nvpmodel -m 0
sudo jetson_clocks

python3 -m src.training.train \
    --config configs/train_baseline.json \
    --device cuda
```

**预期训练时间**: 4-6 小时 (50 epochs)
**预期结果**: Dice Score >= 0.70

**状态**: ✅ 完成 (准备就绪，等待上传)

#### 行动 2.4: 启动训练
**执行**: 在 Jetson 上启动基线模型训练

**启动命令**:
```bash
# 1. 登录 Jetson
ssh jetson@192.168.1.100

# 2. 激活环境
cd ~/steel-defect-complete
source ~/venv/steel-defect/bin/activate

# 3. 设置性能模式
sudo nvpmodel -m 0
sudo jetson_clocks

# 4. 启动训练 (后台)
nohup python3 -m src.training.train \
    --config configs/train_baseline.json \
    --device cuda \
    > logs/training.log 2>&1 &

# 5. 监控
tail -f logs/training.log
jtop  # 另开终端
```

**输出文件**:
- `START_TRAINING.md`: 详细启动指南

**状态**: 🚀 准备就绪，等待执行

---

## Phase 2 总结

### 完成内容
1. ✅ U-Net 基线模型 (TDD)
2. ✅ 训练脚本 (Trainer + 训练入口)
3. ✅ 快速测试验证 (WSL)
4. ✅ Jetson 部署准备

### 代码统计
- **总代码行数**: 2,457 行
- **测试数量**: 14 个 (全部通过)
- **模型参数量**: 625万 (EfficientNet-B0)

### 关键文件
| 文件 | 说明 |
|------|------|
| `src/models/unet.py` | U-Net/U-Net++ 实现 |
| `src/training/trainer.py` | 训练器 (208行) |
| `configs/train_baseline.json` | 基线配置 |
| `UPLOAD_CHECKLIST.md` | 部署指南 |

### 下一步行动
在 **Jetson AGX Orin** 上:
1. 上传代码和数据
2. 配置环境 (PyTorch + 依赖)
3. 启动基线训练 (50 epochs)
4. 记录训练结果 (Dice Score)
5. 根据结果决定 Phase 3 方向:
   - Dice > 0.75: TensorRT 导出部署
   - Dice 0.70-0.75: 数据增强优化
   - Dice < 0.70: 模型架构调整

---

## Phase 3: 待定 (基于基线结果)

**可能方向**:
- TensorRT 模型导出和优化
- 推理脚本开发
- 模型集成 (Ensemble)
- 数据增强优化

---
