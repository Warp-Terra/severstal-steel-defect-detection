# Severstal 钢铁缺陷检测项目方案

## 项目概述

**任务类型**: 计算机视觉 - 语义分割  
**数据来源**: Kaggle - Severstal: Steel Defect Detection  
**目标**: 检测钢铁表面的4种缺陷类型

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
- **类别**: ClassId 1-4 代表4种不同缺陷

---

## 硬件平台: Jetson AGX Orin 32GB

### 硬件规格

| 组件 | 规格 |
|------|------|
| GPU | 2048-core NVIDIA Ampere |
| GPU显存 | 32GB (共享内存架构) |
| Tensor Cores | 64个 |
| CPU | 12-core Arm Cortex-A78AE |
| 功耗 | 15W-60W 可调 |
| AI性能 | 275 TOPS (INT8) |

### 硬件约束下的策略调整

1. **共享内存架构**: CPU和GPU共享32GB内存，无需`pin_memory`，避免OOM
2. **小batch训练**: 显存有限，使用梯度累积模拟大batch
3. **混合精度**: FP16训练提升速度且节省显存
4. **TensorRT优化**: 最终部署必须转换为TensorRT引擎

---

## 技术方案

### 1. 模型选择 (Jetson优化版)

| 模型 | 参数量 | FPS (Jetson) | 适用阶段 |
|------|--------|--------------|----------|
| **U-Net + EfficientNet-B0** | 5.3M | ~45 | 基线模型 |
| **DeepLabV3+ + MobileNetV2** | 2.1M | ~35 | 主模型 |
| **DeepLabV3+ + ResNet18** | 11.7M | ~25 | 精度优化 |
| **SegFormer-B0** | 3.7M | ~30 | 轻量高精度 |

### 2. 推荐方案: DeepLabV3+ with MobileNetV2

**理由**:
- **轻量**: 仅为ResNet50的1/5参数量
- **快速**: Jetson上推理速度提升3-5倍
- **足够**: 钢铁缺陷检测不需要极复杂特征
- **易部署**: 转换为TensorRT后性能优异

### 3. 损失函数

```python
# 组合损失函数 (保持不变)
Loss = 0.5 * DiceLoss + 0.5 * BCEWithLogitsLoss
```

### 3. 损失函数

```python
# 组合损失函数
Loss = 0.5 * DiceLoss + 0.5 * BCEWithLogitsLoss
```

---

## 实施计划

### Phase 1: 数据探索与预处理 (第1-2天)

#### 1.1 数据质量检查
- [ ] 检查损坏图像
- [ ] 分析类别分布
- [ ] 统计缺陷像素比例
- [ ] 可视化各类缺陷样本

#### 1.2 数据预处理
- [ ] RLE解码/编码工具
- [ ] 数据增强策略:
  - 水平/垂直翻转
  - 随机旋转
  - 亮度/对比度调整
  - 弹性形变
- [ ] 训练/验证集划分 (8:2)

#### 1.3 数据管道
```python
datasets/
├── train_images/          # 原始训练图像
├── test_images/           # 测试图像
├── masks/                 # 解码后的掩码
├── processed/             # 预处理后数据
└── splits/                # 训练/验证划分
```

### Phase 2: 模型开发 (第3-5天)

#### 2.1 基线模型 (U-Net)
- [ ] 实现基础U-Net
- [ ] 训练并记录性能
- [ ] 生成基线提交

#### 2.2 主模型 (DeepLabV3+)
- [ ] 使用timm或segmentation-models-pytorch
- [ ] 预训练权重加载
- [ ] 微调策略设计

#### 2.3 训练配置 (Jetson优化)

```yaml
# config/train_jetson.yaml
model:
  name: "deeplabv3plus_mobilenet_v2"
  num_classes: 4
  encoder_weights: "imagenet"

training:
  epochs: 50
  batch_size: 4              # 减小batch_size适应32GB共享内存
  grad_accumulation: 4       # 梯度累积，等效batch=16
  lr: 0.0004                 # 相应调整学习率 (linear scaling)
  scheduler: "cosine"
  optimizer: "AdamW"
  weight_decay: 0.01
  precision: "fp16"          # 混合精度训练
  pin_memory: false          # Jetson共享内存，无需pin
  num_workers: 2             # 减少CPU负载
  
hardware:
  device: "cuda"
  benchmark: true
  max_power: 50000           # 50W模式 (MAXN)
  
augmentation:
  flip_prob: 0.5
  rotate_limit: 15
  brightness_limit: 0.2
```

### Phase 3: 训练与优化 (第6-8天)

#### 3.1 训练流程
- [ ] 多折交叉验证 (5-fold)
- [ ] 早停机制
- [ ] 学习率调度
- [ ] 模型检查点保存

#### 3.2 损失优化
- [ ] 类别权重调整 (处理类别不平衡)
- [ ] 尝试 Focal Loss
- [ ] Tversky Loss 实验

#### 3.3 后处理
- [ ] 测试时增强 (TTA)
- [ ] 掩码阈值优化
- [ ] 空洞填充/去除小区域

### Phase 4: 评估与集成 (第9-10天)

#### 4.1 评估指标
- [ ] Dice Score (主要指标)
- [ ] IoU (Intersection over Union)
- [ ] 各类别单独评估

#### 4.2 模型集成
- [ ] 多折模型平均
- [ ] 不同架构集成 (U-Net + DeepLab)
- [ ] 加权集成策略

#### 4.3 错误分析
- [ ] 分析最差预测样本
- [ ] 识别系统性错误
- [ ] 针对性改进

### Phase 5: 评估与集成 (第12-14天)

#### 5.1 评估指标
- [ ] Dice Score (主要指标)
- [ ] IoU (Intersection over Union)
- [ ] 各类别单独评估

#### 5.2 模型集成
- [ ] 多折模型平均
- [ ] 不同架构集成 (U-Net + DeepLab)
- [ ] 加权集成策略

#### 5.3 错误分析
- [ ] 分析最差预测样本
- [ ] 识别系统性错误
- [ ] 针对性改进

### Phase 6: Jetson部署优化 (第15-18天)

#### 6.1 模型转换
- [ ] PyTorch → ONNX 转换
- [ ] ONNX 简化 (onnx-simplifier)
- [ ] ONNX → TensorRT 引擎生成
- [ ] FP16/INT8 精度校准

#### 6.2 TensorRT优化
```python
# TensorRT推理示例
import tensorrt as trt
import pycuda.driver as cuda

# 构建引擎
def build_engine(onnx_path, fp16=True):
    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    
    # 解析ONNX
    with open(onnx_path, 'rb') as f:
        parser.parse(f.read())
    
    # 配置builder
    config = builder.create_builder_config()
    config.max_workspace_size = 2 << 30  # 2GB
    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    
    # 构建引擎
    engine = builder.build_engine(network, config)
    return engine
```

#### 6.3 性能测试
- [ ] TensorRT vs PyTorch 速度对比
- [ ] 内存占用分析
- [ ] 功耗监控 (jtop)
- [ ] 连续推理稳定性测试

#### 6.4 部署封装
- [ ] 创建推理服务API
- [ ] 批处理优化
- [ ] 异步推理支持
- [ ] 生产环境配置

#### 6.5 Jetson监控
```bash
# 安装监控工具
sudo pip3 install jetson-stats

# 实时监控
jtop

# 查看GPU/CPU/内存/温度
```

---

## 项目结构

```
severstal-steel-defect-detection/
├── data/
│   ├── raw/                   # 原始数据
│   ├── processed/             # 处理后数据
│   └── splits/                # 数据划分
├── notebooks/
│   ├── 01_eda.ipynb           # 数据探索
│   ├── 02_baseline.ipynb      # 基线模型
│   └── 03_model_analysis.ipynb # 模型分析
├── src/
│   ├── data/
│   │   ├── dataset.py         # 数据集类
│   │   ├── transforms.py      # 数据增强
│   │   └── rle.py             # RLE编解码
│   ├── models/
│   │   ├── unet.py            # U-Net实现
│   │   ├── deeplab.py         # DeepLab实现
│   │   └── model_factory.py   # 模型工厂
│   ├── training/
│   │   ├── train.py           # 训练脚本
│   │   ├── loss.py            # 损失函数
│   │   └── metrics.py         # 评估指标
│   ├── inference/
│   │   ├── predict.py         # 推理脚本
│   │   ├── ensemble.py        # 模型集成
│   │   └── trt_inference.py   # TensorRT推理
│   ├── deploy/
│   │   ├── export_onnx.py     # ONNX导出
│   │   ├── build_trt.py       # TensorRT引擎构建
│   │   └── benchmark.py       # 性能测试
│   └── utils/
│       ├── config.py          # 配置管理
│       └── visualization.py   # 可视化工具
├── configs/                   # 配置文件
│   ├── train_jetson.yaml      # Jetson训练配置
│   └── trt_config.yaml        # TensorRT配置
├── checkpoints/               # 模型权重
├── onnx_models/               # ONNX模型
├── trt_engines/               # TensorRT引擎
├── submissions/               # 提交文件
├── tests/                     # 单元测试
├── docker/
│   └── Dockerfile.jetson      # Jetson容器配置
├── requirements.txt
├── README.md
└── plan.md                    # 本文件
```

---

## 技术栈 (Jetson专用)

| 类别 | 工具 | 说明 |
|------|------|------|
| 深度学习框架 | PyTorch 2.1 (Jetson版) | NVIDIA官方Jetson版本 |
| CUDA | 12.2+ | JetPack 6.0+ |
| cuDNN | 8.9+ | JetPack内置 |
| TensorRT | 8.6+ | 模型优化与部署 |
| 分割模型库 | segmentation-models-pytorch | 轻量backbone优先 |
| 数据增强 | albumentations | 高效图像变换 |
| 实验跟踪 | tensorboard | 本地轻量化 |
| 配置管理 | omegaconf | 无额外服务依赖 |
| 开发环境 | Jupyter Lab | Jetson本地开发 |

### Jetson环境安装

```bash
# 1. 使用Jetson容器 (推荐)
docker run --runtime nvidia -it --rm \
  --name steel-defect-training \
  -v $(pwd):/workspace \
  -v /path/to/data:/data \
  -w /workspace \
  nvcr.io/nvidia/pytorch:24.02-py3-igpu

# 2. 原生安装 (JetPack已预装PyTorch)
pip install segmentation-models-pytorch albumentations omegaconf tensorboard
```

---

## 风险与应对 (Jetson特有)

| 风险 | 可能性 | 影响 | 应对措施 |
|------|--------|------|----------|
| GPU内存不足 | 高 | 高 | batch_size=4 + 梯度累积4步 |
| Jetson过热降频 | 中 | 高 | 监控温度，必要时主动散热 |
| 训练时间过长 | 高 | 中 | FP16加速，轻量模型，耐心等待 |
| TensorRT转换失败 | 中 | 中 | 使用ONNX中间格式， opset=11 |
| 类别严重不平衡 | 高 | 中 | 使用加权损失，数据增强 |
| 过拟合 | 中 | 高 | 早停，正则化，数据增强 |
| 电源不稳定 | 低 | 高 | 使用稳定60W电源适配器 |

---

## 预期结果

| 阶段 | 目标Dice | 说明 |
|------|----------|------|
| 基线模型 | 0.70 | U-Net基础版本 |
| 主模型 | 0.80 | DeepLabV3+优化 |
| 集成后 | 0.85+ | 多模型融合 |

---

## Claude Code 工作流使用指南

以下是在本项目各阶段使用 Claude Code Skill 工作流的时机和方式：

### 工作流总览

```
/plan → /tdd → /code-review → /test-coverage → /build-fix → /refactor-clean → /verify → /update-docs → /e2e
```

### 各阶段使用时机

| 工作流 | 使用时机 | 本项目应用场景 |
|--------|----------|----------------|
| **/plan** | 新功能/模块开发前 | 每个Phase开始前规划具体实现 |
| **/tdd** | 编写核心逻辑前 | `dataset.py`, `train.py`, `model_factory.py` 等核心模块 |
| **/code-review** | 代码编写完成后 | 每个Python模块完成后立即审查 |
| **/test-coverage** | 单元测试完成后 | 验证数据增强、损失函数、指标计算的测试覆盖率达80%+ |
| **/build-fix** | 依赖/环境问题时 | 安装PyTorch、segmentation-models-pytorch等失败时 |
| **/refactor-clean** | 代码优化阶段 | Phase 3优化时清理冗余代码、提取公共函数 |
| **/verify** | 提交前最终检查 | 每个Phase结束前验证功能完整性 |
| **/update-docs** | 文档同步更新 | 代码变更后更新README、API文档 |
| **/e2e** | 端到端测试 | 完整训练流程、推理流程的集成测试 |

### 详细使用场景

#### Phase 1: 数据探索与预处理
```bash
# 规划数据模块实现
/plan "实现RLE编解码模块，包含encode/decode两个函数"

# TDD开发核心数据工具
/tdd "编写RLE编解码单元测试和实现"

# 代码审查
/code-review src/data/rle.py

# 验证测试覆盖
/test-coverage src/data/
```

#### Phase 2: 模型开发
```bash
# 规划模型架构
/plan "实现DeepLabV3+模型，支持多类别分割"

# TDD开发数据集类
/tdd "实现SteelDataset类，支持数据增强和掩码加载"

# TDD开发训练循环
/tdd "实现训练循环，包含验证、检查点保存、早停"

# 代码审查
/code-review src/models/deeplab.py src/training/train.py

# 修复构建问题（如CUDA相关）
/build-fix

# 验证
/verify
```

#### Phase 3: 训练与优化
```bash
# 重构优化
/refactor-clean "优化训练循环，提取公共函数"

# 代码审查
/code-review src/training/loss.py src/training/metrics.py

# 测试覆盖验证
/test-coverage src/training/
```

#### Phase 4: 评估与集成
```bash
# 规划集成策略
/plan "实现模型集成和投票机制"

# TDD开发推理模块
/tdd "实现predict.py和ensemble.py"

# 代码审查
/code-review src/inference/

# E2E测试
/e2e "完整训练和推理流程"
```

#### Phase 5: 提交与文档
```bash
# 更新文档
/update-docs

# 最终验证
/verify

# 清理项目
/refactor-clean "删除临时文件，优化imports"
```

### 工作流组合使用示例

**开发一个新的数据增强模块：**

```bash
# 1. 规划
/plan "实现针对钢铁缺陷的专用数据增强，包括弹性形变、随机擦除"

# 2. TDD开发（先生成测试，后实现）
/tdd "编写SteelAugmentation类和对应测试"

# 3. 代码审查
/code-review src/data/transforms.py

# 4. 测试覆盖检查
/test-coverage src/data/transforms.py

# 5. 如有构建问题
/build-fix

# 6. 验证功能
/verify
```

### 注意事项

1. **/tdd 必须先于实现**: 必须先写测试再写实现代码
2. **/code-review 必须紧跟编码**: 每个模块完成后立即审查
3. **/test-coverage 80%门槛**: 未达到覆盖率需补充测试
4. **/verify 每个Phase结束必做**: 确保阶段目标达成
5. **/e2e 关键流程必测**: 训练流程、推理流程必须通过E2E

---

## 下一步行动

1. **立即开始**: 数据探索 (Phase 1)
2. **并行准备**: 设置训练环境，安装依赖
3. **迭代开发**: 每完成一个阶段进行评估和调整

---

## 附录

### RLE编解码示例

```python
import numpy as np

def rle_decode(mask_rle: str, shape=(256, 1600)) -> np.ndarray:
    """解码RLE字符串为掩码"""
    s = mask_rle.split()
    starts, lengths = [np.asarray(x, dtype=int) for x in (s[0:][::2], s[1:][::2])]
    starts -= 1
    ends = starts + lengths
    img = np.zeros(shape[0]*shape[1], dtype=np.uint8)
    for lo, hi in zip(starts, ends):
        img[lo:hi] = 1
    return img.reshape(shape)

def rle_encode(mask: np.ndarray) -> str:
    """编码掩码为RLE字符串"""
    pixels = mask.flatten()
    pixels = np.concatenate([[0], pixels, [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return ' '.join(str(x) for x in runs)
```

### 运行训练 (Jetson)

```bash
# 1. 设置Jetson性能模式 (MAXN - 60W)
sudo nvpmodel -m 0
sudo jetson_clocks

# 2. 训练
python src/training/train.py --config configs/train_jetson.yaml

# 3. 监控资源使用
jtop
```

### TensorRT部署

```bash
# 1. 导出ONNX
python src/deploy/export_onnx.py \
    --checkpoint checkpoints/best_model.pth \
    --output onnx_models/model.onnx

# 2. 构建TensorRT引擎 (FP16)
python src/deploy/build_trt.py \
    --onnx onnx_models/model.onnx \
    --engine trt_engines/model_fp16.trt \
    --fp16

# 3. 性能测试
python src/deploy/benchmark.py \
    --engine trt_engines/model_fp16.trt \
    --input data/test_images/

# 4. TensorRT推理
python src/inference/trt_inference.py \
    --engine trt_engines/model_fp16.trt \
    --input data/test_images/ \
    --output submissions/
```

### Jetson性能监控

```bash
# 查看当前功耗模式
sudo nvpmodel -q

# 设置15W模式 (节能)
sudo nvpmodel -m 8

# 设置30W模式 (平衡)
sudo nvpmodel -m 2

# 设置50W模式 (性能)
sudo nvpmodel -m 0

# 启动jtop监控
jtop
```
