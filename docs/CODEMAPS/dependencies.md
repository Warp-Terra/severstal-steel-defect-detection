<!-- Generated: 2026-04-08 | Files scanned: 3 | Token estimate: ~400 -->

# 依赖与集成

## 核心 ML 栈

| 包 | 版本 | 用途 |
|---------|---------|---------|
| torch | 2.x | 训练、张量、AMP |
| torchvision | - | 图像变换 |
| segmentation-models-pytorch | - | UNet/UNet++ 骨干网 |
| albumentations | - | 数据增强 |
| pandas | - | CSV 标注处理 |
| numpy | - | RLE 解码、掩码操作 |
| Pillow | - | 图像 I/O |
| tqdm | - | 进度条 |

## 硬件特定

| 环境 | PyTorch | CUDA | 备注 |
|-------------|---------|------|-------|
| WSL (开发) | CPU-only | N/A | 测试、数据准备 |
| Jetson AGX Orin | Jetson 专用包 | 12.x | 训练、部署 |

## 外部资源

| 来源 | 文件 | 用途 |
|--------|-------|---------|
| Kaggle 数据集 | train_images/, train.csv | 训练数据 |
| ImageNet | 通过 smp | 编码器预训练权重 |

## 导出目标

```
PyTorch 模型 (.pth)
         ↓
    ONNX 导出 → onnx_models/
         ↓
    TensorRT → trt_engines/ (Jetson 部署)
```

## 文件格式

| 格式 | 读取 | 写入 | 备注 |
|--------|------|-------|-------|
| JPG | Pillow | - | 输入图像 |
| CSV | pandas | pandas | 标注、划分 |
| JSON | stdlib | stdlib | 配置、历史 |
| PTH | torch | torch | 模型检查点 |
| ONNX | - | torch.onnx | 部署 |

## 开发工具

- pytest - 单元测试
- black - 代码格式化
- flake8 - 代码检查
- jtop (Jetson) - 资源监控
