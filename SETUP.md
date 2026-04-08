# 环境配置指南

## 概述

本项目涉及两个环境：

| 环境 | 用途 | 硬件 | PyTorch |
|------|------|------|---------|
| **WSL** | 代码开发、数据处理、测试 | x86_64 CPU | CPU版本 |
| **Jetson AGX Orin** | 模型训练、推理、部署 | ARM64 + GPU | Jetson专用CUDA版本 |

---

## 方案A: WSL 开发环境 (当前)

### 用途
- 编写和测试代码逻辑
- 数据预处理和分析
- 单元测试
- 代码审查

### 安装步骤

```bash
# 1. 进入项目目录
cd /home/xuanyi/develop/severstal-steel-defect-detection

# 2. 创建虚拟环境 (可选但推荐)
python3 -m venv venv
source venv/bin/activate

# 3. 升级 pip
pip install --upgrade pip

# 4. 安装 PyTorch CPU 版本
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 5. 安装其他依赖
pip install numpy pandas pillow tqdm scikit-learn matplotlib seaborn
pip install albumentations segmentation-models-pytorch
pip install omegaconf opencv-python

# 6. 安装开发工具
pip install pytest black flake8 jupyterlab ipywidgets tensorboard

# 7. 验证安装
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')"
python3 -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"  # 应为 False
```

### 快速安装脚本

创建 `setup_wsl.sh`:

```bash
#!/bin/bash
set -e

echo "=== WSL 开发环境安装 ==="

# 检查是否在 WSL
if ! grep -qi microsoft /proc/version; then
    echo "警告: 似乎不在 WSL 环境中"
fi

# 安装依赖
echo "[1/3] 安装 PyTorch CPU 版本..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

echo "[2/3] 安装基础依赖..."
pip install numpy==1.26.4 pandas pillow tqdm scikit-learn matplotlib seaborn
pip install albumentations segmentation-models-pytorch
pip install omegaconf opencv-python

echo "[3/3] 安装开发工具..."
pip install pytest black flake8 jupyterlab ipywidgets tensorboard

echo ""
echo "=== 安装完成 ==="
echo "验证命令:"
echo "  python3 -c 'import torch; print(torch.__version__)'"
echo "  python3 -c 'import segmentation_models_pytorch as smp; print(smp.__version__)'"
```

运行:
```bash
chmod +x setup_wsl.sh
./setup_wsl.sh
```

---

## 方案B: Jetson AGX Orin 部署环境

### 用途
- 模型训练
- 模型推理
- TensorRT优化
- 生产部署

### 安装步骤

```bash
# 1. 检查 JetPack 版本
head -n 1 /etc/nv_tegra_release

# 2. 设置 Jetson 为最大性能模式
sudo nvpmodel -m 0
sudo jetson_clocks

# 3. 创建虚拟环境
python3 -m venv ~/venv/steel-defect
source ~/venv/steel-defect/bin/activate

# 4. 安装基础依赖
pip install --upgrade pip
pip install numpy==1.26.4 pandas pillow tqdm scikit-learn matplotlib seaborn
pip install omegaconf opencv-python

# 5. 安装 PyTorch (Jetson专用版本)
# 访问 https://developer.nvidia.com/pytorch 下载对应版本
wget https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/torch-2.1.0-cp310-cp310-linux_aarch64.whl
pip install torch-2.1.0-cp310-cp310-linux_aarch64.whl

# 6. 安装 torchvision (从源码)
git clone --branch v0.16.0 https://github.com/pytorch/vision torchvision-src
cd torchvision-src
python3 setup.py install --user
cd ..

# 7. 安装分割库
pip install albumentations
pip install segmentation-models-pytorch

# 8. TensorRT (通常已预装)
export PYTHONPATH=/usr/lib/python3/dist-packages:$PYTHONPATH

# 9. 验证
python3 -c "import torch; print(f'PyTorch: {torch.__version__}')"
python3 -c "import torch; print(f'CUDA可用: {torch.cuda.is_available()}')"  # 应为 True
```

---

## 代码同步方案

### 推荐工作流程

```
┌─────────────┐         ┌─────────────────┐
│   WSL       │  rsync  │  Jetson AGX     │
│  (开发)     │ ──────▶ │   (训练/部署)   │
│             │ ◀────── │                 │
└─────────────┘         └─────────────────┘
```

### 同步脚本

创建 `sync_to_jetson.sh` (在 WSL 中运行):

```bash
#!/bin/bash

# Jetson 的 IP 地址
JETSON_IP="192.168.1.100"  # 请修改为实际IP
JETSON_USER="jetson"
PROJECT_NAME="severstal-steel-defect-detection"

echo "同步代码到 Jetson..."

# 排除不需要同步的文件
rsync -avz --exclude='venv/' \
           --exclude='data/raw/' \
           --exclude='data/processed/' \
           --exclude='checkpoints/' \
           --exclude='__pycache__/' \
           --exclude='*.pyc' \
           --exclude='.git/' \
           /home/xuanyi/develop/severstal-steel-defect-detection/ \
           ${JETSON_USER}@${JETSON_IP}:/home/${JETSON_USER}/${PROJECT_NAME}/

echo "同步完成!"
```

### 数据准备流程

```
WSL 上执行:
1. 下载 Kaggle 数据集到 WSL
2. 运行数据探索 (01_eda_simple.py)
3. 运行数据划分 (02_split_data.py)
4. 压缩数据并上传到 Jetson

Jetson 上执行:
1. 解压数据
2. 运行训练
```

---

## 环境差异对照表

| 项目 | WSL (开发) | Jetson (部署) |
|------|-----------|---------------|
| 架构 | x86_64 | ARM64 (aarch64) |
| PyTorch | CPU版本 | CUDA版本 (Jetson专用) |
| 安装方式 | `pip install torch` | 下载 NVIDIA wheel |
| GPU训练 | ❌ 不支持 | ✅ 支持 |
| TensorRT | ❌ 不需要 | ✅ 预装 |
| 用途 | 开发/测试 | 训练/部署 |

---

## 验证脚本

### WSL 环境验证

```python
# verify_wsl.py
import sys

print("=" * 50)
print("WSL 开发环境验证")
print("=" * 50)

# 检查关键库
checks = [
    ("NumPy", "numpy"),
    ("Pandas", "pandas"),
    ("Pillow", "PIL"),
    ("PyTorch", "torch"),
    ("torchvision", "torchvision"),
    ("Albumentations", "albumentations"),
    ("SMP", "segmentation_models_pytorch"),
    ("OpenCV", "cv2"),
]

for name, module in checks:
    try:
        mod = __import__(module)
        version = getattr(mod, "__version__", "unknown")
        print(f"✅ {name}: {version}")
    except ImportError:
        print(f"❌ {name}: 未安装")

# PyTorch 检查
try:
    import torch
    print(f"\nPyTorch 信息:")
    print(f"  版本: {torch.__version__}")
    print(f"  CUDA可用: {torch.cuda.is_available()}")
    print(f"  (WSL中应为 False)")
except:
    pass

print("=" * 50)
```

运行:
```bash
python3 verify_wsl.py
```

---

## 文件说明

| 文件 | 用途 | 使用环境 |
|------|------|----------|
| `requirements-dev.txt` | WSL开发依赖 | WSL |
| `requirements.txt` | Jetson部署依赖 | Jetson |
| `setup_wsl.sh` | WSL一键安装 | WSL |
| `SETUP.md` | 完整配置指南 | 通用 |

---

**当前步骤**: 在 WSL 中运行 `setup_wsl.sh` 配置开发环境
