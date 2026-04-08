#!/bin/bash
set -e

echo "======================================"
echo "WSL 开发环境安装脚本"
echo "======================================"

# 检查是否在 WSL
if grep -qi microsoft /proc/version 2>/dev/null; then
    echo "✅ 检测到 WSL 环境"
else
    echo "⚠️  未检测到 WSL，但会继续安装"
fi

echo ""
echo "[1/4] 升级 pip..."
pip install --upgrade pip setuptools wheel

echo ""
echo "[2/4] 安装 PyTorch CPU 版本..."
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu

echo ""
echo "[3/4] 安装基础依赖..."
pip install numpy==1.26.4 pandas pillow tqdm scikit-learn matplotlib seaborn
pip install albumentations segmentation-models-pytorch
pip install omegaconf opencv-python

echo ""
echo "[4/4] 安装开发工具..."
pip install pytest black flake8 jupyterlab ipywidgets tensorboard

echo ""
echo "======================================"
echo "安装完成！"
echo "======================================"
echo ""
echo "验证安装:"
echo "  python3 -c 'import torch; print(f\"PyTorch: {torch.__version__}\")'"
echo "  python3 -c 'import torch; print(f\"CUDA: {torch.cuda.is_available()}\")'"
echo ""
echo "启动 Jupyter:"
echo "  jupyter lab --ip=0.0.0.0 --no-browser"
