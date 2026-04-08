# Jetson AGX Orin 部署清单

## 上传内容

### 1. 源代码 (必须)
```
src/
├── data/           # 数据处理
├── models/         # 模型定义
└── training/       # 训练脚本
```

### 2. 配置文件 (必须)
```
configs/
└── train_baseline.json   # 基线训练配置
```

### 3. 数据文件 (必须)
```
data/
├── splits/
│   ├── train_split.csv   # 训练集划分
│   └── val_split.csv     # 验证集划分
└── processed/            # 预处理后的数据(如有)

train_images/             # 原始训练图像 (12,568张)
```

### 4. 辅助文件 (推荐)
```
requirements.txt          # Python依赖
SETUP.md                  # 环境配置指南
DEVELOPMENT_LOG.md        # 开发日志(参考)
```

### 5. 不需要上传的内容 ❌
```
tests/                    # 测试文件(WSL开发用)
notebooks/                # 数据探索脚本
venv/                     # 虚拟环境
data/processed/eda/       # EDA输出文件
```

---

## 上传步骤

### 方法一: 完整压缩包 (⭐ 推荐，适用于网线连接)

**包含**: 代码 + 配置 + 数据 + 12,568张训练图像 (约 1.2GB)

在 **WSL** 上执行:

```bash
cd /home/xuanyi/develop/severstal-steel-defect-detection

# 创建完整压缩包 (已包含训练图像)
tar czvf steel-defect-complete.tar.gz \
    --exclude='__pycache__' --exclude='*.pyc' \
    --exclude='venv' --exclude='.git' \
    --exclude='tests' --exclude='notebooks' \
    --exclude='data/processed/eda' \
    src/ configs/ requirements.txt SETUP.md UPLOAD_CHECKLIST.md \
    DEVELOPMENT_LOG.md plan.md \
    data/splits/ train.csv sample_submission.csv \
    train_images/

# 上传到 Jetson (替换为你的 Jetson IP)
scp steel-defect-complete.tar.gz jetson@192.168.1.100:~/

# 在 Jetson 上解压
ssh jetson@192.168.1.100 "cd ~ && tar xzvf steel-defect-complete.tar.gz"

# 重命名目录 (可选)
ssh jetson@192.168.1.100 "mv ~/steel-defect-complete ~/steel-defect-detection"
```

**压缩包内容**:
| 内容 | 大小 | 说明 |
|------|------|------|
| 源代码 | ~14 MB | src/, configs/, requirements.txt |
| 数据文件 | ~1 MB | CSV, 划分文件 |
| 训练图像 | ~1.2 GB | 12,568张图像 |
| **总计** | **~1.2 GB** | 一键上传所有内容 |

---

### 方法二: rsync (适合增量更新)

如果只需要更新代码，不更新图像:

```bash
# 设置变量
JETSON_IP="192.168.1.100"        # 修改为Orin实际IP
JETSON_USER="jetson"
PROJECT_DIR="/home/xuanyi/develop/severstal-steel-defect-detection"
REMOTE_DIR="/home/jetson/steel-defect-detection"

# 仅上传代码和配置 (不包含图像)
rsync -avz --progress \
    --exclude='.git/' \
    --exclude='venv/' \
    --exclude='tests/' \
    --exclude='notebooks/' \
    --exclude='data/processed/eda/' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='train_images/' \
    ${PROJECT_DIR}/ \
    ${JETSON_USER}@${JETSON_IP}:${REMOTE_DIR}/
```

### 方法三: 分离上传 (适合低速网络)

如果网速较慢，建议分开上传:

```bash
# 1. 上传代码 (小文件，快)
tar czvf steel-defect-code.tar.gz \
    --exclude='__pycache__' --exclude='*.pyc' \
    --exclude='venv' --exclude='.git' \
    --exclude='tests' --exclude='notebooks' \
    --exclude='train_images' \
    src/ configs/ requirements.txt data/splits/ train.csv

scp steel-defect-code.tar.gz jetson@192.168.1.100:~/

# 2. 图像单独上传 (大文件，可用移动硬盘/SD卡替代)
# 选项 A: 用移动硬盘拷贝 train_images/ 目录
# 选项 B: 用 scp (较慢)
rsync -avz --progress train_images/ jetson@192.168.1.100:~/steel-defect-detection/train_images/
```

---

## Jetson Orin 环境配置

### 1. SSH 登录
```bash
ssh jetson@192.168.1.100
```

### 2. 检查 JetPack 版本
```bash
head -n 1 /etc/nv_tegra_release
# 预期: R36 (rev. 3.0) - JetPack 6.0
```

### 3. 设置性能模式
```bash
sudo nvpmodel -m 0       # MAXN 模式 (60W)
sudo jetson_clocks       # 最大化性能
jtop                     # 监控GPU/CPU状态
```

### 4. 安装 PyTorch (Jetson专用版)
```bash
# 创建虚拟环境
python3 -m venv ~/venv/steel-defect
source ~/venv/steel-defect/bin/activate

# 安装基础依赖
pip install --upgrade pip
pip install numpy==1.26.4 pandas pillow tqdm scikit-learn
pip install omegaconf opencv-python matplotlib

# 下载并安装 Jetson 专用 PyTorch
wget https://developer.download.nvidia.com/compute/redist/jp/v60/pytorch/torch-2.1.0-cp310-cp310-linux_aarch64.whl
pip install torch-2.1.0-cp310-cp310-linux_aarch64.whl

# 安装 torchvision (从源码)
git clone --branch v0.16.0 https://github.com/pytorch/vision torchvision-src
cd torchvision-src
python3 setup.py install --user
cd ..

# 安装分割模型库
pip install albumentations segmentation-models-pytorch

# 验证安装
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

---

## 开始训练

### 1. 激活环境
```bash
source ~/venv/steel-defect/bin/activate

# 如果使用方法一 (完整压缩包)
cd ~/steel-defect-complete  # 或重命名后的目录

# 如果使用方法二/三
# cd ~/steel-defect-detection
```

### 2. 检查数据
```bash
# 确认数据已上传
ls -l train.csv
ls -l data/splits/*.csv
ls train_images/ | head -5
```

### 3. 修改配置 (如果需要)
```bash
# 查看当前配置
cat configs/train_baseline.json

# 根据Jetson性能调整:
# - batch_size: 4 (默认)
# - grad_accumulation: 4 (等效batch=16)
# - use_amp: true (FP16混合精度)
```

### 4. 启动训练
```bash
# 后台运行训练 (推荐)
nohup python3 -m src.training.train \
    --config configs/train_baseline.json \
    --device cuda \
    > training.log 2>&1 &

# 查看实时日志
tail -f training.log

# 或者前台运行 (便于调试)
python3 -m src.training.train \
    --config configs/train_baseline.json \
    --device cuda
```

### 5. 监控训练
```bash
# 另开一个终端
ssh jetson@192.168.1.100
jtop  # 监控GPU/内存/温度
```

---

## 预期结果

### 训练时间估算
- 50 epochs, 5,337张训练图像
- Jetson AGX Orin 32GB: 约 4-6 小时

### 预期指标
- **基线目标**: Dice Score >= 0.70
- **损失曲线**: 训练/验证损失持续下降
- **收敛**: 20-30 epochs 后趋于稳定

### 输出文件位置
```
outputs/baseline_unet/
├── checkpoints/
│   ├── best_model.pth          # 最佳模型
│   ├── checkpoint_epoch_*.pth  # 各epoch检查点
│   └── training_history.json   # 训练历史
└── config.json                  # 训练配置
```

---

## 故障排查

### GPU内存不足
```bash
# 修改 configs/train_baseline.json
{
  "training": {
    "batch_size": 2,          # 从4减少到2
    "grad_accumulation": 8    # 从4增加到8 (等效batch=16)
  }
}
```

### 训练太慢
```bash
# 检查是否在使用GPU
python3 -c "import torch; print(torch.cuda.is_available())"  # 应为True

# 检查混合精度是否启用
# 查看 training.log 中 "混合精度" 状态
```

### 数据加载错误
```bash
# 检查CSV文件路径是否正确
cat data/splits/train_split.csv | head -3

# 检查图像是否存在
ls train_images/0002cc93b.jpg
```

---

## 训练完成后

1. **保存最佳模型**:
   ```bash
   cp outputs/baseline_unet/checkpoints/best_model.pth \
      models/baseline_unet_best.pth
   ```

2. **下载训练历史到WSL分析**:
   ```bash
   # 在WSL上执行
   scp jetson@192.168.1.100:~/steel-defect-detection/outputs/baseline_unet/checkpoints/training_history.json .
   ```

3. **继续Phase 3** (根据结果决定):
   - 如果基线结果好 (Dice > 0.75): 继续 TensorRT 导出
   - 如果结果一般: 尝试 U-Net++ 或数据增强优化
   - 如果过拟合: 添加正则化、早停

---

## 检查清单

### 上传前确认 (完整压缩包方式)
- [ ] `steel-defect-complete.tar.gz` 已创建 (约 1.2GB)
- [ ] 压缩包包含 `train_images/` (12,568张图像)
- [ ] Jetson 有足够磁盘空间 (建议 > 5GB 可用空间)
- [ ] 网络连接正常 (网线/交换机)

### 上传前确认 (rsync方式)
- [ ] `src/` 目录完整
- [ ] `configs/train_baseline.json` 已配置
- [ ] `data/splits/*.csv` 已生成
- [ ] `train.csv` 已包含
- [ ] `train_images/` 已上传 (或已存在于Jetson)

Jetson上确认:
- [ ] PyTorch + CUDA 可用
- [ ] 虚拟环境已激活
- [ ] 数据路径正确
- [ ] jtop 监控正常

训练启动:
- [ ] 性能模式已设置 (nvpmodel -m 0)
- [ ] 训练脚本无报错
- [ ] GPU利用率 > 80%
- [ ] 损失持续下降

---

**下一步**: 上传完成后在Jetson上执行训练，记录结果后再决定Phase 3的方向！
