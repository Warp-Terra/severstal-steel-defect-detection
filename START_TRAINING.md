# Jetson 训练启动指南

## 步骤 1: 登录并准备

```bash
# SSH 登录 Jetson (替换为你的 Jetson IP)
ssh jetson@192.168.1.100

# 进入项目目录
cd ~/steel-defect-complete

# 检查文件完整性
ls -l
cat train.csv | head -3
ls train_images/ | head -5
ls data/splits/*.csv
```

## 步骤 2: 激活环境

```bash
# 激活虚拟环境
source ~/venv/steel-defect/bin/activate

# 验证 PyTorch 和 CUDA
python3 -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"
```

## 步骤 3: 设置性能模式

```bash
# 设置最大性能模式 (60W)
sudo nvpmodel -m 0

# 最大化时钟频率
sudo jetson_clocks

# 验证设置
jtop
# 按 '6' 查看 GPU 状态
# 确认 GPU 频率 > 1000 MHz
```

## 步骤 4: 启动训练

### 方式 A: 前台运行 (便于首次调试)

```bash
python3 -m src.training.train \
    --config configs/train_baseline.json \
    --device cuda
```

### 方式 B: 后台运行 (推荐，可断开 SSH)

```bash
# 创建日志目录
mkdir -p logs

# 后台启动训练
nohup python3 -m src.training.train \
    --config configs/train_baseline.json \
    --device cuda \
    > logs/training.log 2>&1 &

# 查看进程
ps aux | grep train

# 实时查看日志
tail -f logs/training.log
```

## 步骤 5: 监控训练

### 查看训练日志
```bash
# 实时查看
tail -f logs/training.log

# 或者
watch -n 5 'tail -n 20 logs/training.log'
```

### 监控 GPU/温度 (另开终端)
```bash
ssh jetson@192.168.1.100
jtop
```

## 步骤 6: 训练完成后的操作

### 检查训练历史
```bash
cat outputs/baseline_unet/checkpoints/training_history.json
```

### 查看最佳模型
```bash
ls -lh outputs/baseline_unet/checkpoints/
# best_model.pth 就是最佳模型
```

### 下载结果到 WSL 分析
```bash
# 在 WSL 上执行
scp jetson@192.168.1.100:~/steel-defect-complete/outputs/baseline_unet/checkpoints/training_history.json .
scp jetson@192.168.1.100:~/steel-defect-complete/outputs/baseline_unet/checkpoints/best_model.pth .
```

## 常见问题

### 如果显示 "No module named src"
```bash
# 确保在项目根目录
cd ~/steel-defect-complete

# 或者设置 PYTHONPATH
export PYTHONPATH=~/steel-defect-complete:$PYTHONPATH
```

### 如果 CUDA 不可用
```bash
# 检查 PyTorch 安装
python3 -c "import torch; print(torch.cuda.is_available())"

# 如果返回 False，需要重新安装 Jetson 专用 PyTorch
```

### 如果训练中断
```bash
# 恢复训练 (使用最新的检查点)
python3 -m src.training.train \
    --config configs/train_baseline.json \
    --device cuda \
    --resume outputs/baseline_unet/checkpoints/checkpoint_epoch_10.pth
```

## 预期输出

正常训练时你会看到：
```
============================================================
Epoch 1/50
============================================================
Epoch 1 [Train]: 100%|██████████| 1335/1335 [05:23<00:00,  4.12it/s, loss=0.5234, dice=0.4521]
Epoch 1 [Val]: 100%|██████████| 333/333 [01:12<00:00,  4.58it/s, loss=0.4892, dice=0.5123]

训练 - Loss: 0.5234, Dice: 0.4521
验证 - Loss: 0.4892, Dice: 0.5123
各类别 Dice: [0.5234, 0.4891, 0.6123, 0.4345]
🎉 新的最佳模型! Dice: 0.5123
```

## 训练时间估算

- **每 epoch**: 约 6-8 分钟
- **50 epochs 总计**: 约 5-7 小时
- **早停触发**: 如果 10 个 epoch 没有改善，会自动停止

## 成功标志

- ✅ 损失持续下降
- ✅ Dice Score 持续上升
- ✅ 验证 Dice > 0.70 (基线目标)
- ✅ GPU 利用率 > 80% (通过 jtop 查看)

---

祝训练顺利！完成后告诉我结果 🚀
