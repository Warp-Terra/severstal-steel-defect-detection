<!-- Generated: 2026-04-08 | Files scanned: 5 | Token estimate: ~550 -->

# 数据管道

## 数据集结构

```
train_images/          # 12,568 张 JPG (1600x256)
train.csv              # RLE 标注
├── ImageId, ClassId, EncodedPixels
└── 每行一个缺陷实例（非每行一张图像）
```

## 数据划分 (`notebooks/02_split_data.py:112`)

```
输入: train.csv + train_images/
       ↓
分层划分（按类别组合）
       ↓
├─ train_split.csv (80% 正样本 + 15% 负样本)
├─ val_split.csv (20% 正样本 + 负样本)
└─ split_stats.csv (分布统计)
```

## SteelDataset (`src/data/dataset.py:19`)

```python
__getitem__(idx):
    image_id = self.image_ids[idx]
    image = load_jpg(image_id)  # (H, W, 3)
    mask = self.image_to_masks[image_id]  # (4, H, W)
    
    # Albumentations 变换
    augmented = transforms(image=image, mask=mask.transpose(1,2,0))
    
    return tensor_image(3,H,W), tensor_mask(4,H,W)
```

## RLE 编码 (`src/data/rle.py`)

**关键**: Severstal 使用**列优先** RLE 格式。

```python
# 解码: 先 reshape 为 (W, H) 再转置为 (H, W)
img.reshape(shape[1], shape[0]).T

# 编码: 先转置再展平
mask.T.flatten()
```

## 类别分布（含负样本）

| 类别 | 像素频率 | pos_weight |
|-------|-----------------|------------|
| 1 | ~10% | 10 |
| 2 | ~3.5% (最稀疏) | 50 |
| 3 | ~72.6% (主导) | 2 |
| 4 | ~13% | 8 |

## 数据增强

**训练** (`transforms.py`):
- 水平翻转 (p=0.5)
- 随机旋转 (±10°)
- 随机亮度/对比度
- 弹性形变

**验证**:
- 无（确定性）

## 负样本

- 原始数据中有 5902 张无标注图像
- 采样 15% 加入训练/验证集，使用全零掩码
- 目的: 改善背景建模，减少误报
