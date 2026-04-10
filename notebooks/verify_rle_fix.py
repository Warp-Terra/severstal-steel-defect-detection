"""
验证 RLE 解码修复
可视化 image + mask 叠加，确认标签位置是否正确
"""

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / 'src' / 'data'))
from rle import rle_decode, rle_encode


def visualize_mask_overlay(image_path: str, masks: np.ndarray, save_path: str = None):
    """
    可视化图像和掩码叠加

    Args:
        image_path: 图像路径
        masks: 掩码数组 (num_classes, H, W)
        save_path: 保存路径
    """
    # 读取图像
    img = np.array(Image.open(image_path))

    # 类别颜色
    colors = [
        [1, 0, 0],    # Class 1: 红色
        [0, 1, 0],    # Class 2: 绿色
        [0, 0, 1],    # Class 3: 蓝色
        [1, 1, 0],    # Class 4: 黄色
    ]

    fig, axes = plt.subplots(1, 5, figsize=(20, 4))

    # 原始图像
    axes[0].imshow(img)
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    # 各类别掩码
    for i in range(4):
        mask = masks[i]

        # 创建彩色叠加
        overlay = img.copy().astype(float) / 255.0
        color_mask = np.zeros_like(overlay)
        color_mask[:, :, 0] = mask * colors[i][0]
        color_mask[:, :, 1] = mask * colors[i][1]
        color_mask[:, :, 2] = mask * colors[i][2]

        # 叠加
        overlay = overlay * 0.6 + color_mask * 0.4
        overlay = np.clip(overlay, 0, 1)

        axes[i+1].imshow(overlay)
        axes[i+1].set_title(f'Class {i+1} (pixels: {mask.sum()})')
        axes[i+1].axis('off')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
    else:
        plt.show()

    plt.close()


def test_rle_roundtrip():
    """测试 RLE 编解码一致性"""
    print("="*60)
    print("测试 RLE 编解码一致性")
    print("="*60)

    # 创建测试掩码（有特定形状，方便验证方向）
    test_mask = np.zeros((256, 1600), dtype=np.uint8)
    # 创建一个竖直条带（宽度小，高度大）
    test_mask[50:200, 400:420] = 1

    # 编码
    rle = rle_encode(test_mask)
    print(f"测试掩码: 竖直条带 [50:200, 400:420]")
    print(f"RLE 编码: {rle[:100]}...")

    # 解码
    decoded = rle_decode(rle, shape=(256, 1600))

    # 验证
    if np.array_equal(test_mask, decoded):
        print("✓ RLE 编解码一致!")

        # 检查解码后的形状
        y_indices, x_indices = np.where(decoded > 0)
        if len(y_indices) > 0:
            print(f"  Y 范围: {y_indices.min()} - {y_indices.max()}")
            print(f"  X 范围: {x_indices.min()} - {x_indices.max()}")
            print(f"  宽度: {x_indices.max() - x_indices.min() + 1}")
            print(f"  高度: {y_indices.max() - y_indices.min() + 1}")
    else:
        print("✗ RLE 编解码不一致!")
        print(f"  原始像素数: {test_mask.sum()}")
        print(f"  解码像素数: {decoded.sum()}")

    return np.array_equal(test_mask, decoded)


def visualize_samples(num_samples: int = 5):
    """可视化数据集中的样本"""
    print("\n" + "="*60)
    print(f"可视化 {num_samples} 个样本")
    print("="*60)

    # 路径
    train_csv = Path(__file__).parent.parent / 'train.csv'
    train_images_dir = Path(__file__).parent.parent / 'train_images'
    output_dir = Path(__file__).parent.parent / 'notebooks' / 'verification_output'
    output_dir.mkdir(exist_ok=True)

    # 加载数据
    df = pd.read_csv(train_csv)

    # 选择有标注的样本，优先选择多类别样本
    multi_class_images = df.groupby('ImageId').filter(lambda x: len(x) > 1)['ImageId'].unique()

    if len(multi_class_images) > 0:
        sample_images = np.random.choice(multi_class_images, min(num_samples, len(multi_class_images)), replace=False)
    else:
        sample_images = np.random.choice(df['ImageId'].unique(), num_samples, replace=False)

    for img_id in sample_images:
        # 获取该图像的所有标注
        img_df = df[df['ImageId'] == img_id]

        # 解码所有类别的掩码
        masks = np.zeros((4, 256, 1600), dtype=np.uint8)
        for _, row in img_df.iterrows():
            class_id = int(row['ClassId']) - 1  # 0-indexed
            rle = row['EncodedPixels']
            if pd.notna(rle):
                masks[class_id] = rle_decode(rle, shape=(256, 1600))

        # 可视化
        image_path = train_images_dir / img_id
        save_path = output_dir / f"verify_{img_id.replace('.jpg', '.png')}"

        print(f"\n图像: {img_id}")
        for i in range(4):
            pixel_count = masks[i].sum()
            if pixel_count > 0:
                y_indices, x_indices = np.where(masks[i] > 0)
                bbox_width = x_indices.max() - x_indices.min() + 1 if len(x_indices) > 0 else 0
                bbox_height = y_indices.max() - y_indices.min() + 1 if len(y_indices) > 0 else 0
                print(f"  Class {i+1}: {pixel_count} pixels, bbox {bbox_width}x{bbox_height}")

        visualize_mask_overlay(str(image_path), masks, str(save_path))

    print(f"\n✓ 可视化结果保存到: {output_dir}")
    print("请检查图像，确认掩码位置与缺陷区域一致")


if __name__ == "__main__":
    # 测试编解码一致性
    rle_ok = test_rle_roundtrip()

    if rle_ok:
        # 可视化样本
        visualize_samples(num_samples=5)
    else:
        print("\n✗ RLE 编解码测试失败，请检查修复!")
